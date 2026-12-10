/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "checkpoint.h"

#include "trtmc/tracking.h"
#include "trtmc/trtmc.h"

#include <stdio.h>
#include <string.h>

typedef struct {
    const foundationpose_batch* batches;
    size_t count, cursor, releases;
} provider;

static trtmc_string_view string_view(const char* text) {
    return (trtmc_string_view){text, strlen(text)};
}

static void TRTMC_CALL release_batch(void* context) {
    ++((provider*)context)->releases;
}

static trtmc_status TRTMC_CALL provide(void* context, const trtmc_pose_crop_request_v1* query,
                                       trtmc_pose_crop_response_v1* out) {
    provider* state = (provider*)context;
    if (state->cursor >= state->count)
        return TRTMC_INVALID_ARGUMENT;
    const foundationpose_batch* batch = &state->batches[state->cursor++];
    out->owner = state;
    out->release = release_batch;
    if (query->stage != batch->stage || query->iteration != batch->iteration ||
        query->poses.count != batch->hypotheses ||
        query->poses.value_count != batch->hypotheses * 16 ||
        memcmp(query->poses.values, batch->poses, query->poses.value_count * sizeof(float)))
        return TRTMC_INVALID_ARGUMENT;
    out->rendered = batch->rendered;
    out->observed = batch->observed;
    out->rendered_count = out->observed_count = batch->hypotheses * 160 * 160 * 6;
    out->height = out->width = 160;
    out->channels = 6;
    out->hypothesis_count = batch->hypotheses;
    return TRTMC_OK;
}

static int matches(const trtmc_refined_poses_view_v1* view, size_t count, const float* poses,
                   const float* scores, int64_t best) {
    return view->all_poses_rigid && view->best_index == best &&
           view->refined_poses.count == count && view->refined_poses.value_count == count * 16 &&
           memcmp(view->refined_poses.values, poses, count * 16 * sizeof(float)) == 0 &&
           view->score_count == (scores ? count : 0) &&
           (!scores || memcmp(view->scores, scores, count * sizeof(float)) == 0);
}

int foundationpose_check_c(const char* bundle, const char* runtime,
                           const foundationpose_capture* capture) {
    const trtmc_core_api_v1* api = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_pose_hypotheses_crops_to_refined_poses_api_v1* stateless = NULL;
    const trtmc_crop_pose_tracking_api_v1* tracking = NULL;
    trtmc_model* model = NULL;
    trtmc_crop_pose_session* session = NULL;
    trtmc_result *result = NULL, *init = NULL, *tracked = NULL;
    trtmc_error* error = NULL;
    trtmc_refined_poses_view_v1 view = {0};
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = string_view(runtime);
    const size_t count = capture->registration->hypotheses;
    provider crops = {capture->registration, capture->batch_count, 0, 0};
    provider update = {&capture->update, 1, 0, 0};
    const trtmc_pose_refinement_request_v1 request = {
        {capture->registration->poses, count * 16, count}, capture->diameter, &crops, provide};
    trtmc_config_entry_v1 iterations = {0}, unscored = {0};
    iterations.name = string_view("refinement_iterations");
    iterations.value.kind = TRTMC_CONFIG_I64;
    iterations.value.as.i64 = (int64_t)capture->batch_count - 1;
    unscored.name = string_view("score_hypotheses");
    unscored.value.kind = TRTMC_CONFIG_BOOL;
    unscored.value.as.boolean = 0;
    const trtmc_config_view_v1 config = {&iterations, 1}, track_config = {&unscored, 1};
    int passed = 0;
    if (trtmc_get_api(1, 0, &api) != TRTMC_OK)
        return 0;
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            fprintf(stderr, "FoundationPose C check failed at %d\n", __LINE__);                    \
            goto cleanup;                                                                          \
        }                                                                                          \
    } while (0)
    CHECK(api->model_load(string_view(bundle), &load, &model, &error) == TRTMC_OK);
    CHECK(api->model_get_task_api(model,
                                  string_view(TRTMC_TASK_POSE_HYPOTHESES_CROPS_TO_REFINED_POSES), 1,
                                  0, &header, &error) == TRTMC_OK);
    CHECK(header && header->major == 1 && header->byte_size >= sizeof(*stateless));
    stateless = (const trtmc_pose_hypotheses_crops_to_refined_poses_api_v1*)header;
    CHECK(api->model_get_task_api(model, string_view(TRTMC_TASK_CROP_POSE_TRACKING), 1, 0, &header,
                                  &error) == TRTMC_OK);
    CHECK(header && header->major == 1 && header->byte_size >= sizeof(*tracking));
    tracking = (const trtmc_crop_pose_tracking_api_v1*)header;
    /* Supply the scorer capture at the first refinement: release once on callback failure. */
    crops.cursor = crops.count - 1;
    CHECK(stateless->run(model, &request, &config, &result, &error) == TRTMC_INVALID_ARGUMENT);
    CHECK(!result && crops.releases == 1);
    api->error_release(error);
    error = NULL;
    crops.cursor = crops.releases = 0;
    CHECK(stateless->run(model, &request, &config, &result, &error) == TRTMC_OK);
    CHECK(crops.cursor == crops.count && crops.releases == crops.count);
    crops.cursor = crops.releases = 0;
    CHECK(tracking->create(model, NULL, &session, &error) == TRTMC_OK);
    CHECK(tracking->initialize(session, &request, &config, &init, &error) == TRTMC_OK);
    CHECK(crops.cursor == crops.count && crops.releases == crops.count);
    CHECK(tracking->track(session, &update, provide, &track_config, &tracked, &error) == TRTMC_OK);
    CHECK(update.cursor == 1 && update.releases == 1);
    CHECK(tracking->reset(session, &error) == TRTMC_OK);
    tracking->release(session);
    session = NULL;
    api->model_release(model);
    model = NULL;
    CHECK(stateless->result_view(result, &view, &error) == TRTMC_OK);
    CHECK(matches(&view, count, capture->refined, capture->scores, capture->best));
    CHECK(tracking->result_view(init, &view, &error) == TRTMC_OK);
    CHECK(matches(&view, count, capture->refined, capture->scores, capture->best));
    CHECK(tracking->result_view(tracked, &view, &error) == TRTMC_OK);
    CHECK(matches(&view, 1, capture->tracked, NULL, 0));
    passed = 1;
cleanup:
    if (error) {
        trtmc_string_view message = api->error_message(error);
        fprintf(stderr, "%.*s\n", (int)message.size, message.data);
        api->error_release(error);
    }
    if (tracked)
        api->result_release(tracked);
    if (init)
        api->result_release(init);
    if (result)
        api->result_release(result);
    if (session)
        tracking->release(session);
    if (model)
        api->model_release(model);
    return passed;
#undef CHECK
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_fixture.h"
#include "trtmc/trtmc.h"

#include <math.h>

static trtmc_string_view text(const char* s) {
    trtmc_string_view v;
    v.data = s;
    v.size = strlen(s);
    return v;
}
int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* table = NULL;
    const trtmc_structured_ranking_api_v1* task;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    trtmc_load_options_v1 options;
    trtmc_structured_ranking_result_view_v1 view;
    const float* scores;
    trtmc_structured_ranking_request_v1 request;
    trtmc_ranking_cache_stats_v1 stats;
    HstuSdkFixture f;
    uint64_t i;
    float atol, rtol;
    int failed = 0;
    if (argc != 6 || !hstu_fixture_load(argv[3], &f) || trtmc_get_api(1, 0, &core) != TRTMC_OK)
        return 2;
    atol = strtof(argv[4], NULL);
    rtol = strtof(argv[5], NULL);
    memset(&options, 0, sizeof(options));
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
#define REQUIRE_OK(call)                                                                           \
    do {                                                                                           \
        if ((call) != TRTMC_OK) {                                                                  \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    REQUIRE_OK(core->model_load(text(argv[1]), &options, &model, &error));
    REQUIRE_OK(
        core->model_get_task_api(model, text(TRTMC_TASK_STRUCTURED_RANKING), 1, 0, &table, &error));
    if (!table || table->byte_size < sizeof(*task)) {
        failed = 1;
        goto done;
    }
    task = (const trtmc_structured_ranking_api_v1*)table;
    REQUIRE_OK(task->configure_cache(model, 134217728, 0, &error));
    REQUIRE_OK(task->cache_stats(model, &stats, &error));
    if (!stats.supported || stats.budget_bytes != 134217728 || !stats.reserved_bytes) {
        failed = 1;
        goto done;
    }
    request.features = f.features;
    request.feature_count = 10;
    REQUIRE_OK(task->run(model, &request, NULL, &result, &error));
    REQUIRE_OK(task->result_view(result, &view, &error));
    if (view.output_count != 1 || view.outputs[0].type != TRTMC_RANKING_FLOAT32 ||
        view.outputs[0].name.size != 6 || memcmp(view.outputs[0].name.data, "scores", 6) ||
        view.outputs[0].score_kind != TRTMC_SCORE_PROBABILITY || view.outputs[0].rank != 2 ||
        view.outputs[0].shape[0] != (int64_t)f.batch ||
        view.outputs[0].shape[1] != (int64_t)f.candidates ||
        view.outputs[0].byte_size != f.batch * f.candidates * sizeof(float)) {
        failed = 1;
        goto done;
    }
    scores = (const float*)view.outputs[0].data;
    for (i = 0; i < f.batch * f.candidates; ++i)
        if (!isfinite(scores[i]) ||
            fabsf(scores[i] - f.expected[i]) > atol + rtol * fabsf(f.expected[i])) {
            failed = 1;
            goto done;
        }
    REQUIRE_OK(task->cache_stats(model, &stats, &error));
    if (stats.used_bytes || stats.active_sequences || !stats.peak_bytes) {
        failed = 1;
        goto done;
    }
    core->model_release(model);
    model = NULL;
    REQUIRE_OK(task->result_view(result, &view, &error));
    if (view.output_count != 1 || view.outputs[0].data != scores ||
        view.outputs[0].byte_size != f.batch * f.candidates * sizeof(float))
        failed = 1;
done:
    if (failed && error) {
        trtmc_string_view message = core->error_message(error);
        fprintf(stderr, "%.*s\n", (int)message.size, message.data);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    hstu_fixture_free(&f);
    if (failed)
        return 1;
    puts("HSTU C SDK scores, cache accounting and result lifetime: PASS");
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for edgetam_video E2E validation.
 * Exercises frames_points_to_mask_tracks, frames_box_to_mask_tracks, and
 * frames_mask_to_mask_tracks through the pure C ABI, verifies owned result
 * lifetime after input/session/model release, writes float32 logits, and emits
 * one JSON summary line. */

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/tracking.h>
#include <trtmc/trtmc.h>

static trtmc_string_view view_str(const char* s) {
    trtmc_string_view v;
    v.data = s;
    v.size = (uint64_t)strlen(s);
    return v;
}

static int parse_bounded_u32(const char* s, uint32_t max_val, uint32_t* out) {
    char* end = NULL;
    unsigned long v = 0;
    if (!s || *s == '\0' || *s == '-' || *s == '+')
        return 0;
    errno = 0;
    v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v == 0UL || v > (unsigned long)max_val)
        return 0;
    *out = (uint32_t)v;
    return 1;
}

static uint8_t* read_bytes(const char* path, size_t expected) {
    FILE* f = fopen(path, "rb");
    uint8_t* buf = NULL;
    if (!f)
        return NULL;
    buf = (uint8_t*)malloc(expected ? expected : 1U);
    if (buf) {
        const int short_read = (expected > 0 && fread(buf, 1, expected, f) != expected);
        const int trailing_or_err = (fgetc(f) != EOF || ferror(f) != 0);
        if (short_read || trailing_or_err) {
            free(buf);
            buf = NULL;
        }
    }
    fclose(f);
    return buf;
}

int main(int argc, char** argv) {
    /* Usage:
     * test_edgetam_video_sdk_c BUNDLE RUNTIME_ROOT FRAMES_U8_RAW NUM_FRAMES H W MODE PROMPT_ARG
     * OUT_LOGITS MODE = "point" (PROMPT_ARG = "x,y") | "box" ("x1,y1,x2,y2") | "mask"
     * (MASK_U8_RAW_PATH)
     */
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_mask_track_session_api_v1* sess_api = NULL;
    trtmc_model* model = NULL;
    trtmc_mask_track_session* session = NULL;
    trtmc_track_propagation* prop = NULL;
    trtmc_result* initial = NULL;
    trtmc_result** steps = NULL;
    trtmc_error* error = NULL;
    uint8_t* frames_buf = NULL;
    uint8_t* mask_buf = NULL;
    trtmc_image_input_v1* frame_views = NULL;
    float* all_logits = NULL;
    uint32_t num_frames = 0, height = 0, width = 0;
    size_t frame_bytes = 0, area = 0, step_idx = 0;
    int status = 1;

    if (argc != 9) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT FRAMES_RAW NUM_FRAMES H W MODE PROMPT\n",
                argv[0]);
        return 2;
    }
    if (!parse_bounded_u32(argv[4], 1024U, &num_frames) ||
        !parse_bounded_u32(argv[5], 4096U, &height) || !parse_bounded_u32(argv[6], 4096U, &width))
        return 2;

    area = (size_t)height * (size_t)width;
    frame_bytes = area * 3U;
    if (area / (size_t)height != (size_t)width || frame_bytes / 3U != area ||
        (size_t)num_frames > ((512ULL << 20) / frame_bytes) ||
        (size_t)num_frames > (SIZE_MAX / sizeof(float)) / frame_bytes)
        return 2;
    frames_buf = read_bytes(argv[3], (size_t)num_frames * frame_bytes);
    frame_views = (trtmc_image_input_v1*)calloc(num_frames, sizeof(trtmc_image_input_v1));
    steps = (trtmc_result**)calloc(num_frames, sizeof(trtmc_result*));
    all_logits = (float*)malloc((size_t)num_frames * area * sizeof(float));
    if (!frames_buf || !frame_views || !steps || !all_logits)
        goto cleanup;

    for (uint32_t i = 0; i < num_frames; ++i) {
        frame_views[i].data = frames_buf + (size_t)i * frame_bytes;
        frame_views[i].byte_size = frame_bytes;
        frame_views[i].height = height;
        frame_views[i].width = width;
        frame_views[i].channels = 3;
        frame_views[i].format = TRTMC_IMAGE_UINT8;
    }

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        goto cleanup;

    {
        trtmc_load_options_v1 opts = {0};
        trtmc_video_view_v1 clip = {0};
        opts.struct_size = sizeof(opts);
        opts.runtime_root = view_str(argv[2]);
        clip.frames = frame_views;
        clip.frame_count = num_frames;

        if (core->model_load(view_str(argv[1]), &opts, &model, &error) != TRTMC_OK)
            goto cleanup;

        if (strcmp(argv[7], "point") == 0) {
            const trtmc_frames_points_to_mask_tracks_api_v1* api = NULL;
            trtmc_point_prompt_v1 pt = {{0.0F, 0.0F}, 1U};
            trtmc_frame_object_points_v1 req = {0, 1, &pt, 1, TRTMC_POINTS_REPLACE};
            if (sscanf(argv[8], "%f,%f", &pt.point.x, &pt.point.y) != 2)
                goto cleanup;
            if (core->model_get_task_api(model, view_str(TRTMC_TASK_FRAMES_POINTS_TO_MASK_TRACKS),
                                         1, 0, &header, &error) != TRTMC_OK)
                goto cleanup;
            api = (const trtmc_frames_points_to_mask_tracks_api_v1*)header;
            sess_api = api->session_api;
            if (api->create(model, &clip, &req, NULL, &session, &initial, &error) != TRTMC_OK)
                goto cleanup;
        } else if (strcmp(argv[7], "box") == 0) {
            const trtmc_frames_box_to_mask_tracks_api_v1* api = NULL;
            trtmc_frame_object_box_v1 req = {0, 1, {0, 0, 0, 0}, NULL, 0};
            if (sscanf(argv[8], "%f,%f,%f,%f", &req.box.x_min, &req.box.y_min, &req.box.x_max,
                       &req.box.y_max) != 4)
                goto cleanup;
            if (core->model_get_task_api(model, view_str(TRTMC_TASK_FRAMES_BOX_TO_MASK_TRACKS), 1,
                                         0, &header, &error) != TRTMC_OK)
                goto cleanup;
            api = (const trtmc_frames_box_to_mask_tracks_api_v1*)header;
            sess_api = api->session_api;
            if (api->create(model, &clip, &req, NULL, &session, &initial, &error) != TRTMC_OK)
                goto cleanup;
        } else if (strcmp(argv[7], "mask") == 0) {
            const trtmc_frames_mask_to_mask_tracks_api_v1* api = NULL;
            trtmc_frame_object_mask_v1 req = {0};
            mask_buf = read_bytes(argv[8], area);
            if (!mask_buf)
                goto cleanup;
            req.frame_index = 0;
            req.object_id = 1;
            req.mask = mask_buf;
            req.mask_count = area;
            req.height = height;
            req.width = width;
            if (core->model_get_task_api(model, view_str(TRTMC_TASK_FRAMES_MASK_TO_MASK_TRACKS), 1,
                                         0, &header, &error) != TRTMC_OK)
                goto cleanup;
            api = (const trtmc_frames_mask_to_mask_tracks_api_v1*)header;
            sess_api = api->session_api;
            if (api->create(model, &clip, &req, NULL, &session, &initial, &error) != TRTMC_OK)
                goto cleanup;
        } else {
            goto cleanup;
        }
    }

    /* Free caller input buffers immediately: session must own its retained frames. */
    free(frames_buf);
    frames_buf = NULL;
    free(mask_buf);
    mask_buf = NULL;

    {
        trtmc_propagation_range_v1 range = {0, num_frames, TRTMC_PROPAGATE_FORWARD};
        trtmc_result* cur = NULL;
        trtmc_status st;
        if (sess_api->start_propagation(session, &range, &prop, &error) != TRTMC_OK)
            goto cleanup;
        while ((st = sess_api->next(prop, &cur, &error)) == TRTMC_OK) {
            if (step_idx >= num_frames || !cur) {
                if (cur)
                    core->result_release(cur);
                goto cleanup;
            }
            steps[step_idx++] = cur;
            cur = NULL;
        }
        if (st != TRTMC_END || cur != NULL || error != NULL || step_idx != num_frames) {
            if (cur)
                core->result_release(cur);
            goto cleanup;
        }
    }

    /* Release propagation, session, and model BEFORE inspecting result handles. */
    sess_api->release_propagation(prop);
    prop = NULL;
    sess_api->release(session);
    session = NULL;
    core->model_release(model);
    model = NULL;

    fputs("{\"consumer\":\"c\",\"scores\":[", stdout);
    for (uint32_t i = 0; i < num_frames; ++i) {
        trtmc_track_clip_view_v1 view = {0};
        const trtmc_track_frame_view_v1* fv = NULL;
        if (sess_api->result_view(steps[i], &view, &error) != TRTMC_OK || view.frame_count != 1)
            goto cleanup;
        fv = &view.frames[0];
        if (fv->frame_index != i || fv->height != height || fv->width != width ||
            fv->object_ids.size != 1 || fv->object_ids.data[0] != 1 ||
            fv->element_type != TRTMC_TRACK_FLOAT32 || fv->mask_kind != TRTMC_MASK_LOGITS ||
            fv->mask_byte_size != area * sizeof(float) || fv->tracker_score_count != 1 ||
            !isfinite(fv->tracker_scores[0]))
            goto cleanup;
        memcpy(all_logits + (size_t)i * area, fv->masks, area * sizeof(float));
        printf("%s%.*g", i ? "," : "", FLT_DECIMAL_DIG, (double)fv->tracker_scores[0]);
    }
    puts("]}");

    if (fwrite(all_logits, sizeof(float), (size_t)num_frames * area, stdout) !=
        (size_t)num_frames * area)
        goto cleanup;
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "C SDK error: %.*s\n", (int)msg.size, msg.data);
        core->error_release(error);
    }
    if (prop && sess_api)
        sess_api->release_propagation(prop);
    if (session && sess_api)
        sess_api->release(session);
    if (core) {
        core->result_release(initial);
        if (steps) {
            for (uint32_t i = 0; i < num_frames; ++i)
                core->result_release(steps[i]);
        }
        core->model_release(model);
    }
    free(all_logits);
    free(steps);
    free(frame_views);
    free(mask_buf);
    free(frames_buf);
    return status;
}

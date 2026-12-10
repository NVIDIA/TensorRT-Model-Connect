/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for the cosmos3 family (text_to_video). */
#include "sdk_video_check.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>
#include <trtmc/video.h>

static trtmc_string_view sv(const char* value) {
    const trtmc_string_view v = {value, strlen(value)};
    return v;
}

static void check(trtmc_status status, const trtmc_core_api_v1* core, trtmc_error** err,
                  const char* label) {
    if (status != TRTMC_OK) {
        if (core && *err) {
            const trtmc_string_view msg = core->error_message(*err);
            fprintf(stderr, "%s failed: %.*s\n", label, (int)msg.size, msg.data ? msg.data : "");
            core->error_release(*err);
        } else {
            fprintf(stderr, "%s failed\n", label);
        }
        exit(1);
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT PROMPT\n", argv[0]);
        return 2;
    }
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_error* err = NULL;
    check(trtmc_get_api(1, 0, &core), NULL, &err, "trtmc_get_api");

    if (!core || core->header.major != 1 || core->header.minor != 0 ||
        core->header.byte_size < sizeof(*core))
        return 1;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = sv(argv[2]);

    trtmc_model* model = NULL;
    check(core->model_load(sv(argv[1]), &opts, &model, &err), core, &err, "model_load");
    check(core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_VIDEO), 1, 0, &header, &err), core,
          &err, "get text_to_video");
    if (!header || header->major != 1 || header->minor != 0 ||
        header->byte_size < sizeof(trtmc_text_to_video_api_v1))
        return 1;
    const trtmc_text_to_video_api_v1* task = (const trtmc_text_to_video_api_v1*)header;

    trtmc_text_to_video_request_v1 req = {0};
    req.prompt = sv(argv[3]);

    /* Negative checks: empty prompt and unknown config */
    trtmc_text_to_video_request_v1 empty_req = {0};
    trtmc_result* dummy = NULL;
    if (task->run(model, &empty_req, NULL, &dummy, &err) != TRTMC_INVALID_ARGUMENT || dummy) {
        fprintf(stderr, "expected empty prompt to fail\n");
        return 1;
    }
    if (err) {
        core->error_release(err);
        err = NULL;
    }

    trtmc_config_entry_v1 bad_entry = {0};
    bad_entry.name = sv("unknown_option");
    bad_entry.value.kind = TRTMC_CONFIG_I64;
    bad_entry.value.as.i64 = 1;
    trtmc_config_view_v1 bad_cfg = {&bad_entry, 1};
    if (task->run(model, &req, &bad_cfg, &dummy, &err) != TRTMC_INVALID_CONFIG || dummy) {
        fprintf(stderr, "expected unknown config to fail\n");
        return 1;
    }
    if (err) {
        core->error_release(err);
        err = NULL;
    }

    trtmc_result* result = NULL;
    check(task->run(model, &req, NULL, &result, &err), core, &err, "text_to_video run");

    /* Release model before reading video result view */
    core->model_release(model);

    trtmc_video_result_view_v1 view = {0};
    check(task->result_view(result, &view, &err), core, &err, "result_view");
    const int status = report_video(view.frames, view.frame_count, view.timestamps_seconds.data,
                                    view.timestamps_seconds.size);
    core->result_release(result);
    return status;
}

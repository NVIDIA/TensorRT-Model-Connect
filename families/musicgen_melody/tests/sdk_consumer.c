/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/audio.h>
#include <trtmc/trtmc.h>

static void check(trtmc_status status, const trtmc_core_api_v1* api, trtmc_error** err,
                  const char* label) {
    if (status != TRTMC_OK) {
        if (api && *err) {
            trtmc_string_view msg = api->error_message(*err);
            fprintf(stderr, "%s failed: %.*s\n", label, (int)msg.size, msg.data ? msg.data : "");
        } else {
            fprintf(stderr, "%s failed\n", label);
        }
        if (api && *err)
            api->error_release(*err);
        exit(1);
    }
}

static trtmc_string_view sv(const char* s) {
    trtmc_string_view v;
    v.data = s;
    v.size = strlen(s);
    return v;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <bundle_path> <runtime_root>\n", argv[0]);
        return 2;
    }

    const trtmc_core_api_v1* api = NULL;
    trtmc_error* err = NULL;
    check(trtmc_get_api(1, 0, &api), NULL, &err, "trtmc_get_api");

    trtmc_load_options_v1 opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = sizeof(opts);
    opts.runtime_root = sv(argv[2]);

    trtmc_model* model = NULL;
    check(api->model_load(sv(argv[1]), &opts, &model, &err), api, &err, "model_load");

    const trtmc_api_header* task_header = NULL;
    check(api->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_AUDIO), 1, 0, &task_header, &err),
          api, &err, "model_get_task_api");
    const trtmc_text_to_audio_api_v1* task = (const trtmc_text_to_audio_api_v1*)task_header;

    trtmc_text_to_audio_request_v1 req;
    memset(&req, 0, sizeof(req));
    req.prompt = sv("A mellow jazz piano with soft drums.");

    trtmc_config_entry_v1 entries[2];
    memset(entries, 0, sizeof(entries));
    entries[0].name = sv("do_sample");
    entries[0].value.kind = TRTMC_CONFIG_BOOL;
    entries[0].value.as.boolean = 0;
    entries[1].name = sv("guidance_scale");
    entries[1].value.kind = TRTMC_CONFIG_F64;
    entries[1].value.as.f64 = 3.0;

    trtmc_config_view_v1 cfg;
    cfg.entries = entries;
    cfg.count = 2;

    trtmc_result* result = NULL;
    check(task->run(model, &req, &cfg, &result, &err), api, &err, "text_to_audio run");

    trtmc_audio_result_view_v1 view;
    memset(&view, 0, sizeof(view));
    check(task->result_view(result, &view, &err), api, &err, "text_to_audio result_view");

    if (view.audio.sample_count == 0 || view.audio.sample_rate != 32000 ||
        view.audio.channels != 1 || view.audio.samples == NULL) {
        fprintf(stderr, "unexpected audio format: count=%llu rate=%u channels=%u\n",
                (unsigned long long)view.audio.sample_count, view.audio.sample_rate,
                view.audio.channels);
        api->result_release(result);
        api->model_release(model);
        return 1;
    }
    for (uint64_t i = 0; i < view.audio.sample_count; ++i) {
        if (!isfinite(view.audio.samples[i])) {
            fprintf(stderr, "non-finite sample at index %llu\n", (unsigned long long)i);
            api->result_release(result);
            api->model_release(model);
            return 1;
        }
    }

    printf("MusicGen Melody C SDK: samples=%llu rate=%u channels=%u passed\n",
           (unsigned long long)view.audio.sample_count, view.audio.sample_rate,
           view.audio.channels);
    api->result_release(result);
    api->model_release(model);
    return 0;
}

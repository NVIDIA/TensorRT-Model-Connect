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

static trtmc_string_view sv(const char* text) {
    return (trtmc_string_view){text, strlen(text)};
}

static void check(trtmc_status status, const trtmc_core_api_v1* api, trtmc_error** error) {
    if (status == TRTMC_OK)
        return;
    if (api && *error) {
        const trtmc_string_view message = api->error_message(*error);
        fprintf(stderr, "%.*s\n", (int)message.size, message.data);
        api->error_release(*error);
    }
    exit(1);
}

int main(int argc, char** argv) {
    if (argc != 6)
        return 2;
    const trtmc_core_api_v1* api = NULL;
    trtmc_error* error = NULL;
    check(trtmc_get_api(1, 0, &api), NULL, &error);
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = sv(argv[2]);
    trtmc_model* model = NULL;
    check(api->model_load(sv(argv[1]), &options, &model, &error), api, &error);
    const trtmc_api_header* header = NULL;
    check(api->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_SPEECH), 1, 0, &header, &error), api,
          &error);
    const trtmc_text_to_speech_api_v1* task = (const trtmc_text_to_speech_api_v1*)header;
    trtmc_text_to_speech_request_v1 input = {0};
    input.text = sv(argv[3]);
    input.has_language = 1;
    input.language = sv("en");
    trtmc_config_entry_v1 entry = {0};
    entry.name = sv("seed");
    entry.value.kind = TRTMC_CONFIG_I64;
    entry.value.as.i64 = strtoll(argv[4], NULL, 10);
    const trtmc_config_view_v1 config = {&entry, 1};
    trtmc_result* result = NULL;
    check(task->run(model, &input, &config, &result, &error), api, &error);
    trtmc_audio_result_view_v1 view = {0};
    check(task->result_view(result, &view, &error), api, &error);
    int valid = view.audio.has_sample_rate && view.audio.sample_rate == 24000 &&
                view.audio.channels == 1 && view.audio.sample_count > 0 && view.audio.samples;
    for (uint64_t i = 0; valid && i < view.audio.sample_count; ++i)
        valid = isfinite(view.audio.samples[i]);
    if (valid) {
        FILE* output = fopen(argv[5], "wb");
        valid = output != NULL;
        if (output) {
            valid = fwrite(view.audio.samples, sizeof(float), view.audio.sample_count, output) ==
                    view.audio.sample_count;
            if (fclose(output) != 0)
                valid = 0;
        }
    }
    api->result_release(result);
    api->model_release(model);
    return valid ? 0 : 1;
}

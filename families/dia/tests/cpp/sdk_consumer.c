/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <string.h>

static trtmc_string_view str(const char* text) {
    return (trtmc_string_view){text, strlen(text)};
}

int check_dia_c(const char* bundle, const char* root, const struct DiaSample* cases, size_t count) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* table = NULL;
    trtmc_result* result = NULL;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = str(root);
    int ok = 0;
    if (!count || trtmc_get_api(1, 0, &core) != TRTMC_OK || !core ||
        core->header.byte_size < sizeof(*core))
        return 0;
    if (core->model_load(str(bundle), &load, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, str(TRTMC_TASK_TEXT_TO_SPEECH), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->byte_size < sizeof(trtmc_text_to_speech_api_v1))
        goto done;
    const trtmc_text_to_speech_api_v1* task = (const void*)table;
    for (size_t i = 0; i < count; ++i) {
        trtmc_text_to_speech_request_v1 input = {cases[i].text, 0, {NULL, 0}};
        trtmc_config_entry_v1 controls[] = {
            {{"max_new_tokens", 14}, {TRTMC_CONFIG_I64, {.i64 = cases[i].budget}}},
            {{"seed", 4}, {TRTMC_CONFIG_I64, {.i64 = cases[i].seed}}}};
        trtmc_config_view_v1 config = {controls, 2};
        if (i == 0) {
            controls[0].value.as.i64 = 16;
            if (task->run(model, &input, &config, &result, &error) != TRTMC_INVALID_CONFIG ||
                result || !error)
                goto done;
            core->error_release(error);
            error = NULL;
            controls[0].value.as.i64 = cases[i].budget;
        }
        if (task->run(model, &input, &config, &result, &error) != TRTMC_OK || !result)
            goto done;
        if (i + 1 == count) {
            core->model_release(model);
            model = NULL;
        }
        trtmc_audio_result_view_v1 output = {0};
        if (task->result_view(result, &output, &error) != TRTMC_OK || !output.audio.samples ||
            output.audio.sample_count != cases[i].expected.size ||
            output.audio.sample_rate != 44100 || output.audio.channels != 1 ||
            memcmp(output.audio.samples, cases[i].expected.data,
                   cases[i].expected.size * sizeof(float)) != 0)
            goto done;
        core->result_release(result);
        result = NULL;
    }
    ok = 1;
done:
    if (result)
        core->result_release(result);
    if (model)
        core->model_release(model);
    if (error)
        core->error_release(error);
    return ok;
}

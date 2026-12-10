/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view sv(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int check_music_c(const char* bundle, const char* root, trtmc_string_view lyrics,
                  const trtmc_string_view* description, int64_t budget, int64_t seed,
                  const float* expected, size_t size, uint32_t rate, uint32_t channels) {
    const trtmc_core_api_v1* api = NULL;
    const trtmc_api_header* table = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = sv(root);
    if (trtmc_get_api(1, 0, &api) != TRTMC_OK || !api || api->header.byte_size < sizeof(*api))
        return 0;
    int ok = 0;
    if (api->model_load(sv(bundle), &load, &model, &error) != TRTMC_OK ||
        api->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_AUDIO), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_text_to_audio_api_v1))
        goto done;
    const trtmc_text_to_audio_api_v1* task = (const trtmc_text_to_audio_api_v1*)table;
    const trtmc_text_to_audio_request_v1 req = {lyrics};
    trtmc_config_entry_v1 options[] = {
        {sv("seed"), {.kind = TRTMC_CONFIG_I64, .as.i64 = INT64_MAX}},
        {sv("max_new_tokens"), {.kind = TRTMC_CONFIG_I64, .as.i64 = budget}},
        {sv("description"), {.kind = TRTMC_CONFIG_STRING, .as.string = {NULL, 0}}}};
    if (description)
        options[2].value.as.string = *description;
    const trtmc_config_view_v1 cfg = {options, description ? 3 : 2};
    if (task->run(model, &req, &cfg, &result, &error) != TRTMC_INVALID_CONFIG || result)
        goto done;
    api->error_release(error);
    error = NULL;
    options[0].value.as.i64 = seed;
    if (task->run(model, &req, &cfg, &result, &error) != TRTMC_OK)
        goto done;
    api->model_release(model);
    model = NULL;
    trtmc_audio_result_view_v1 view = {0};
    ok = task->result_view(result, &view, &error) == TRTMC_OK && view.audio.has_sample_rate &&
         view.audio.sample_rate == rate && view.audio.channels == channels &&
         view.audio.sample_count == size && view.audio.samples && size &&
         memcmp(view.audio.samples, expected, size * sizeof(*expected)) == 0;
done:
    api->result_release(result);
    api->model_release(model);
    api->error_release(error);
    return ok;
}

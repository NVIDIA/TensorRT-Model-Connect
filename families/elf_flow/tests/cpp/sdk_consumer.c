/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <string.h>

static trtmc_string_view string(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

static int matches(const trtmc_text_result_view_v1* view, ElfExpected expected) {
    return view->token_ids.size == expected.ids.size && view->text.size == expected.text.size &&
           (!expected.ids.size ||
            (view->token_ids.data && memcmp(view->token_ids.data, expected.ids.data,
                                            expected.ids.size * sizeof(int32_t)) == 0)) &&
           (!expected.text.size || (view->text.data && memcmp(view->text.data, expected.text.data,
                                                              expected.text.size) == 0));
}

static const trtmc_api_header* task(const trtmc_core_api_v1* core, trtmc_model* model,
                                    const char* name, size_t size, trtmc_error** error) {
    const trtmc_api_header* table = NULL;
    if (core->model_get_task_api(model, string(name), 1, 0, &table, error) != TRTMC_OK || !table ||
        table->major != 1 || table->minor != 0 || table->byte_size < size)
        return NULL;
    return table;
}

int check_elf_c(const char* path, const char* runtime_root, const ElfSample* sample) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.minor != 0 || core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = string(runtime_root);
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    trtmc_text_result_view_v1 view = {0};
    int ok = 0;
    if (core->model_load(string(path), &options, &model, &error) != TRTMC_OK)
        goto done;
    if (sample->source.size) {
        const trtmc_conditional_text_generation_api_v1* api = (const void*)task(
            core, model, TRTMC_TASK_CONDITIONAL_TEXT_GENERATION, sizeof(*api), &error);
        trtmc_conditional_text_generation_request_v1 input = {0};
        input.source.kind = TRTMC_TEXT_UTF8;
        input.source.as.text = sample->source;
        if (!api ||
            api->run(model, &input, &sample->primary_options, &result, &error) != TRTMC_OK ||
            api->result_view(result, &view, &error) != TRTMC_OK)
            goto done;
    } else {
        const trtmc_unconditional_text_generation_api_v1* api = (const void*)task(
            core, model, TRTMC_TASK_UNCONDITIONAL_TEXT_GENERATION, sizeof(*api), &error);
        if (!api || api->run(model, &sample->primary_options, &result, &error) != TRTMC_OK ||
            api->result_view(result, &view, &error) != TRTMC_OK)
            goto done;
    }
    if (!matches(&view, sample->primary_output))
        goto done;
    core->result_release(result);
    result = NULL;
    const trtmc_config_entry_v1 bad = {string("seed"),
                                       {.kind = TRTMC_CONFIG_I64, .as.i64 = INT64_MAX}};
    const trtmc_config_view_v1 invalid = {&bad, 1};
    if (sample->replay.condition_latents.size) {
        const trtmc_latent_conditioned_text_generation_api_v1* api = (const void*)task(
            core, model, TRTMC_TASK_LATENT_CONDITIONED_TEXT_GENERATION, sizeof(*api), &error);
        if (!api ||
            api->run(model, &sample->replay, &invalid, &result, &error) != TRTMC_INVALID_CONFIG ||
            result)
            goto done;
        core->error_release(error);
        error = NULL;
        if (api->run(model, &sample->replay, &sample->replay_options, &result, &error) != TRTMC_OK)
            goto done;
        core->model_release(model);
        model = NULL;
        if (api->result_view(result, &view, &error) != TRTMC_OK)
            goto done;
    } else {
        const trtmc_latent_replay_to_text_api_v1* api =
            (const void*)task(core, model, TRTMC_TASK_LATENT_REPLAY_TO_TEXT, sizeof(*api), &error);
        const trtmc_latent_replay_text_request_v1 input = {
            sample->replay.initial_latents, sample->replay.prompt, sample->replay.sde_noises};
        if (!api || api->run(model, &input, &invalid, &result, &error) != TRTMC_INVALID_CONFIG ||
            result)
            goto done;
        core->error_release(error);
        error = NULL;
        if (api->run(model, &input, &sample->replay_options, &result, &error) != TRTMC_OK)
            goto done;
        core->model_release(model);
        model = NULL;
        if (api->result_view(result, &view, &error) != TRTMC_OK)
            goto done;
    }
    ok = matches(&view, sample->replay_output);
done:
    core->result_release(result);
    core->error_release(error);
    core->model_release(model);
    return ok;
}

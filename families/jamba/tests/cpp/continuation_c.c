/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

static int matches_result(const trtmc_text_continuation_api_v1* task, trtmc_result* result,
                          trtmc_i32_view expected_ids, trtmc_string_view expected_text,
                          trtmc_error** error) {
    trtmc_text_result_view_v1 view = {0};
    return task->result_view(result, &view, error) == TRTMC_OK &&
           view.token_ids.size == expected_ids.size && view.text.size == expected_text.size &&
           (!view.token_ids.size || !memcmp(view.token_ids.data, expected_ids.data,
                                            view.token_ids.size * sizeof(int32_t))) &&
           (!view.text.size || !memcmp(view.text.data, expected_text.data, view.text.size));
}

static int matches_default(const trtmc_core_api_v1* core, const trtmc_model* model,
                           int64_t expected, trtmc_error** error) {
    const trtmc_string_view task = text(TRTMC_TASK_TEXT_CONTINUATION);
    const trtmc_string_view key = text("max_new_tokens");
    uint64_t count = 0;
    if (core->config_field_count(model, task, 1, 0, &count, error) != TRTMC_OK)
        return 0;
    for (uint64_t index = 0; index < count; ++index) {
        trtmc_config_field_v1 field = {0};
        if (core->config_field_info(model, task, 1, 0, index, &field, error) != TRTMC_OK)
            return 0;
        if (field.name.size == key.size && !memcmp(field.name.data, key.data, key.size))
            return field.kind == TRTMC_CONFIG_I64 && field.has_fixed_default &&
                   field.default_value.kind == TRTMC_CONFIG_I64 &&
                   field.default_value.as.i64 == expected;
    }
    return 0;
}

int verify_jamba_c(const char* bundle, const char* runtime, trtmc_string_view oversized,
                   trtmc_string_view prompt, trtmc_i32_view prefix, const int64_t* limit,
                   int64_t expected_default, trtmc_i32_view expected_ids,
                   trtmc_string_view expected_text) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* table = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    int ok = 0;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.minor != 0 || core->header.byte_size < sizeof(*core))
        return 0;
    options.struct_size = sizeof(options);
    options.runtime_root = text(runtime);
    if (core->model_load(text(bundle), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, text(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !matches_default(core, model, expected_default, &error) || !table || table->major != 1 ||
        table->minor != 0 || table->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto done;
    const trtmc_text_continuation_api_v1* task = (const trtmc_text_continuation_api_v1*)table;
    trtmc_text_continuation_request_v1 input = {
        .prefix = {.kind = TRTMC_TEXT_UTF8, .as.text = oversized}};
    trtmc_config_entry_v1 max_tokens = {text("max_new_tokens"),
                                        {.kind = TRTMC_CONFIG_I64, .as.i64 = limit ? *limit : 0}};
    const trtmc_config_view_v1 config = {&max_tokens, limit ? 1u : 0u};
    if (task->run(model, &input, &config, &result, &error) != TRTMC_INVALID_ARGUMENT || result) {
        fputs("C11 expected INVALID_ARGUMENT and no result for the oversized prefix\n", stderr);
        goto done;
    }
    core->error_release(error);
    error = NULL;
    input.prefix.as.text = prompt;
    if (task->run(model, &input, &config, &result, &error) != TRTMC_OK ||
        !matches_result(task, result, expected_ids, expected_text, &error))
        goto done;
    core->result_release(result);
    result = NULL;
    input.prefix = (trtmc_text_source_v1){.kind = TRTMC_TEXT_TOKEN_IDS, .as.token_ids = prefix};
    if (task->run(model, &input, &config, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    ok = matches_result(task, result, expected_ids, expected_text, &error);
done:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(result);
    core->model_release(model);
    return ok;
}

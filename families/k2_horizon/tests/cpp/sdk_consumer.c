/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view string_view(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int k2_check_c(const char* path, const char* runtime, trtmc_i32_view prefix, int64_t limit,
               trtmc_i32_view expected, trtmc_string_view text) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* table = NULL;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = string_view(runtime);
    int ok = 0;
    if (core->model_load(string_view(path), &load, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, string_view(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &table,
                                 &error) != TRTMC_OK ||
        !table || table->major != 1 || table->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto done;
    const trtmc_text_continuation_api_v1* task = (const void*)table;
    trtmc_text_continuation_request_v1 request = {0};
    request.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
    const int32_t bad = -1;
    request.prefix.as.token_ids = (trtmc_i32_view){&bad, 1};
    const trtmc_config_entry_v1 entry = {string_view("max_new_tokens"),
                                         {.kind = TRTMC_CONFIG_I64, .as.i64 = limit}};
    const trtmc_config_view_v1 options = {&entry, 1};
    if (task->run(model, &request, &options, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    request.prefix.as.token_ids = prefix;
    if (task->run(model, &request, &options, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 output = {0};
    if (task->result_view(result, &output, &error) != TRTMC_OK ||
        output.token_ids.size != expected.size || output.text.size != text.size)
        goto done;
    ok = (!expected.size ||
          (output.token_ids.data &&
           memcmp(output.token_ids.data, expected.data, expected.size * sizeof(int32_t)) == 0)) &&
         (!text.size || (output.text.data && memcmp(output.text.data, text.data, text.size) == 0));
done:
    core->result_release(result);
    core->model_release(model);
    core->error_release(error);
    return ok;
}

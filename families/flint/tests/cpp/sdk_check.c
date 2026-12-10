/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_check.h"

#include <string.h>
static trtmc_string_view sv(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}
int flint_check_c(const char* path, const char* root, trtmc_i32_view prefix,
                  trtmc_i32_view expected, trtmc_string_view text, int64_t budget) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = sv(root);
    trtmc_error* error = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    const trtmc_api_header* table = NULL;
    int ok = 0;
    if (core->model_load(sv(path), &load, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto done;
    const trtmc_text_continuation_api_v1* api = (const void*)table;
    trtmc_text_continuation_request_v1 request = {0};
    request.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
    const int32_t invalid = -1;
    request.prefix.as.token_ids = (trtmc_i32_view){&invalid, 1};
    if (api->run(model, &request, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    request.prefix.as.token_ids = prefix;
    const trtmc_config_entry_v1 entry = {sv("max_new_tokens"),
                                         {.kind = TRTMC_CONFIG_I64, .as.i64 = budget}};
    const trtmc_config_view_v1 opts = {&entry, 1};
    if (api->run(model, &request, &opts, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 out = {0};
    if (api->result_view(result, &out, &error) != TRTMC_OK || out.token_ids.size != expected.size ||
        out.text.size != text.size ||
        (expected.size && (!out.token_ids.data || memcmp(out.token_ids.data, expected.data,
                                                         expected.size * sizeof(int32_t)))) ||
        (text.size && (!out.text.data || memcmp(out.text.data, text.data, text.size))))
        goto done;
    ok = 1;
done:
    core->result_release(result);
    core->error_release(error);
    core->model_release(model);
    return ok;
}

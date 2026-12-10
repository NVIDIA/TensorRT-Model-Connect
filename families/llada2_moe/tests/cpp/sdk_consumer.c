/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view sv(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

static int equals(const trtmc_text_result_view_v1* view, trtmc_i32_view ids,
                  trtmc_string_view text) {
    return view->token_ids.size == ids.size && view->text.size == text.size &&
           (!ids.size || (view->token_ids.data &&
                          !memcmp(view->token_ids.data, ids.data, ids.size * sizeof(*ids.data)))) &&
           (!text.size || (view->text.data && !memcmp(view->text.data, text.data, text.size)));
}

trtmc_model* open_llada2_c(const char* bundle, const char* root) {
    const trtmc_core_api_v1* api = NULL;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = sv(root);
    if (trtmc_get_api(1, 0, &api) != TRTMC_OK || !api || api->header.byte_size < sizeof(*api))
        return NULL;
    if (api->model_load(sv(bundle), &load, &model, &error) != TRTMC_OK) {
        if (error) {
            const trtmc_string_view why = api->error_message(error);
            if (why.data && why.size)
                fwrite(why.data, 1, why.size, stderr);
            fputc('\n', stderr);
        }
        api->error_release(error);
        return NULL;
    }
    return model;
}

void close_llada2_c(trtmc_model* model) {
    const trtmc_core_api_v1* api = NULL;
    if (model && trtmc_get_api(1, 0, &api) == TRTMC_OK)
        api->model_release(model);
}

int check_llada2_moe_c(trtmc_model** owner, int last, trtmc_string_view prompt,
                       trtmc_i32_view prefix, const trtmc_config_view_v1* text_config,
                       const trtmc_config_view_v1* id_config, trtmc_i32_view ids,
                       trtmc_string_view text) {
    const trtmc_core_api_v1* api = NULL;
    const trtmc_api_header* table = NULL;
    trtmc_model* model = *owner;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    if (trtmc_get_api(1, 0, &api) != TRTMC_OK || !api)
        return 0;
    int ok = 0;
    const char* stage = "task discovery";
    if (api->model_get_task_api(model, sv(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto done;
    const trtmc_text_continuation_api_v1* task = (const trtmc_text_continuation_api_v1*)table;
    trtmc_text_continuation_request_v1 req = {0};
    req.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
    stage = "invalid token status";
    const int32_t invalid = -1;
    req.prefix.as.token_ids = (trtmc_i32_view){&invalid, 1};
    if (task->run(model, &req, id_config, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    api->error_release(error);
    error = NULL;
    stage = "protected prefix status";
    const int32_t masked[] = {120, 156895};
    req.prefix.as.token_ids = (trtmc_i32_view){masked, 2};
    if (task->run(model, &req, id_config, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    api->error_release(error);
    error = NULL;
    req.prefix.as.token_ids = prefix;
    stage = "invalid config status";
    const trtmc_config_entry_v1 bad_limit = {sv("max_new_tokens"),
                                             {.kind = TRTMC_CONFIG_I64, .as.i64 = 0}};
    const trtmc_config_view_v1 invalid_config = {&bad_limit, 1};
    if (task->run(model, &req, &invalid_config, &result, &error) != TRTMC_INVALID_CONFIG || result)
        goto done;
    api->error_release(error);
    error = NULL;
    trtmc_text_result_view_v1 view = {0};
    stage = "raw text result";
    req.prefix.kind = TRTMC_TEXT_UTF8;
    req.prefix.as.text = prompt;
    if (task->run(model, &req, text_config, &result, &error) != TRTMC_OK ||
        task->result_view(result, &view, &error) != TRTMC_OK || !equals(&view, ids, text))
        goto done;
    api->result_release(result);
    result = NULL;
    stage = "preframed token result";
    req.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
    req.prefix.as.token_ids = prefix;
    if (task->run(model, &req, id_config, &result, &error) != TRTMC_OK)
        goto done;
    if (last) {
        api->model_release(model);
        *owner = NULL;
    }
    ok = task->result_view(result, &view, &error) == TRTMC_OK && equals(&view, ids, text);
done:
    if (!ok) {
        fprintf(stderr, "llada2_moe C11 %s failed", stage);
        if (error) {
            const trtmc_string_view why = api->error_message(error);
            fputs(": ", stderr);
            if (why.data && why.size)
                fwrite(why.data, 1, why.size, stderr);
        }
        fputc('\n', stderr);
    }
    api->result_release(result);
    api->error_release(error);
    return ok;
}

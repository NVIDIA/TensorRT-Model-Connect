/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* str) {
    return (trtmc_string_view){str, strlen(str)};
}

int verify_bros_c(const char* path, const char* runtime,
                  trtmc_document_tokens_to_token_and_pooled_features_request_v1 input,
                  trtmc_f32_matrix_view_v1 token_features, trtmc_f32_view pooled_features) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* h = NULL;
    const trtmc_document_tokens_to_token_and_pooled_features_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    int ok = 0;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.minor != 0 || core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = text(runtime);
    if (core->model_load(text(path), &opts, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model,
                                 text(TRTMC_TASK_DOCUMENT_TOKENS_TO_TOKEN_AND_POOLED_FEATURES), 1,
                                 0, &h, &error) != TRTMC_OK ||
        !h || h->major != 1 || h->minor != 0 || h->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_document_tokens_to_token_and_pooled_features_api_v1*)h;
    trtmc_config_entry_v1 entry = {text("pooling"), {.kind = TRTMC_CONFIG_I64, .as.i64 = 1}};
    const trtmc_config_view_v1 unexpected = {&entry, 1};
    if (task->run(model, &input, &unexpected, &result, &error) != TRTMC_INVALID_CONFIG || result)
        goto done;
    core->error_release(error);
    error = NULL;
    if (task->run(model, &input, NULL, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_document_token_and_pooled_features_view_v1 view = {0};
    if (task->result_view(result, &view, &error) == TRTMC_OK &&
        view.token_features.rows == token_features.rows && view.token_features.columns == 768 &&
        view.token_features.count == token_features.count &&
        view.token_features.rows == input.token_ids.size && view.pooled_features.size == 768 &&
        view.pooled_features.size == pooled_features.size &&
        !memcmp(view.token_features.data, token_features.data,
                token_features.count * sizeof(float)) &&
        !memcmp(view.pooled_features.data, pooled_features.data,
                pooled_features.size * sizeof(float)))
        ok = 1;
done:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        if (message.size)
            fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return ok;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for ERNIE end-to-end validation:
 *   test_ernie_sdk_c <bundle> <runtime_root> <text>
 */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view sv(const char* text) {
    trtmc_string_view view = {text, strlen(text)};
    return view;
}

static int equal(trtmc_string_view view, const char* text) {
    return view.size == strlen(text) && memcmp(view.data, text, view.size) == 0;
}

static int print_f32_array(const float* values, uint64_t count) {
    putchar('[');
    for (uint64_t i = 0; i < count; ++i) {
        if (!isfinite(values[i]))
            return 0;
        if (printf("%s%.9g", i ? "," : "", values[i]) < 0)
            return 0;
    }
    putchar(']');
    return 1;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* emb_hdr = NULL;
    const trtmc_api_header* pool_hdr = NULL;
    const trtmc_api_header* tok_hdr = NULL;
    const trtmc_text_to_embedding_api_v1* emb_api = NULL;
    const trtmc_text_to_pooled_features_api_v1* pool_api = NULL;
    const trtmc_text_to_token_features_api_v1* tok_api = NULL;
    trtmc_model* model = NULL;
    trtmc_result* emb_res = NULL;
    trtmc_result* pool_res = NULL;
    trtmc_result* tok_res = NULL;
    trtmc_error* err = NULL;
    trtmc_load_options_v1 opts = {0};
    trtmc_text_to_embedding_request_v1 emb_req = {0};
    trtmc_text_to_pooled_features_request_v1 pool_req = {0};
    trtmc_text_to_token_features_request_v1 tok_req = {0};
    trtmc_semantic_embedding_view_v1 emb_view = {0};
    trtmc_pooled_features_view_v1 pool_view = {0};
    trtmc_token_features_view_v1 tok_view = {0};
    uint64_t field_count = 0;
    int status = 1;

    if (argc != 4 || trtmc_get_api(1, 0, &core) != TRTMC_OK)
        return 2;

    opts.struct_size = sizeof(opts);
    opts.runtime_root = sv(argv[2]);
    if (core->model_load(sv(argv[1]), &opts, &model, &err) != TRTMC_OK)
        goto cleanup;

    if (core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_EMBEDDING), 1, 0, &emb_hdr, &err) !=
            TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_POOLED_FEATURES), 1, 0, &pool_hdr,
                                 &err) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_TOKEN_FEATURES), 1, 0, &tok_hdr,
                                 &err) != TRTMC_OK)
        goto cleanup;

    emb_api = (const trtmc_text_to_embedding_api_v1*)emb_hdr;
    pool_api = (const trtmc_text_to_pooled_features_api_v1*)pool_hdr;
    tok_api = (const trtmc_text_to_token_features_api_v1*)tok_hdr;

    if (core->config_field_count(model, sv(TRTMC_TASK_TEXT_TO_EMBEDDING), 1, 0, &field_count,
                                 &err) != TRTMC_OK ||
        field_count != 0)
        goto cleanup;

    emb_req.text = sv(argv[3]);
    emb_req.role = TRTMC_EMBEDDING_DEFAULT;
    if (emb_api->run(model, &emb_req, NULL, &emb_res, &err) != TRTMC_OK)
        goto cleanup;

    pool_req.text.kind = TRTMC_TEXT_UTF8;
    pool_req.text.as.text = sv(argv[3]);
    if (pool_api->run(model, &pool_req, NULL, &pool_res, &err) != TRTMC_OK)
        goto cleanup;

    tok_req.text.kind = TRTMC_TEXT_UTF8;
    tok_req.text.as.text = sv(argv[3]);
    if (tok_api->run(model, &tok_req, NULL, &tok_res, &err) != TRTMC_OK)
        goto cleanup;

    /* Release the model before reading views to verify result ownership. */
    core->model_release(model);
    model = NULL;

    if (emb_api->result_view(emb_res, &emb_view, &err) != TRTMC_OK || emb_view.count == 0 ||
        !equal(emb_view.pooling, "mean") || !equal(emb_view.normalization, "none"))
        goto cleanup;
    if (pool_api->result_view(pool_res, &pool_view, &err) != TRTMC_OK || pool_view.count == 0 ||
        !equal(pool_view.pooling, "cls") || !equal(pool_view.normalization, "none"))
        goto cleanup;
    if (tok_api->result_view(tok_res, &tok_view, &err) != TRTMC_OK ||
        tok_view.features.count == 0 || tok_view.token_count != tok_view.features.rows)
        goto cleanup;

    printf("{\"embedding\":");
    if (!print_f32_array(emb_view.values, emb_view.count))
        goto cleanup;
    printf(",\"pooled\":");
    if (!print_f32_array(pool_view.values, pool_view.count))
        goto cleanup;
    printf(",\"token_ids\":[");
    for (uint64_t i = 0; i < tok_view.token_count; ++i)
        printf("%s%lld", i ? "," : "", (long long)tok_view.tokens[i].token_id);
    printf("],\"token_shape\":[%llu,%llu],\"token_values\":",
           (unsigned long long)tok_view.features.rows,
           (unsigned long long)tok_view.features.columns);
    if (!print_f32_array(tok_view.features.data, tok_view.features.count))
        goto cleanup;
    printf("}\n");
    if (fflush(stdout) == 0 && !ferror(stdout))
        status = 0;

cleanup:
    if (err != NULL) {
        const trtmc_string_view msg = core->error_message(err);
        fprintf(stderr, "%.*s\n", (int)msg.size, msg.data ? msg.data : "");
    }
    core->error_release(err);
    core->result_release(tok_res);
    core->result_release(pool_res);
    core->result_release(emb_res);
    core->model_release(model);
    return status;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for RoCBert end-to-end validation:
 *   test_roc_bert_sdk_c <bundle> <runtime_root> <text>
 */

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view sv(const char* text) {
    const trtmc_string_view view = {text, (uint64_t)strlen(text)};
    return view;
}

static int equal(trtmc_string_view view, const char* text) {
    return view.size == strlen(text) && memcmp(view.data, text, view.size) == 0;
}

static int print_f32_array(const float* values, uint64_t count) {
    uint64_t i;
    putchar('[');
    for (i = 0; i < count; ++i) {
        if (!isfinite(values[i]))
            return 0;
        if (printf("%s%.*g", i ? "," : "", FLT_DECIMAL_DIG, (double)values[i]) < 0)
            return 0;
    }
    putchar(']');
    return 1;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* mlm_hdr = NULL;
    const trtmc_api_header* pool_hdr = NULL;
    const trtmc_api_header* tok_hdr = NULL;
    const trtmc_masked_text_to_token_scores_api_v1* mlm_api = NULL;
    const trtmc_text_to_pooled_features_api_v1* pool_api = NULL;
    const trtmc_text_to_token_features_api_v1* tok_api = NULL;
    trtmc_model* model = NULL;
    trtmc_result* mlm_res = NULL;
    trtmc_result* pool_res = NULL;
    trtmc_result* tok_res = NULL;
    trtmc_error* err = NULL;
    trtmc_load_options_v1 opts = {0};
    trtmc_masked_text_to_token_scores_request_v1 mlm_req = {0};
    trtmc_text_to_pooled_features_request_v1 pool_req = {0};
    trtmc_text_to_token_features_request_v1 tok_req = {0};
    trtmc_vocabulary_scores_view_v1 mlm_view = {0};
    trtmc_pooled_features_view_v1 pool_view = {0};
    trtmc_token_features_view_v1 tok_view = {0};
    uint64_t field_count = 0;
    uint64_t i;
    int status = 1;

    if (argc != 4 || trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 2;

    opts.struct_size = sizeof(opts);
    opts.runtime_root = sv(argv[2]);
    if (core->model_load(sv(argv[1]), &opts, &model, &err) != TRTMC_OK)
        goto cleanup;

    if (core->model_get_task_api(model, sv(TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES), 1, 0, &mlm_hdr,
                                 &err) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_POOLED_FEATURES), 1, 0, &pool_hdr,
                                 &err) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_TOKEN_FEATURES), 1, 0, &tok_hdr,
                                 &err) != TRTMC_OK)
        goto cleanup;

    mlm_api = (const trtmc_masked_text_to_token_scores_api_v1*)mlm_hdr;
    pool_api = (const trtmc_text_to_pooled_features_api_v1*)pool_hdr;
    tok_api = (const trtmc_text_to_token_features_api_v1*)tok_hdr;

    if (core->config_field_count(model, sv(TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES), 1, 0,
                                 &field_count, &err) != TRTMC_OK ||
        field_count != 0)
        goto cleanup;

    mlm_req.text.kind = TRTMC_TEXT_UTF8;
    mlm_req.text.as.text = sv(argv[3]);
    if (mlm_api->run(model, &mlm_req, NULL, &mlm_res, &err) != TRTMC_OK)
        goto cleanup;

    pool_req.text.kind = TRTMC_TEXT_UTF8;
    pool_req.text.as.text = sv(argv[3]);
    if (pool_api->run(model, &pool_req, NULL, &pool_res, &err) != TRTMC_OK)
        goto cleanup;

    tok_req.text.kind = TRTMC_TEXT_UTF8;
    tok_req.text.as.text = sv(argv[3]);
    if (tok_api->run(model, &tok_req, NULL, &tok_res, &err) != TRTMC_OK)
        goto cleanup;

    /* Verify results outlive model_release. */
    core->model_release(model);
    model = NULL;

    if (mlm_api->result_view(mlm_res, &mlm_view, &err) != TRTMC_OK || mlm_view.logits.rows == 0 ||
        mlm_view.logits.rows != mlm_view.position_count ||
        !equal(mlm_view.vocabulary_id, "roc_bert"))
        goto cleanup;
    if (pool_api->result_view(pool_res, &pool_view, &err) != TRTMC_OK || pool_view.count == 0 ||
        !equal(pool_view.pooling, "cls") || !equal(pool_view.normalization, "none"))
        goto cleanup;
    if (tok_api->result_view(tok_res, &tok_view, &err) != TRTMC_OK ||
        tok_view.features.count == 0 || tok_view.token_count != tok_view.features.rows)
        goto cleanup;

    printf("{\"masked_shape\":[%" PRIu64 ",%" PRIu64 "],\"masked_positions\":[",
           mlm_view.logits.rows, mlm_view.logits.columns);
    for (i = 0; i < mlm_view.position_count; ++i)
        printf("%s%" PRIu64, i ? "," : "", mlm_view.positions[i].token_index);
    printf("],\"masked_logits\":");
    if (!print_f32_array(mlm_view.logits.data, mlm_view.logits.count))
        goto cleanup;
    printf(",\"pooled\":");
    if (!print_f32_array(pool_view.values, pool_view.count))
        goto cleanup;
    printf(",\"token_ids\":[");
    for (i = 0; i < tok_view.token_count; ++i)
        printf("%s%" PRId64, i ? "," : "", tok_view.tokens[i].token_id);
    printf("],\"token_shape\":[%" PRIu64 ",%" PRIu64 "],\"token_values\":", tok_view.features.rows,
           tok_view.features.columns);
    if (!print_f32_array(tok_view.features.data, tok_view.features.count))
        goto cleanup;
    printf("}\n");
    if (fflush(stdout) == 0 && !ferror(stdout))
        status = 0;

cleanup:
    if (err != NULL && core != NULL) {
        const trtmc_string_view msg = core->error_message(err);
        fprintf(stderr, "%.*s\n", (int)msg.size, msg.data ? msg.data : "");
    }
    if (core != NULL) {
        core->error_release(err);
        core->result_release(tok_res);
        core->result_release(pool_res);
        core->result_release(mlm_res);
        core->model_release(model);
    }
    return status;
}

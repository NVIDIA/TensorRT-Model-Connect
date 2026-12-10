/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view sv(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}
static int same_string(trtmc_string_view a, trtmc_string_view b) {
    return a.size == b.size && (!a.size || (a.data && b.data && !memcmp(a.data, b.data, a.size)));
}

int dinov3_same_features(const trtmc_image_token_and_pooled_features_view_v1* a,
                         const trtmc_image_token_and_pooled_features_view_v1* b) {
    const trtmc_f32_matrix_view_v1 m = a->tokens.features, n = b->tokens.features;
    if (!m.data || !n.data || m.rows != n.rows || m.columns != n.columns || m.count != n.count ||
        !a->tokens.tokens || a->tokens.token_count != b->tokens.token_count ||
        a->tokens.grid_rows != b->tokens.grid_rows ||
        a->tokens.grid_columns != b->tokens.grid_columns || !a->pooled.values ||
        a->pooled.count != b->pooled.count || m.count > SIZE_MAX / sizeof(float) ||
        a->pooled.count > SIZE_MAX / sizeof(float) ||
        memcmp(m.data, n.data, m.count * sizeof(float)) ||
        memcmp(a->pooled.values, b->pooled.values, a->pooled.count * sizeof(float)) ||
        !same_string(a->pooled.pooling, b->pooled.pooling) ||
        !same_string(a->pooled.normalization, b->pooled.normalization))
        return 0;
    for (uint64_t i = 0; i < a->tokens.token_count; ++i) {
        const trtmc_image_feature_token_v1 x = a->tokens.tokens[i], y = b->tokens.tokens[i];
        if (x.role != y.role || x.grid_row != y.grid_row || x.grid_column != y.grid_column ||
            x.x_min != y.x_min || x.y_min != y.y_min || x.x_max != y.x_max || x.y_max != y.y_max)
            return 0;
    }
    return 1;
}
int dinov3_check_c(const char* bundle, const char* runtime, trtmc_image_input_v1 image,
                   const trtmc_image_token_and_pooled_features_view_v1* expected) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    const trtmc_api_header* h = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = sv(runtime);
    int ok = 0;
    if (core->model_load(sv(bundle), &opts, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_IMAGE_TO_TOKEN_AND_POOLED_FEATURES), 1, 0, &h,
                                 &error) != TRTMC_OK ||
        !h || h->major != 1 || h->minor != 0 ||
        h->byte_size < sizeof(trtmc_image_to_token_and_pooled_features_api_v1))
        goto done;
    const trtmc_image_to_token_and_pooled_features_api_v1* task =
        (const trtmc_image_to_token_and_pooled_features_api_v1*)h;
    trtmc_image_to_token_and_pooled_features_request_v1 req = {image};
    req.image.byte_size--;
    if (task->run(model, &req, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    req.image = image;
    if (task->run(model, &req, NULL, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_image_token_and_pooled_features_view_v1 view = {0};
    if (task->result_view(result, &view, &error) == TRTMC_OK)
        ok = dinov3_same_features(&view, expected);
done:
    if (error) {
        const trtmc_string_view msg = core->error_message(error);
        if (msg.size)
            fwrite(msg.data, 1, (size_t)msg.size, stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return ok;
}

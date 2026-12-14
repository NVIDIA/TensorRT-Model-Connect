/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for C-RADIO end-to-end validation. */
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

_Static_assert(sizeof(float) == 4, "input uses float32");

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static uint32_t dimension(const char* text_value) {
    char* end = NULL;
    uintmax_t value;
    errno = 0;
    value = strtoumax(text_value, &end, 10);
    if (errno || end == text_value || *end || value != 432)
        return 0;
    return (uint32_t)value;
}

static int view_equals(trtmc_string_view view, const char* expected) {
    const size_t expected_len = strlen(expected);
    return view.size == expected_len && view.data != NULL &&
           memcmp(view.data, expected, expected_len) == 0;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_image_to_token_and_pooled_features_api_v1* joint_api = NULL;
    const trtmc_image_to_token_features_api_v1* token_api = NULL;
    const trtmc_image_to_pooled_features_api_v1* pooled_api = NULL;
    trtmc_model* model = NULL;
    trtmc_result* joint_result = NULL;
    trtmc_result* token_result = NULL;
    trtmc_result* pooled_result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_image_to_token_and_pooled_features_request_v1 joint_req = {0};
    trtmc_image_to_token_features_request_v1 token_req = {0};
    trtmc_image_to_pooled_features_request_v1 pooled_req = {0};
    trtmc_image_token_and_pooled_features_view_v1 joint_view = {0};
    trtmc_image_token_features_view_v1 token_view = {0};
    trtmc_pooled_features_view_v1 pooled_view = {0};
    float* input = NULL;
    FILE* file = NULL;
    FILE* out_tokens = NULL;
    uint32_t height, width;
    size_t count;
    uint64_t i, field_count = 0;
    int status = 1;

    if (argc != 7) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH OUT_TOKENS_F32\n",
                argv[0]);
        return 2;
    }
    height = dimension(argv[4]);
    width = dimension(argv[5]);
    if (!height || !width || (size_t)height > SIZE_MAX / width / 3 / sizeof(float)) {
        fprintf(stderr, "invalid or overflowing image dimensions\n");
        return 2;
    }
    count = (size_t)height * width * 3;
    input = (float*)malloc(count * sizeof(float));
    file = fopen(argv[3], "rb");
    if (!input || !file || fread(input, sizeof(float), count, file) != count ||
        fgetc(file) != EOF || ferror(file)) {
        fprintf(stderr, "input must contain exactly HEIGHT x WIDTH x 3 float32 RGB values\n");
        goto cleanup;
    }
    fclose(file);
    file = NULL;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain the v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;

    if (core->model_get_task_api(model, text(TRTMC_TASK_IMAGE_TO_TOKEN_AND_POOLED_FEATURES), 1, 0,
                                 &header, &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(*joint_api)) {
        fprintf(stderr, "incomplete image_to_token_and_pooled_features C table\n");
        goto cleanup;
    }
    joint_api = (const trtmc_image_to_token_and_pooled_features_api_v1*)header;

    if (core->model_get_task_api(model, text(TRTMC_TASK_IMAGE_TO_TOKEN_FEATURES), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(*token_api)) {
        fprintf(stderr, "incomplete image_to_token_features C table\n");
        goto cleanup;
    }
    token_api = (const trtmc_image_to_token_features_api_v1*)header;

    if (core->model_get_task_api(model, text(TRTMC_TASK_IMAGE_TO_POOLED_FEATURES), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(*pooled_api)) {
        fprintf(stderr, "incomplete image_to_pooled_features C table\n");
        goto cleanup;
    }
    pooled_api = (const trtmc_image_to_pooled_features_api_v1*)header;

    if (core->config_field_count(model, text(TRTMC_TASK_IMAGE_TO_TOKEN_AND_POOLED_FEATURES), 1, 0,
                                 &field_count, &error) != TRTMC_OK ||
        field_count != 0) {
        fprintf(stderr, "C-RADIO must expose no runtime Config fields\n");
        goto cleanup;
    }

    joint_req.image =
        (trtmc_image_input_v1){input, count * sizeof(float), height, width, 3, TRTMC_IMAGE_FLOAT32};
    token_req.image = joint_req.image;
    pooled_req.image = joint_req.image;

    if (joint_api->run(model, &joint_req, NULL, &joint_result, &error) != TRTMC_OK)
        goto cleanup;
    if (token_api->run(model, &token_req, NULL, &token_result, &error) != TRTMC_OK)
        goto cleanup;
    if (pooled_api->run(model, &pooled_req, NULL, &pooled_result, &error) != TRTMC_OK)
        goto cleanup;

    free(input);
    input = NULL;
    core->model_release(model);
    model = NULL;

    if (joint_api->result_view(joint_result, &joint_view, &error) != TRTMC_OK ||
        token_api->result_view(token_result, &token_view, &error) != TRTMC_OK ||
        pooled_api->result_view(pooled_result, &pooled_view, &error) != TRTMC_OK) {
        goto cleanup;
    }

    if (joint_view.tokens.features.rows != token_view.features.rows ||
        joint_view.tokens.features.columns != token_view.features.columns ||
        joint_view.tokens.features.count != token_view.features.count ||
        joint_view.tokens.grid_rows != token_view.grid_rows ||
        joint_view.tokens.grid_columns != token_view.grid_columns ||
        joint_view.tokens.token_count != token_view.token_count ||
        joint_view.pooled.count != 3840 || pooled_view.count != 3840 ||
        !view_equals(joint_view.pooled.pooling, "cls") ||
        !view_equals(joint_view.pooled.normalization, "none") ||
        !view_equals(pooled_view.pooling, "cls") ||
        !view_equals(pooled_view.normalization, "none")) {
        fprintf(stderr, "C-RADIO C task outputs disagree in shape or metadata\n");
        goto cleanup;
    }

    for (i = 0; i < joint_view.tokens.features.count; ++i) {
        if (!isfinite(joint_view.tokens.features.data[i]) ||
            joint_view.tokens.features.data[i] != token_view.features.data[i]) {
            fprintf(stderr, "C-RADIO C token features disagree or are non-finite\n");
            goto cleanup;
        }
    }
    for (i = 0; i < joint_view.tokens.token_count; ++i) {
        const trtmc_image_feature_token_v1 a = joint_view.tokens.tokens[i];
        const trtmc_image_feature_token_v1 b = token_view.tokens[i];
        if (a.role != b.role || a.grid_row != b.grid_row || a.grid_column != b.grid_column ||
            a.x_min != b.x_min || a.y_min != b.y_min || a.x_max != b.x_max || a.y_max != b.y_max) {
            fprintf(stderr, "C-RADIO C token metadata disagree\n");
            goto cleanup;
        }
    }
    for (i = 0; i < joint_view.pooled.count; ++i) {
        if (!isfinite(joint_view.pooled.values[i]) ||
            joint_view.pooled.values[i] != pooled_view.values[i]) {
            fprintf(stderr, "C-RADIO C pooled features disagree or are non-finite\n");
            goto cleanup;
        }
    }

    out_tokens = fopen(argv[6], "wb");
    if (!out_tokens || fwrite(joint_view.tokens.features.data, sizeof(float),
                              (size_t)joint_view.tokens.features.count,
                              out_tokens) != (size_t)joint_view.tokens.features.count) {
        fprintf(stderr, "failed to write C-RADIO C token matrix\n");
        goto cleanup;
    }
    if (fclose(out_tokens) != 0) {
        out_tokens = NULL;
        fprintf(stderr, "failed to close C-RADIO C token matrix\n");
        goto cleanup;
    }
    out_tokens = NULL;

    printf("{\"rows\":%" PRIu64 ",\"columns\":%" PRIu64 ",\"grid_rows\":%" PRIu64
           ",\"grid_columns\":%" PRIu64 ",\"pooling\":\"cls\",\"normalization\":\"none\","
           "\"tokens\":[",
           joint_view.tokens.features.rows, joint_view.tokens.features.columns,
           joint_view.tokens.grid_rows, joint_view.tokens.grid_columns);
    for (i = 0; i < joint_view.tokens.token_count; ++i) {
        const trtmc_image_feature_token_v1 t = joint_view.tokens.tokens[i];
        if (i)
            putchar(',');
        printf("{\"role\":%" PRIu32 ",\"grid_row\":%" PRIu64 ",\"grid_column\":%" PRIu64
               ",\"box\":[%.*g,%.*g,%.*g,%.*g]}",
               t.role, t.grid_row, t.grid_column, FLT_DECIMAL_DIG, (double)t.x_min, FLT_DECIMAL_DIG,
               (double)t.y_min, FLT_DECIMAL_DIG, (double)t.x_max, FLT_DECIMAL_DIG, (double)t.y_max);
    }
    printf("],\"pooled\":[");
    for (i = 0; i < joint_view.pooled.count; ++i) {
        if (i)
            putchar(',');
        printf("%.*g", FLT_DECIMAL_DIG, (double)joint_view.pooled.values[i]);
    }
    puts("]}");
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view message = core->error_message(error);
        fprintf(stderr, "C API error %d: ", (int)core->error_code(error));
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(pooled_result);
        core->result_release(token_result);
        core->result_release(joint_result);
        core->model_release(model);
    }
    if (out_tokens)
        fclose(out_tokens);
    if (file)
        fclose(file);
    free(input);
    return status;
}

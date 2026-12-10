/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for NeoMME end-to-end validation. */
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

_Static_assert(sizeof(float) == 4, "input uses float32");

static trtmc_string_view view_of(const char* value) {
    const trtmc_string_view v = {value, (uint64_t)strlen(value)};
    return v;
}

static uint32_t parse_dim(const char* raw) {
    char* end = NULL;
    uintmax_t val;
    errno = 0;
    val = strtoumax(raw, &end, 10);
    if (errno || end == raw || *end || !val || val > INT32_MAX)
        return 0;
    return (uint32_t)val;
}

static int write_stdout_f32(const float* data, size_t count) {
    return fwrite(data, sizeof(float), count, stdout) == count;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_image_to_token_features_api_v1* img_api = NULL;
    const trtmc_text_to_token_features_api_v1* txt_api = NULL;
    const trtmc_masked_text_to_token_scores_api_v1* mlm_api = NULL;
    trtmc_model* model = NULL;
    trtmc_result* img_result = NULL;
    trtmc_result* txt_result = NULL;
    trtmc_result* mlm_result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_image_to_token_features_request_v1 img_req = {0};
    trtmc_text_to_token_features_request_v1 txt_req = {0};
    trtmc_masked_text_to_token_scores_request_v1 mlm_req = {0};
    trtmc_image_token_features_view_v1 img_view = {0};
    trtmc_token_features_view_v1 txt_view = {0};
    trtmc_vocabulary_scores_view_v1 mlm_view = {0};
    float* pixels = NULL;
    FILE* in_file = NULL;
    uint32_t height, width;
    size_t pixel_count, i;
    int status = 1;

    if (argc != 8) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH TEXT MLM_TEXT\n",
                argv[0]);
        return 2;
    }

    height = parse_dim(argv[4]);
    width = parse_dim(argv[5]);
    if (!height || !width || (size_t)height > SIZE_MAX / width / 3 / sizeof(float)) {
        fprintf(stderr, "invalid image dimensions\n");
        return 2;
    }
    pixel_count = (size_t)height * width * 3;
    pixels = (float*)malloc(pixel_count * sizeof(float));
    in_file = fopen(argv[3], "rb");
    if (!pixels || !in_file || fread(pixels, sizeof(float), pixel_count, in_file) != pixel_count ||
        fgetc(in_file) != EOF || ferror(in_file)) {
        fprintf(stderr, "failed to read RGB float32 file\n");
        goto cleanup;
    }
    fclose(in_file);
    in_file = NULL;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        goto cleanup;

    options.struct_size = sizeof(options);
    options.runtime_root = view_of(argv[2]);
    if (core->model_load(view_of(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;

    if (core->model_get_task_api(model, view_of(TRTMC_TASK_IMAGE_TO_TOKEN_FEATURES), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(*img_api)) {
        goto cleanup;
    }
    img_api = (const trtmc_image_to_token_features_api_v1*)header;

    if (core->model_get_task_api(model, view_of(TRTMC_TASK_TEXT_TO_TOKEN_FEATURES), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(*txt_api)) {
        goto cleanup;
    }
    txt_api = (const trtmc_text_to_token_features_api_v1*)header;

    if (core->model_get_task_api(model, view_of(TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES), 1, 0,
                                 &header, &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(*mlm_api)) {
        goto cleanup;
    }
    mlm_api = (const trtmc_masked_text_to_token_scores_api_v1*)header;

    img_req.image = (trtmc_image_input_v1){pixels, pixel_count * sizeof(float), height, width,
                                           3,      TRTMC_IMAGE_FLOAT32};
    txt_req.text.kind = TRTMC_TEXT_UTF8;
    txt_req.text.as.text = view_of(argv[6]);
    mlm_req.text.kind = TRTMC_TEXT_UTF8;
    mlm_req.text.as.text = view_of(argv[7]);

    if (img_api->run(model, &img_req, NULL, &img_result, &error) != TRTMC_OK)
        goto cleanup;
    if (txt_api->run(model, &txt_req, NULL, &txt_result, &error) != TRTMC_OK)
        goto cleanup;
    if (mlm_api->run(model, &mlm_req, NULL, &mlm_result, &error) != TRTMC_OK)
        goto cleanup;

    free(pixels);
    pixels = NULL;
    /* Verify result handles survive model_release per C SDK contract. */
    core->model_release(model);
    model = NULL;

    if (img_api->result_view(img_result, &img_view, &error) != TRTMC_OK ||
        txt_api->result_view(txt_result, &txt_view, &error) != TRTMC_OK ||
        mlm_api->result_view(mlm_result, &mlm_view, &error) != TRTMC_OK) {
        goto cleanup;
    }

    for (i = 0; i < (size_t)img_view.features.count; ++i) {
        if (!isfinite(img_view.features.data[i]))
            goto cleanup;
    }
    for (i = 0; i < (size_t)txt_view.features.count; ++i) {
        if (!isfinite(txt_view.features.data[i]))
            goto cleanup;
    }
    if (mlm_view.logits.rows == 0 || mlm_view.logits.columns == 0)
        goto cleanup;

    uint64_t best_id = 0;
    float best_val = mlm_view.logits.data[0];
    for (i = 0; i < (size_t)mlm_view.logits.count; ++i) {
        const float v = mlm_view.logits.data[i];
        if (!isfinite(v))
            goto cleanup;
        if (i < (size_t)mlm_view.logits.columns && v > best_val) {
            best_val = v;
            best_id = (uint64_t)i;
        }
    }

    if (mlm_view.position_count == 0)
        goto cleanup;

    printf("{\"img_rows\":%" PRIu64 ",\"img_cols\":%" PRIu64 ",\"grid_rows\":%" PRIu64
           ",\"grid_cols\":%" PRIu64 ",\"txt_rows\":%" PRIu64 ",\"txt_cols\":%" PRIu64
           ",\"mlm_rows\":%" PRIu64 ",\"mlm_cols\":%" PRIu64 ",\"mlm_top1\":%" PRIu64
           ",\"mlm_pos0\":%" PRIu64 "}\n",
           img_view.features.rows, img_view.features.columns, img_view.grid_rows,
           img_view.grid_columns, txt_view.features.rows, txt_view.features.columns,
           mlm_view.logits.rows, mlm_view.logits.columns, best_id,
           mlm_view.positions[0].token_index);
    if (!write_stdout_f32(img_view.features.data, (size_t)img_view.features.count) ||
        !write_stdout_f32(txt_view.features.data, (size_t)txt_view.features.count) ||
        !write_stdout_f32(mlm_view.logits.data, (size_t)mlm_view.logits.count)) {
        goto cleanup;
    }
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "C SDK error: ");
        fwrite(msg.data, 1, (size_t)msg.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(mlm_result);
        core->result_release(txt_result);
        core->result_release(img_result);
        core->model_release(model);
    }
    if (in_file)
        fclose(in_file);
    free(pixels);
    return status;
}

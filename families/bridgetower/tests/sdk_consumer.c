/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Direct public C SDK caller for BridgeTower (all four Tasks). No family or application headers.
 * Usage: BUNDLE RUNTIME_ROOT IMAGE_F32_BIN HEIGHT WIDTH TEXT
 * Prints one JSON object containing the relevance score and all three embedding vectors. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view sv(const char* value) {
    const trtmc_string_view out = {value, strlen(value)};
    return out;
}

static int read_float_image(const char* path, uint32_t height, uint32_t width, float** data,
                            uint64_t* byte_size) {
    const uint64_t expected_floats = (uint64_t)height * (uint64_t)width * 3ULL;
    const uint64_t expected_bytes = expected_floats * sizeof(float);
    FILE* file = fopen(path, "rb");
    *data = NULL;
    *byte_size = 0;
    if (!file)
        return 1;
    float* buf = (float*)malloc((size_t)expected_bytes);
    if (!buf) {
        fclose(file);
        return 1;
    }
    const size_t nread = fread(buf, sizeof(float), (size_t)expected_floats, file);
    fclose(file);
    if (nread != (size_t)expected_floats) {
        free(buf);
        return 1;
    }
    *data = buf;
    *byte_size = expected_bytes;
    return 0;
}

static void print_f32_array(const float* values, uint64_t count) {
    putchar('[');
    for (uint64_t i = 0; i < count; ++i) {
        if (i)
            putchar(',');
        printf("%.9g", (double)values[i]);
    }
    putchar(']');
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* h_rel = NULL;
    const trtmc_api_header* h_cross = NULL;
    const trtmc_api_header* h_img = NULL;
    const trtmc_api_header* h_txt = NULL;
    const trtmc_text_image_to_relevance_api_v1* rel_api = NULL;
    const trtmc_image_text_to_embedding_api_v1* cross_api = NULL;
    const trtmc_image_to_embedding_api_v1* img_api = NULL;
    const trtmc_text_to_embedding_api_v1* txt_api = NULL;
    trtmc_model* model = NULL;
    trtmc_result* r_rel = NULL;
    trtmc_result* r_cross = NULL;
    trtmc_result* r_img = NULL;
    trtmc_result* r_txt = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    const trtmc_config_view_v1 empty_cfg = {NULL, 0};
    float* pixels = NULL;
    uint64_t byte_size = 0;
    int status = 1;

    if (argc != 7) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT IMAGE_F32_BIN HEIGHT WIDTH TEXT\n", argv[0]);
        return 2;
    }
    const uint32_t height = (uint32_t)strtoul(argv[4], NULL, 10);
    const uint32_t width = (uint32_t)strtoul(argv[5], NULL, 10);
    if (height == 0 || width == 0 ||
        read_float_image(argv[3], height, width, &pixels, &byte_size) != 0) {
        fprintf(stderr, "failed to read float32 RGB image from %s\n", argv[3]);
        goto cleanup;
    }
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        goto cleanup;
    options.struct_size = sizeof(options);
    options.runtime_root = sv(argv[2]);
    if (core->model_load(sv(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;

    if (core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_IMAGE_TO_RELEVANCE), 1, 0, &h_rel,
                                 &error) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_IMAGE_TEXT_TO_EMBEDDING), 1, 0, &h_cross,
                                 &error) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_IMAGE_TO_EMBEDDING), 1, 0, &h_img, &error) !=
            TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_EMBEDDING), 1, 0, &h_txt, &error) !=
            TRTMC_OK)
        goto cleanup;

    if (!h_rel || h_rel->byte_size < sizeof(*rel_api) || !h_cross ||
        h_cross->byte_size < sizeof(*cross_api) || !h_img || h_img->byte_size < sizeof(*img_api) ||
        !h_txt || h_txt->byte_size < sizeof(*txt_api))
        goto cleanup;
    rel_api = (const trtmc_text_image_to_relevance_api_v1*)h_rel;
    cross_api = (const trtmc_image_text_to_embedding_api_v1*)h_cross;
    img_api = (const trtmc_image_to_embedding_api_v1*)h_img;
    txt_api = (const trtmc_text_to_embedding_api_v1*)h_txt;

    const trtmc_image_input_v1 img_input = {pixels, byte_size, height,
                                            width,  3,         TRTMC_IMAGE_FLOAT32};
    const trtmc_text_image_to_relevance_request_v1 rel_req = {sv(argv[6]), img_input};
    const trtmc_image_text_to_embedding_request_v1 cross_req = {img_input, sv(argv[6])};
    const trtmc_image_to_embedding_request_v1 img_req = {img_input};
    const trtmc_text_to_embedding_request_v1 txt_req = {sv(argv[6]), TRTMC_EMBEDDING_DEFAULT};

    if (rel_api->run(model, &rel_req, &empty_cfg, &r_rel, &error) != TRTMC_OK ||
        cross_api->run(model, &cross_req, &empty_cfg, &r_cross, &error) != TRTMC_OK ||
        img_api->run(model, &img_req, &empty_cfg, &r_img, &error) != TRTMC_OK ||
        txt_api->run(model, &txt_req, &empty_cfg, &r_txt, &error) != TRTMC_OK)
        goto cleanup;

    /* Results must outlive both the input buffer and the loaded model. */
    free(pixels);
    pixels = NULL;
    core->model_release(model);
    model = NULL;

    trtmc_relevance_view_v1 v_rel = {0};
    trtmc_semantic_embedding_view_v1 v_cross = {0};
    trtmc_semantic_embedding_view_v1 v_img = {0};
    trtmc_semantic_embedding_view_v1 v_txt = {0};
    if (rel_api->result_view(r_rel, &v_rel, &error) != TRTMC_OK ||
        cross_api->result_view(r_cross, &v_cross, &error) != TRTMC_OK ||
        img_api->result_view(r_img, &v_img, &error) != TRTMC_OK ||
        txt_api->result_view(r_txt, &v_txt, &error) != TRTMC_OK)
        goto cleanup;

    printf("{\"relevance_score\":%.9g,\"cross_embedding\":", (double)v_rel.score);
    print_f32_array(v_cross.values, v_cross.count);
    printf(",\"image_embedding\":");
    print_f32_array(v_img.values, v_img.count);
    printf(",\"text_embedding\":");
    print_f32_array(v_txt.values, v_txt.count);
    printf("}\n");
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view msg = core->error_message(error);
        fwrite(msg.data, 1, (size_t)msg.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(r_rel);
        core->result_release(r_cross);
        core->result_release(r_img);
        core->result_release(r_txt);
        core->model_release(model);
    }
    free(pixels);
    return status;
}

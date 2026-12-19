/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

enum { SIDE = 700, AREA = SIDE * SIDE, RGB = AREA * 3 };

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

static float* read_rgb(const char* path) {
    FILE* file = fopen(path, "rb");
    if (!file)
        return NULL;
    float* data = malloc(RGB * sizeof(float));
    if (!data || fread(data, sizeof(float), RGB, file) != RGB || fgetc(file) != EOF ||
        ferror(file)) {
        free(data);
        data = NULL;
    }
    fclose(file);
    return data;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* api = NULL;
    if (argc != 6 || trtmc_get_api(1, 0, &api) != TRTMC_OK)
        return 1;
    float* left = read_rgb(argv[3]);
    float* right = read_rgb(argv[4]);
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    const trtmc_api_header* table = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_disparity_view_v1 view = {0};
    uint64_t fields = 0;
    int ok = 0;
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    const trtmc_string_view id = text(TRTMC_TASK_STEREO_IMAGES_TO_DISPARITY);
    if (!left || !right || api->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK ||
        api->config_field_count(model, id, 1, 0, &fields, &error) != TRTMC_OK || fields ||
        api->model_get_task_api(model, id, 1, 0, &table, &error) != TRTMC_OK || !table ||
        table->byte_size < sizeof(trtmc_stereo_images_to_disparity_api_v1))
        goto done;
    const trtmc_stereo_images_to_disparity_api_v1* task =
        (const trtmc_stereo_images_to_disparity_api_v1*)table;
    trtmc_stereo_images_request_v1 request = {
        {left, RGB * sizeof(float), SIDE, SIDE, 3, TRTMC_IMAGE_FLOAT32},
        {right, RGB * sizeof(float), SIDE, SIDE, 3, TRTMC_IMAGE_FLOAT32}};
    --request.right.byte_size;
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    api->error_release(error);
    error = NULL;
    ++request.right.byte_size;
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto done;
    free(left);
    left = NULL;
    free(right);
    right = NULL;
    api->model_release(model);
    model = NULL;
    if (task->result_view(result, &view, &error) != TRTMC_OK || view.disparity.rows != SIDE ||
        view.disparity.columns != SIDE || view.disparity.count != AREA || !view.disparity.data)
        goto done;
    FILE* output = fopen(argv[5], "wb");
    if (output) {
        const size_t written = fwrite(view.disparity.data, sizeof(float), AREA, output);
        ok = fclose(output) == 0 && written == AREA;
    }
done:
    if (error) {
        const trtmc_string_view message = api->error_message(error);
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        api->error_release(error);
    }
    api->result_release(result);
    api->model_release(model);
    free(left);
    free(right);
    return ok ? 0 : 1;
}

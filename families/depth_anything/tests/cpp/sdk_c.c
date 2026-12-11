/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

// The C and C++ clients receive equivalent RGB input. Run the uint8 path here.
int depth_anything_c(const char* bundle, const char* root, const uint8_t* rgb, uint32_t h,
                     uint32_t w, float* output) {
    const trtmc_core_api_v1* api = NULL;
    if (trtmc_get_api(1, 0, &api) != TRTMC_OK || !api || api->header.byte_size < sizeof(*api))
        return 1;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(root);
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    const trtmc_api_header* table = NULL;
    const trtmc_string_view id = text(TRTMC_TASK_IMAGE_TO_RELATIVE_DEPTH);
    const trtmc_image_to_relative_depth_api_v1* task = NULL;
    trtmc_perception_image_request_v1 request = {
        {rgb, (uint64_t)h * w * 3, h, w, 3, TRTMC_IMAGE_UINT8}};
    trtmc_relative_depth_view_v1 view = {0};
    uint64_t tasks = 0, fields = 0;
    int success = 0;
    if (api->model_load(text(bundle), &options, &model, &error) != TRTMC_OK ||
        api->model_task_count(model, &tasks, &error) != TRTMC_OK || tasks != 1 ||
        api->config_field_count(model, id, 1, 0, &fields, &error) != TRTMC_OK || fields != 0 ||
        api->model_get_task_api(model, id, 1, 0, &table, &error) != TRTMC_OK || !table ||
        table->major != 1 || table->minor != 0 || table->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_image_to_relative_depth_api_v1*)table;
    --request.image.byte_size;
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    api->error_release(error);
    error = NULL;
    ++request.image.byte_size;
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto done;
    api->model_release(model);
    model = NULL;
    if (task->result_view(result, &view, &error) != TRTMC_OK || !view.depth.data ||
        view.depth.rows != h || view.depth.columns != w || view.depth.count != (uint64_t)h * w)
        goto done;
    memcpy(output, view.depth.data, (size_t)h * w * sizeof(float));
    success = 1;
done:
    api->model_release(model);
    api->result_release(result);
    api->error_release(error);
    return !success;
}

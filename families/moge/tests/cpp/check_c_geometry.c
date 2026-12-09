/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int moge_check_c(const char* bundle, const char* root, trtmc_image_input_v1 image,
                 const trtmc_metric_geometry_view_v1* expected) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    int ok = 0;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK)
        return 0;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(root);
    if (core->model_load(text(bundle), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, text(TRTMC_TASK_IMAGE_TO_METRIC_GEOMETRY), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(trtmc_image_to_metric_geometry_api_v1))
        goto done;
    const trtmc_image_to_metric_geometry_api_v1* task =
        (const trtmc_image_to_metric_geometry_api_v1*)header;
    trtmc_perception_image_request_v1 input = {image};
    --input.image.byte_size;
    if (task->run(model, &input, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || !error ||
        result)
        goto done;
    core->error_release(error);
    error = NULL;
    input.image = image;
    const trtmc_config_entry_v1 bad = {text("unknown"), {.kind = TRTMC_CONFIG_I64, .as.i64 = 1}};
    const trtmc_config_view_v1 overrides = {&bad, 1};
    if (task->run(model, &input, &overrides, &result, &error) != TRTMC_INVALID_CONFIG || !error ||
        result)
        goto done;
    core->error_release(error);
    error = NULL;
    if (task->run(model, &input, NULL, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_metric_geometry_view_v1 view = {0};
    const uint64_t area = (uint64_t)image.height * image.width;
    if (task->result_view(result, &view, &error) != TRTMC_OK || view.height != image.height ||
        view.width != image.width || view.pixel_count != area || expected->pixel_count != area ||
        view.point_value_count != 3 * area || expected->point_value_count != 3 * area)
        goto done;
    ok = !memcmp(expected->points, view.points, 3 * area * sizeof(float)) &&
         !memcmp(expected->depth, view.depth, area * sizeof(float)) &&
         !memcmp(expected->valid, view.valid, area) &&
         !memcmp(expected->normalized_intrinsics, view.normalized_intrinsics,
                 sizeof(view.normalized_intrinsics));
done:
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return ok;
}

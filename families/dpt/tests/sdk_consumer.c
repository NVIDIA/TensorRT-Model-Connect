/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_image.h"

#include <string.h>
#include <trtmc/perception.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* string) {
    return (trtmc_string_view){string, strlen(string)};
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* api = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 load = {0};
    trtmc_perception_image_request_v1 request = {0};
    trtmc_relative_depth_view_v1 view = {0};
    int height, width, channels;
    int success = 0;
    if (argc != 5 || trtmc_get_api(1, 0, &api) != TRTMC_OK)
        return 1;
    unsigned char* pixels = stbi_load(argv[3], &width, &height, &channels, 3);
    if (!pixels)
        return 1;
    load.struct_size = sizeof(load);
    load.runtime_root = text(argv[2]);
    if (api->model_load(text(argv[1]), &load, &model, &error) != TRTMC_OK ||
        api->model_get_task_api(model, text(TRTMC_TASK_IMAGE_TO_RELATIVE_DEPTH), 1, 0, &header,
                                &error) != TRTMC_OK ||
        header->byte_size < sizeof(trtmc_image_to_relative_depth_api_v1))
        goto done;
    const trtmc_image_to_relative_depth_api_v1* task =
        (const trtmc_image_to_relative_depth_api_v1*)header;
    request.image = (trtmc_image_input_v1){
        pixels,           (uint64_t)height * width * 3, (uint32_t)height, (uint32_t)width, 3,
        TRTMC_IMAGE_UINT8};
    trtmc_perception_image_request_v1 truncated = request;
    --truncated.image.byte_size;
    if (task->run(model, &truncated, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    api->error_release(error);
    error = NULL;
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto done;
    stbi_image_free(pixels);
    pixels = NULL;
    api->model_release(model);
    model = NULL;
    if (task->result_view(result, &view, &error) == TRTMC_OK)
        success = write_depth(argv[4], view.depth, height, width);
done:
    if (error) {
        const trtmc_string_view message = api->error_message(error);
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        api->error_release(error);
    }
    api->result_release(result);
    api->model_release(model);
    stbi_image_free(pixels);
    return success ? 0 : 1;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_fixture.h"

#include <string.h>

static trtmc_string_view sv(const char* text) {
    return (trtmc_string_view){text, strlen(text)};
}
int main(int argc, char** argv) {
    if (argc != 8)
        return 2;
    const uint32_t h = clipseg_dimension(argv[4]), w = clipseg_dimension(argv[5]);
    size_t bytes = 0;
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 1;
    unsigned char* rgb = clipseg_read_rgb(argv[3], h, w, &bytes);
    if (!rgb)
        return 2;
    int status = 1;
    trtmc_error* error = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = sv(argv[2]);
    if (core->model_load(sv(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto done;
    const trtmc_api_header* header = NULL;
    const trtmc_image_text_to_foreground_probability_map_api_v1* task = NULL;
    if (core->model_get_task_api(model, sv(TRTMC_TASK_IMAGE_TEXT_TO_FOREGROUND_PROBABILITY_MAP), 1,
                                 0, &header, &error) != TRTMC_OK ||
        !header || header->major != 1 || header->minor != 0 || header->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_image_text_to_foreground_probability_map_api_v1*)header;
    trtmc_image_query_request_v1 request = {{rgb, bytes, h, w, 3, TRTMC_IMAGE_UINT8}, {NULL, 0}};
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    request.text = sv(argv[6]);
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto done;
    free(rgb);
    rgb = NULL;
    core->model_release(model);
    model = NULL;
    trtmc_foreground_probability_map_view_v1 view = {0};
    if (task->result_view(result, &view, &error) == TRTMC_OK &&
        clipseg_write_map(argv[7], view.probabilities))
        status = 0;
done:
    if (error) {
        trtmc_string_view message = core->error_message(error);
        if (message.size)
            fwrite(message.data, 1, (size_t)message.size, stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    free(rgb);
    return status;
}

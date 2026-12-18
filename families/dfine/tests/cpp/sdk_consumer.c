/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <float.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

static uint32_t dimension(const char* value) {
    char* end = NULL;
    unsigned long n = strtoul(value, &end, 10);
    return end != value && !*end && n > 0 && n <= 8192 ? (uint32_t)n : 0;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: dfine_sdk_c BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH\n");
        return 2;
    }
    uint32_t h = dimension(argv[4]), w = dimension(argv[5]);
    if (!h || !w || (uint64_t)h * w > 16777216)
        return 2;
    const size_t bytes = (size_t)h * w * 3 * sizeof(float);
    float* pixels = malloc(bytes);
    FILE* input = fopen(argv[3], "rb");
    int success = 0;
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_image_to_boxes_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    if (!input || !pixels || fread(pixels, 1, bytes, input) != bytes || fgetc(input) != EOF)
        goto done;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.minor != 0 || core->header.byte_size < sizeof(*core))
        goto done;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto done;
    const trtmc_string_view id = text(TRTMC_TASK_IMAGE_TO_BOXES);
    if (core->model_get_task_api(model, id, 1, 0, &header, &error) != TRTMC_OK || !header ||
        header->major != 1 || header->minor != 0 || header->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_image_to_boxes_api_v1*)header;
    trtmc_perception_image_request_v1 request = {{pixels, bytes, h, w, 3, TRTMC_IMAGE_FLOAT32}};
    trtmc_config_entry_v1 entry = {0};
    entry.name = text("score_threshold");
    entry.value.kind = TRTMC_CONFIG_F64;
    entry.value.as.f64 = 0.1;
    const trtmc_config_view_v1 config = {&entry, 1};
    if (task->run(model, &request, &config, &result, &error) != TRTMC_INVALID_CONFIG || result)
        goto done;
    core->error_release(error);
    error = NULL;
    request.image.byte_size -= sizeof(float);
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    request.image.byte_size = bytes;
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto done;

    // The view must still read all detections after model and input release.
    core->model_release(model);
    model = NULL;
    free(pixels);
    pixels = NULL;
    trtmc_detected_boxes_view_v1 view = {0};
    if (task->result_view(result, &view, &error) != TRTMC_OK || view.image_height != h ||
        view.image_width != w || (view.count && !view.boxes))
        goto done;
    printf("{\"height\":%" PRIu32 ",\"width\":%" PRIu32 ",\"boxes\":[", h, w);
    for (uint64_t i = 0; i < view.count; ++i) {
        const trtmc_detected_box_v1* box = &view.boxes[i];
        printf("%s{\"class_id\":%" PRId32 ",\"score\":%.*g,\"box\":[%.*g,%.*g,%.*g,%.*g]}",
               i ? "," : "", box->class_id, FLT_DECIMAL_DIG, box->score, FLT_DECIMAL_DIG,
               box->box.x_min, FLT_DECIMAL_DIG, box->box.y_min, FLT_DECIMAL_DIG, box->box.x_max,
               FLT_DECIMAL_DIG, box->box.y_max);
    }
    puts("]}");
    success = !ferror(stdout);
done:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (result)
        core->result_release(result);
    if (model)
        core->model_release(model);
    if (input)
        fclose(input);
    free(pixels);
    return success ? 0 : 1;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Standalone C11 consumer. The E2E checks the retained detections against the FP32 oracle. */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

static int rejected(const trtmc_core_api_v1* core, const trtmc_image_to_boxes_api_v1* task,
                    trtmc_model* model, trtmc_perception_image_request_v1 request,
                    const trtmc_config_view_v1* config, trtmc_status expected) {
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_status status = task->run(model, &request, config, &result, &error);
    const int ok = status == expected && !result && error && core->error_code(error) == expected;
    core->error_release(error);
    core->result_release(result);
    return ok;
}

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            fprintf(stderr, "YOLOS C check failed: %s\n", #condition);                             \
            goto cleanup;                                                                          \
        }                                                                                          \
    } while (0)

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH\n", argv[0]);
        return 2;
    }
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 1;

    int status = 1;
    FILE* file = NULL;
    float* pixels = NULL;
    trtmc_model* model = NULL;
    trtmc_result *first = NULL, *empty = NULL;
    trtmc_error* error = NULL;
    char* end;
    const long height = strtol(argv[4], &end, 10);
    CHECK(!*end && height > 0 && height <= INT32_MAX);
    const long width = strtol(argv[5], &end, 10);
    CHECK(!*end && width > 0 && width <= INT32_MAX);
    CHECK((size_t)height <= SIZE_MAX / width / 3 / sizeof(float));
    const size_t count = (size_t)height * width * 3;
    pixels = malloc(count * sizeof(float));
    file = fopen(argv[3], "rb");
    CHECK(pixels && file && fread(pixels, sizeof(float), count, file) == count);
    CHECK(fgetc(file) == EOF && !ferror(file));
    fclose(file);
    file = NULL;

    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    CHECK(core->model_load(text(argv[1]), &options, &model, &error) == TRTMC_OK);
    const trtmc_string_view id = text(TRTMC_TASK_IMAGE_TO_BOXES);
    const trtmc_api_header* header = NULL;
    CHECK(core->model_get_task_api(model, id, 1, 0, &header, &error) == TRTMC_OK);
    CHECK(header && header->major == 1 && header->byte_size >= sizeof(trtmc_image_to_boxes_api_v1));
    const trtmc_image_to_boxes_api_v1* task = (const trtmc_image_to_boxes_api_v1*)header;
    uint64_t fields = UINT64_MAX;
    CHECK(core->config_field_count(model, id, 1, 0, &fields, &error) == TRTMC_OK && fields == 0);

    const trtmc_perception_image_request_v1 request = {
        {pixels, count * sizeof(float), (uint32_t)height, (uint32_t)width, 3, TRTMC_IMAGE_FLOAT32}};
    CHECK(task->run(model, &request, NULL, &first, &error) == TRTMC_OK && first);
    trtmc_detected_boxes_view_v1 view = {0};
    CHECK(task->result_view(first, &view, &error) == TRTMC_OK && view.count && view.boxes);
    CHECK(view.image_height == height && view.image_width == width);

    trtmc_perception_image_request_v1 bad = request;
    bad.image.data = NULL;
    CHECK(rejected(core, task, model, bad, NULL, TRTMC_INVALID_ARGUMENT));
    bad = request;
    --bad.image.byte_size;
    CHECK(rejected(core, task, model, bad, NULL, TRTMC_INVALID_ARGUMENT));
    bad = request;
    bad.image.channels = 1;
    bad.image.byte_size /= 3;
    CHECK(rejected(core, task, model, bad, NULL, TRTMC_INVALID_ARGUMENT));
    const float saved = pixels[0];
    pixels[0] = NAN;
    CHECK(rejected(core, task, model, request, NULL, TRTMC_INVALID_ARGUMENT));
    pixels[0] = -0.1F;
    CHECK(rejected(core, task, model, request, NULL, TRTMC_INVALID_ARGUMENT));
    pixels[0] = saved;
    const trtmc_config_entry_v1 field = {text("threshold"),
                                         {.kind = TRTMC_CONFIG_F64, .as.f64 = 0.1}};
    const trtmc_config_view_v1 unknown = {&field, 1};
    CHECK(rejected(core, task, model, request, &unknown, TRTMC_INVALID_CONFIG));

    /* A black image has no foreground detections for the pinned YOLOS-Small checkpoint. */
    memset(pixels, 0, count * sizeof(float));
    const trtmc_config_view_v1 defaults = {0};
    CHECK(task->run(model, &request, &defaults, &empty, &error) == TRTMC_OK && empty);
    free(pixels);
    pixels = NULL;
    core->model_release(model);
    model = NULL;

    trtmc_detected_boxes_view_v1 blank = {0};
    CHECK(task->result_view(empty, &blank, &error) == TRTMC_OK && blank.count == 0);
    CHECK(blank.image_height == height && blank.image_width == width);
    core->result_release(empty);
    empty = NULL;

    /* The original view borrows first, not the model, input or next result. */
    for (uint64_t i = 0; i < view.count; ++i) {
        const trtmc_detected_box_v1* item = &view.boxes[i];
        printf("%" PRId32 " %.9g %.9g %.9g %.9g %.9g\n", item->class_id, item->score,
               item->box.x_min, item->box.y_min, item->box.x_max, item->box.y_max);
    }
    CHECK(fflush(stdout) == 0 && !ferror(stdout));
    status = 0;
cleanup:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        fwrite(message.data, 1, message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(empty);
    core->result_release(first);
    core->model_release(model);
    if (file)
        fclose(file);
    free(pixels);
    return status;
}

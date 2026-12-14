/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for EdgeTAM: exercises image_points_to_masks (point mode) or
 * image_box_to_masks (box mode) on one float32 RGB image, writes [3, H, W] mask logits to
 * OUT_MASKS and prints one JSON summary line to stdout. */
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/perception.h>
#include <trtmc/trtmc.h>

_Static_assert(sizeof(float) == 4, "input uses float32");

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static uint32_t parse_dim(const char* value) {
    char* end = NULL;
    uintmax_t parsed;
    errno = 0;
    parsed = strtoumax(value, &end, 10);
    if (errno || end == value || *end || !parsed || parsed > INT32_MAX)
        return 0;
    return (uint32_t)parsed;
}

static int parse_f32(const char* value, float* out) {
    char* end = NULL;
    float parsed;
    errno = 0;
    parsed = strtof(value, &end);
    if (errno || end == value || *end || !isfinite(parsed))
        return 0;
    *out = parsed;
    return 1;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_masks_view_v1 view = {0};
    float* input = NULL;
    FILE* file = NULL;
    uint32_t height, width;
    size_t count;
    uint64_t i, field_count = 0;
    int is_box = 0;
    int status = 1;

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <point|box> BUNDLE RUNTIME_ROOT RGB_F32 H W ... OUT_MASKS\n",
                argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "point") == 0) {
        if (argc != 11) {
            fprintf(stderr, "Usage: %s point BUNDLE RUNTIME_ROOT RGB_F32 H W X Y FG OUT_MASKS\n",
                    argv[0]);
            return 2;
        }
        is_box = 0;
    } else if (strcmp(argv[1], "box") == 0) {
        if (argc != 12) {
            fprintf(stderr, "Usage: %s box BUNDLE RUNTIME_ROOT RGB_F32 H W X1 Y1 X2 Y2 OUT_MASKS\n",
                    argv[0]);
            return 2;
        }
        is_box = 1;
    } else {
        fprintf(stderr, "unknown mode: %s\n", argv[1]);
        return 2;
    }

    height = parse_dim(argv[5]);
    width = parse_dim(argv[6]);
    if (!height || !width || (size_t)height > SIZE_MAX / width / 3 / sizeof(float)) {
        fprintf(stderr, "invalid image dimensions\n");
        return 2;
    }
    count = (size_t)height * width * 3;
    input = (float*)malloc(count * sizeof(float));
    file = fopen(argv[4], "rb");
    if (!input || !file || fread(input, sizeof(float), count, file) != count ||
        fgetc(file) != EOF || ferror(file)) {
        fprintf(stderr, "input must contain exactly H x W x 3 float32 RGB values\n");
        goto cleanup;
    }
    fclose(file);
    file = NULL;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[3]);
    if (core->model_load(text(argv[2]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;

    if (!is_box) {
        const trtmc_image_points_to_masks_api_v1* task = NULL;
        trtmc_point_prompt_v1 prompt = {0};
        trtmc_image_points_request_v1 req = {0};
        float px = 0.0F, py = 0.0F;
        if (!parse_f32(argv[7], &px) || !parse_f32(argv[8], &py)) {
            fprintf(stderr, "invalid point coordinates\n");
            goto cleanup;
        }
        prompt.point.x = px;
        prompt.point.y = py;
        prompt.foreground = strcmp(argv[9], "0") != 0 ? 1U : 0U;
        if (core->model_get_task_api(model, text(TRTMC_TASK_IMAGE_POINTS_TO_MASKS), 1, 0, &header,
                                     &error) != TRTMC_OK)
            goto cleanup;
        if (!header || header->byte_size < sizeof(*task)) {
            fprintf(stderr, "incomplete image_points_to_masks C table\n");
            goto cleanup;
        }
        task = (const trtmc_image_points_to_masks_api_v1*)header;
        if (core->config_field_count(model, text(TRTMC_TASK_IMAGE_POINTS_TO_MASKS), 1, 0,
                                     &field_count, &error) != TRTMC_OK ||
            field_count != 0) {
            fprintf(stderr, "EdgeTAM must expose zero runtime Config fields\n");
            goto cleanup;
        }
        req.image = (trtmc_image_input_v1){input, count * sizeof(float), height, width,
                                           3,     TRTMC_IMAGE_FLOAT32};
        req.points = &prompt;
        req.point_count = 1;
        if (task->run(model, &req, NULL, &result, &error) != TRTMC_OK)
            goto cleanup;
        if (task->result_view(result, &view, &error) != TRTMC_OK)
            goto cleanup;
    } else {
        const trtmc_image_box_to_masks_api_v1* task = NULL;
        trtmc_image_box_request_v1 req = {0};
        if (!parse_f32(argv[7], &req.box.x_min) || !parse_f32(argv[8], &req.box.y_min) ||
            !parse_f32(argv[9], &req.box.x_max) || !parse_f32(argv[10], &req.box.y_max)) {
            fprintf(stderr, "invalid box coordinates\n");
            goto cleanup;
        }
        if (core->model_get_task_api(model, text(TRTMC_TASK_IMAGE_BOX_TO_MASKS), 1, 0, &header,
                                     &error) != TRTMC_OK)
            goto cleanup;
        if (!header || header->byte_size < sizeof(*task)) {
            fprintf(stderr, "incomplete image_box_to_masks C table\n");
            goto cleanup;
        }
        task = (const trtmc_image_box_to_masks_api_v1*)header;
        req.image = (trtmc_image_input_v1){input, count * sizeof(float), height, width,
                                           3,     TRTMC_IMAGE_FLOAT32};
        if (task->run(model, &req, NULL, &result, &error) != TRTMC_OK)
            goto cleanup;
        if (task->result_view(result, &view, &error) != TRTMC_OK)
            goto cleanup;
    }

    free(input);
    input = NULL;
    core->model_release(model);
    model = NULL;

    if (view.mask_count != 3 || view.height != height || view.width != width ||
        view.value_count != (uint64_t)3 * height * width || view.iou_count != 3 ||
        view.kind != TRTMC_MASK_LOGITS) {
        fprintf(stderr, "unexpected EdgeTAM mask result geometry\n");
        goto cleanup;
    }

    file = fopen(argv[is_box ? 11 : 10], "wb");
    if (!file ||
        fwrite(view.masks, sizeof(float), (size_t)view.value_count, file) !=
            (size_t)view.value_count ||
        fclose(file) != 0) {
        file = NULL;
        fprintf(stderr, "unable to write masks output\n");
        goto cleanup;
    }
    file = NULL;

    printf("{\"task\":\"%s\",\"num_masks\":%" PRIu64 ",\"height\":%" PRIu32 ",\"width\":%" PRIu32
           ",\"low_res_height\":%" PRIu32 ",\"low_res_width\":%" PRIu32 ",\"iou_scores\":[",
           is_box ? TRTMC_TASK_IMAGE_BOX_TO_MASKS : TRTMC_TASK_IMAGE_POINTS_TO_MASKS,
           view.mask_count, view.height, view.width, view.low_res_height, view.low_res_width);
    for (i = 0; i < view.iou_count; ++i) {
        if (i)
            putchar(',');
        printf("%.9g", (double)view.predicted_iou[i]);
    }
    printf("]}\n");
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
        core->result_release(result);
        core->model_release(model);
    }
    if (file)
        fclose(file);
    free(input);
    return status;
}

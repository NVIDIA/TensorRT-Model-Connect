/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for OmDet-Turbo (trtmc_image_text_to_boxes_api_v1). */
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/perception.h>
#include <trtmc/trtmc.h>

_Static_assert(sizeof(float) == 4, "input uses float32");

static trtmc_string_view sv(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static uint32_t parse_dim(const char* text) {
    char* end = NULL;
    uintmax_t val;
    errno = 0;
    val = strtoumax(text, &end, 10);
    if (errno || end == text || *end || !val || val > INT32_MAX)
        return 0;
    return (uint32_t)val;
}

static int parse_double(const char* text, double* out) {
    char* end = NULL;
    double val;
    errno = 0;
    val = strtod(text, &end);
    if (errno || end == text || *end || !isfinite(val))
        return 0;
    *out = val;
    return 1;
}

static void print_json_string(trtmc_string_view value) {
    uint64_t i;
    putchar('"');
    for (i = 0; i < value.size; ++i) {
        const unsigned char b = (unsigned char)value.data[i];
        if (b == '"' || b == '\\') {
            putchar('\\');
            putchar(b);
        } else if (b < 32) {
            printf("\\u%04x", (unsigned)b);
        } else {
            putchar(b);
        }
    }
    putchar('"');
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_image_text_to_boxes_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_image_query_request_v1 request = {0};
    trtmc_grounded_boxes_view_v1 view = {0};
    trtmc_config_entry_v1 cfg_entries[2] = {0};
    trtmc_config_view_v1 cfg_view = {0};
    float* pixels = NULL;
    FILE* file = NULL;
    uint32_t height, width;
    double score_thr = 0.3, nms_thr = 0.5;
    size_t count;
    uint64_t i;
    int status = 1;

    if (argc != 9) {
        fprintf(stderr,
                "Usage: %s BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH PROMPT SCORE_THR NMS_THR\n",
                argv[0]);
        return 2;
    }
    height = parse_dim(argv[4]);
    width = parse_dim(argv[5]);
    if (!height || !width || (size_t)height > SIZE_MAX / width / 3 / sizeof(float) ||
        !parse_double(argv[7], &score_thr) || !parse_double(argv[8], &nms_thr)) {
        fprintf(stderr, "invalid arguments\n");
        return 2;
    }

    count = (size_t)height * width * 3;
    pixels = (float*)malloc(count * sizeof(float));
    file = fopen(argv[3], "rb");
    if (!pixels || !file || fread(pixels, sizeof(float), count, file) != count ||
        fgetc(file) != EOF || ferror(file)) {
        fprintf(stderr, "input must contain exactly HEIGHT x WIDTH x 3 float32 values\n");
        goto cleanup;
    }
    fclose(file);
    file = NULL;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        goto cleanup;
    options.struct_size = sizeof(options);
    options.runtime_root = sv(argv[2]);
    if (core->model_load(sv(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, sv(TRTMC_TASK_IMAGE_TEXT_TO_BOXES), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    if (!header || header->byte_size < sizeof(*task))
        goto cleanup;
    task = (const trtmc_image_text_to_boxes_api_v1*)header;

    cfg_entries[0].name = sv("score_threshold");
    cfg_entries[0].value.kind = TRTMC_CONFIG_F64;
    cfg_entries[0].value.as.f64 = score_thr;
    cfg_entries[1].name = sv("nms_threshold");
    cfg_entries[1].value.kind = TRTMC_CONFIG_F64;
    cfg_entries[1].value.as.f64 = nms_thr;
    cfg_view.entries = cfg_entries;
    cfg_view.count = 2;

    request.image = (trtmc_image_input_v1){pixels, count * sizeof(float), height, width,
                                           3,      TRTMC_IMAGE_FLOAT32};
    request.text = sv(argv[6]);
    if (task->run(model, &request, &cfg_view, &result, &error) != TRTMC_OK)
        goto cleanup;
    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;

    printf("{\"image_height\":%" PRIu32 ",\"image_width\":%" PRIu32
           ",\"parse_complete\":%s,\"labels\":[",
           height, width, view.parse_complete ? "true" : "false");
    for (i = 0; i < view.count; ++i) {
        if (i)
            putchar(',');
        print_json_string(view.boxes[i].label);
    }
    printf("],\"scores\":[");
    for (i = 0; i < view.count; ++i) {
        if (i)
            putchar(',');
        printf("%.*g", FLT_DECIMAL_DIG, (double)view.boxes[i].confidence);
    }
    printf("],\"boxes\":[");
    for (i = 0; i < view.count; ++i) {
        const trtmc_pixel_box_v1 b = view.boxes[i].box;
        if (i)
            putchar(',');
        printf("%.*g,%.*g,%.*g,%.*g", FLT_DECIMAL_DIG, (double)b.x_min, FLT_DECIMAL_DIG,
               (double)b.y_min, FLT_DECIMAL_DIG, (double)b.x_max, FLT_DECIMAL_DIG, (double)b.y_max);
    }
    puts("]}");
    status = (fflush(stdout) == 0 && !ferror(stdout)) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "C API error %d: ", (int)core->error_code(error));
        fwrite(msg.data, 1, (size_t)msg.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(result);
        core->model_release(model);
    }
    if (file)
        fclose(file);
    free(pixels);
    return status;
}

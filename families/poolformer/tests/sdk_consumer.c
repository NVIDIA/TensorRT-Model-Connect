/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Direct public C11 SDK caller for image_to_class_scores. No family headers.
 * Usage: BUNDLE RUNTIME_ROOT WIDTH HEIGHT RGB_U8_FILE */
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view cstr_view(const char* value) {
    const trtmc_string_view view = {value, strlen(value)};
    return view;
}

static void json_string(trtmc_string_view value) {
    putchar('"');
    for (uint64_t i = 0; i < value.size; ++i) {
        const unsigned char byte = (unsigned char)value.data[i];
        if (byte == '"' || byte == '\\') {
            putchar('\\');
            putchar(byte);
        } else if (byte < 32) {
            printf("\\u%04x", (unsigned)byte);
        } else {
            putchar(byte);
        }
    }
    putchar('"');
}

static int fail(const trtmc_core_api_v1* core, trtmc_status status, trtmc_error* error,
                const char* step) {
    const trtmc_string_view msg = core && error ? core->error_message(error) : cstr_view("");
    fprintf(stderr, "%s failed (status=%u): %.*s\n", step, (unsigned)status, (int)msg.size,
            msg.data ? msg.data : "");
    if (core && error)
        core->error_release(error);
    return 1;
}

static int parse_u32(const char* text, uint32_t* out) {
    char* end = NULL;
    errno = 0;
    const unsigned long val = strtoul(text, &end, 10);
    if (errno || end == text || *end != '\0' || val == 0 || val > UINT32_MAX)
        return 1;
    *out = (uint32_t)val;
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT WIDTH HEIGHT RGB_U8_FILE\n", argv[0]);
        return 2;
    }
    uint32_t width = 0;
    uint32_t height = 0;
    if (parse_u32(argv[3], &width) || parse_u32(argv[4], &height)) {
        fprintf(stderr, "Invalid width or height\n");
        return 2;
    }
    const size_t expected_bytes = (size_t)width * (size_t)height * 3U;
    uint8_t* pixels = (uint8_t*)malloc(expected_bytes);
    if (!pixels) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }
    FILE* file = fopen(argv[5], "rb");
    if (!file || fread(pixels, 1, expected_bytes, file) != expected_bytes) {
        fprintf(stderr, "Failed to read %zu RGB bytes from %s\n", expected_bytes, argv[5]);
        if (file)
            fclose(file);
        free(pixels);
        return 1;
    }
    fclose(file);

    const trtmc_core_api_v1* core = NULL;
    trtmc_status status = trtmc_get_api(1, 0, &core);
    if (status != TRTMC_OK || !core) {
        fprintf(stderr, "trtmc_get_api failed: %u\n", (unsigned)status);
        free(pixels);
        return 1;
    }

    trtmc_load_options_v1 load_options = {0};
    load_options.struct_size = sizeof(load_options);
    load_options.runtime_root = cstr_view(argv[2]);
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    status = core->model_load(cstr_view(argv[1]), &load_options, &model, &error);
    if (status != TRTMC_OK) {
        free(pixels);
        return fail(core, status, error, "model_load");
    }

    const trtmc_api_header* raw_table = NULL;
    status = core->model_get_task_api(model, cstr_view(TRTMC_TASK_IMAGE_TO_CLASS_SCORES), 1, 0,
                                      &raw_table, &error);
    if (status != TRTMC_OK || !raw_table ||
        raw_table->byte_size < sizeof(trtmc_image_to_class_scores_api_v1)) {
        core->model_release(model);
        free(pixels);
        return fail(core, status, error, "model_get_task_api");
    }
    const trtmc_image_to_class_scores_api_v1* task =
        (const trtmc_image_to_class_scores_api_v1*)raw_table;

    trtmc_image_to_class_scores_request_v1 request = {0};
    request.image.data = pixels;
    request.image.byte_size = (uint64_t)expected_bytes;
    request.image.height = height;
    request.image.width = width;
    request.image.channels = 3;
    request.image.format = TRTMC_IMAGE_UINT8;

    const trtmc_config_view_v1 empty_config = {NULL, 0};
    trtmc_result* result = NULL;
    status = task->run(model, &request, &empty_config, &result, &error);
    free(pixels);
    if (status != TRTMC_OK) {
        core->model_release(model);
        return fail(core, status, error, "run");
    }

    trtmc_label_scores_view_v1 view = {0};
    status = task->result_view(result, &view, &error);
    if (status != TRTMC_OK || view.count == 0 || view.kind != TRTMC_SCORE_LOGIT) {
        core->result_release(result);
        core->model_release(model);
        return fail(core, status, error, "result_view");
    }

    uint64_t best = 0;
    for (uint64_t i = 1; i < view.count; ++i) {
        if (view.scores[i] > view.scores[best])
            best = i;
    }
    printf("{\"score_kind\":\"logit\",\"count\":%" PRIu64 ",\"top_class\":%" PRIu64
           ",\"top_label\":",
           view.count, best);
    if (best < view.labels.size)
        json_string(view.labels.data[best]);
    else
        printf("\"\"");
    printf(",\"scores\":[");
    for (uint64_t i = 0; i < view.count; ++i) {
        if (i > 0)
            putchar(',');
        printf("%.9g", (double)view.scores[i]);
    }
    printf("]}\n");

    core->result_release(result);
    core->model_release(model);
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/image.h>
#include <trtmc/trtmc.h>

static trtmc_string_view view(const char* text) {
    return (trtmc_string_view){text, strlen(text)};
}

int main(int argc, char** argv) {
    if (argc != 6)
        return 2;

    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK)
        return 1;

    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = view(argv[2]);
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_result* result = NULL;
    int rc = 1;
    if (core->model_load(view(argv[1]), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, view(TRTMC_TASK_TEXT_TO_IMAGE), 1, 0, &header, &error) !=
            TRTMC_OK)
        goto done;

    const trtmc_text_to_image_api_v1* task = (const trtmc_text_to_image_api_v1*)header;
    const trtmc_text_to_image_request_v1 request = {view(argv[3]), {NULL, 0}};
    const uint32_t height = (uint32_t)strtoul(argv[4], NULL, 10);
    const uint32_t width = (uint32_t)strtoul(argv[5], NULL, 10);
    const trtmc_config_entry_v1 wrong = {
        view("height"), {.kind = TRTMC_CONFIG_I64, .as = {.i64 = (int64_t)height + 16}}};
    const trtmc_config_view_v1 rejected = {&wrong, 1};
    if (task->run(model, &request, &rejected, &result, &error) == TRTMC_OK || result != NULL ||
        error == NULL)
        goto done;
    const trtmc_string_view message = core->error_message(error);
    const char expected[] = "fixed by the bundle";
    int matched = 0;
    for (size_t i = 0;
         message.size >= sizeof(expected) - 1 && i <= message.size - (sizeof(expected) - 1); ++i) {
        if (memcmp(message.data + i, expected, sizeof(expected) - 1) == 0) {
            matched = 1;
            break;
        }
    }
    if (!matched)
        goto done;
    core->error_release(error);
    error = NULL;

    const trtmc_config_entry_v1 entries[] = {
        {view("num_steps"), {.kind = TRTMC_CONFIG_I64, .as = {.i64 = 2}}},
        {view("guidance_scale"), {.kind = TRTMC_CONFIG_F64, .as = {.f64 = 1.0}}},
        {view("seed"), {.kind = TRTMC_CONFIG_I64, .as = {.i64 = 410}}},
    };
    const trtmc_config_view_v1 config = {entries, sizeof(entries) / sizeof(entries[0])};
    trtmc_image_result_view_v1 image = {0};
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK ||
        task->result_view(result, &image, &error) != TRTMC_OK || image.height != height ||
        image.width != width || image.channels != 3 ||
        image.pixel_count != (uint64_t)height * width * 3 || !image.pixels)
        goto done;

    float lo = 1.0f, hi = 0.0f;
    for (uint64_t i = 0; i < image.pixel_count; ++i) {
        const float pixel = image.pixels[i];
        if (!isfinite(pixel) || pixel < 0.0f || pixel > 1.0f)
            goto done;
        lo = pixel < lo ? pixel : lo;
        hi = pixel > hi ? pixel : hi;
    }
    if (hi > lo)
        rc = 0;

done:
    if (error) {
        const trtmc_string_view detail = core->error_message(error);
        fprintf(stderr, "%.*s\n", (int)detail.size, detail.data);
        core->error_release(error);
    }
    if (result)
        core->result_release(result);
    if (model)
        core->model_release(model);
    if (rc == 0)
        puts("Lumina 2 C SDK accepted generation and rejected an invalid height");
    return rc;
}

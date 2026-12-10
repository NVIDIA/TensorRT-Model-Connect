/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

/* A NULL output denotes a non-output distributed rank. */
int write_flux_pixels(FILE* output, const trtmc_image_result_view_v1* image, uint32_t height,
                      uint32_t width) {
    if (!output)
        return !image->pixels && !image->pixel_count && !image->width && !image->height &&
               image->channels == 3;
    if (!height || !width || (uint64_t)height * width > SIZE_MAX / (3 * sizeof(float)))
        return 0;
    const size_t count = (size_t)height * width * 3;
    if (image->height != height || image->width != width || image->channels != 3 ||
        image->pixel_count != count || !image->pixels)
        return 0;
    for (size_t i = 0; i < count; ++i)
        if (!(image->pixels[i] >= 0.0F && image->pixels[i] <= 1.0F))
            return 0;
    return fwrite(image->pixels, sizeof(float), count, output) == count;
}

int check_flux_c(const char* bundle, const char* root, trtmc_batch_text_to_image_item_v1* items,
                 size_t count, int batch, uint32_t height, uint32_t width, FILE* output) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_text_to_image_api_v1* scalar = NULL;
    const trtmc_batch_text_to_image_api_v1* batched = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 load = {0};
    int ok = 0;
    if (!count || (!batch && count != 1) || trtmc_get_api(1, 0, &core) != TRTMC_OK || !core ||
        core->header.byte_size < sizeof(*core))
        return 0;
    load.struct_size = sizeof(load);
    load.runtime_root = text(root);
    if (core->model_load(text(bundle), &load, &model, &error) != TRTMC_OK)
        goto done;
    if (core->model_get_task_api(model, text(TRTMC_TASK_TEXT_TO_IMAGE), 1, 0, &header, &error) !=
            TRTMC_OK ||
        !header || header->major != 1 || header->minor != 0 || header->byte_size < sizeof(*scalar))
        goto done;
    scalar = (const trtmc_text_to_image_api_v1*)header;
    if (batch) {
        if (core->model_get_task_api(model, text(TRTMC_TASK_BATCH_TEXT_TO_IMAGE), 1, 0, &header,
                                     &error) != TRTMC_OK ||
            !header || header->major != 1 || header->minor != 0 ||
            header->byte_size < sizeof(*batched))
            goto done;
        batched = (const trtmc_batch_text_to_image_api_v1*)header;
    }

    const trtmc_batch_text_to_image_request_v1 request = {items, count};
    const trtmc_config_entry_v1 invalid = {text("width"), {.kind = TRTMC_CONFIG_I64, .as.i64 = -1}};
    const trtmc_config_view_v1 original = items[count - 1].config;
    items[count - 1].config = (trtmc_config_view_v1){&invalid, 1};
    const trtmc_status rejected =
        batch ? batched->run_batch(model, &request, &result, &error)
              : scalar->run(model, &items[0].input, &items[0].config, &result, &error);
    items[count - 1].config = original;
    if (rejected != TRTMC_INVALID_CONFIG || result)
        goto done;
    core->error_release(error);
    error = NULL;
    const trtmc_status status =
        batch ? batched->run_batch(model, &request, &result, &error)
              : scalar->run(model, &items[0].input, &items[0].config, &result, &error);
    if (status != TRTMC_OK || !result)
        goto done;
    core->model_release(model);
    model = NULL;
    if (batch) {
        uint64_t result_count = 0;
        if (batched->result_count(result, &result_count, &error) != TRTMC_OK ||
            result_count != count)
            goto done;
    }
    for (size_t i = 0; i < count; ++i) {
        trtmc_image_result_view_v1 image = {0};
        const trtmc_status viewed = batch ? batched->result_item(result, i, &image, &error)
                                          : scalar->result_view(result, &image, &error);
        if (viewed != TRTMC_OK || !write_flux_pixels(output, &image, height, width))
            goto done;
    }
    ok = 1;
done:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        if (message.data)
            fwrite(message.data, 1, message.size, stderr);
        fputc('\n', stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return ok;
}

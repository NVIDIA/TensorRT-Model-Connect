/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "replay_c.h"

#include <string.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int verify_anima_c(const char* path, const char* root, const AnimaReplay* cases, size_t count) {
    const trtmc_core_api_v1* api = NULL;
    if (trtmc_get_api(1, 0, &api) != TRTMC_OK || !api || api->header.major != 1 ||
        api->header.minor != 0 || api->header.byte_size < sizeof(*api))
        return 0;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    const trtmc_api_header* table = NULL;
    options.struct_size = sizeof(options);
    options.runtime_root = text(root);
    int ok = 0;
    if (api->model_load(text(path), &options, &model, &error) != TRTMC_OK ||
        api->model_get_task_api(model, text(TRTMC_TASK_TEXT_TO_IMAGE), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_text_to_image_api_v1))
        goto done;
    const trtmc_text_to_image_api_v1* task = (const trtmc_text_to_image_api_v1*)table;
    for (size_t i = 0; i < count; ++i) {
        const AnimaReplay* c = &cases[i];
        const trtmc_text_to_image_request_v1 request = {c->prompt, c->initial};
        const trtmc_config_entry_v1 entries[] = {
            {text("negative_prompt"), {.kind = TRTMC_CONFIG_STRING, .as.string = c->negative}},
            {text("num_steps"), {.kind = TRTMC_CONFIG_I64, .as.i64 = c->steps}},
            {text("guidance_scale"), {.kind = TRTMC_CONFIG_F64, .as.f64 = c->guidance}},
        };
        const trtmc_config_view_v1 config = {entries, 3};
        if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
            goto done;
        // The final image remains readable after releasing the model.
        if (i + 1 == count) {
            api->model_release(model);
            model = NULL;
        }
        trtmc_image_result_view_v1 image = {0};
        if (task->result_view(result, &image, &error) != TRTMC_OK || image.width != 64 ||
            image.height != 64 || image.channels != 3 || image.pixel_count != 64 * 64 * 3 ||
            !image.pixels || c->expected.size != image.pixel_count || !c->expected.data ||
            memcmp(c->expected.data, image.pixels, (size_t)c->expected.size * sizeof(float)))
            goto done;
        api->result_release(result);
        result = NULL;
    }
    ok = count > 0;
done:
    api->result_release(result);
    api->model_release(model);
    api->error_release(error);
    return ok;
}

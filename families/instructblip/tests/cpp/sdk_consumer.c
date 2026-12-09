/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include <trtmc/language.h>
#include <trtmc/trtmc.h>

static trtmc_string_view str(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int verify_instructblip_c(const char* path, const char* runtime, trtmc_image_input_v1 image,
                          const char* prompt, int64_t limit, trtmc_i32_view ids,
                          trtmc_string_view expected) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.minor != 0 || core->header.byte_size < sizeof(*core))
        return 0;
    const trtmc_api_header* h = NULL;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = str(runtime);
    int ok = 0;
    if (core->model_load(str(path), &opts, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, str(TRTMC_TASK_IMAGES_TEXT_TO_TEXT), 1, 0, &h, &error) !=
            TRTMC_OK ||
        !h || h->major != 1 || h->minor != 0 ||
        h->byte_size < sizeof(trtmc_images_text_to_text_api_v1))
        goto done;
    const trtmc_images_text_to_text_api_v1* task = (const trtmc_images_text_to_text_api_v1*)h;
    trtmc_images_text_part_v1 parts[] = {{.kind = TRTMC_MEDIA_IMAGE, .content.image = image},
                                         {.kind = TRTMC_MEDIA_TEXT, .content.text = str(prompt)}};
    const trtmc_images_text_message_v1 msg = {TRTMC_ROLE_USER, parts, 2};
    const trtmc_images_text_to_text_request_v1 request = {.messages = &msg, .message_count = 1};
    trtmc_config_entry_v1 field = {str("top_k"), {.kind = TRTMC_CONFIG_I64, .as.i64 = 2}};
    const trtmc_config_view_v1 config = {&field, 1};
    if (task->run(model, &request, &config, &result, &error) != TRTMC_INVALID_CONFIG || result)
        goto done;
    core->error_release(error);
    error = NULL;
    field.name = str("max_new_tokens");
    field.value.as.i64 = limit;
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 view = {0};
    if (task->result_view(result, &view, &error) == TRTMC_OK && view.token_ids.size == ids.size &&
        view.text.size == expected.size &&
        (!ids.size || !memcmp(view.token_ids.data, ids.data, ids.size * sizeof(int32_t))) &&
        (!expected.size || !memcmp(view.text.data, expected.data, expected.size)))
        ok = 1;
done:
    if (error) {
        const trtmc_string_view m = core->error_message(error);
        if (m.size)
            fwrite(m.data, 1, (size_t)m.size, stderr);
        fputc('\n', stderr);
    }
    core->error_release(error);
    core->model_release(model);
    core->result_release(result);
    return ok;
}

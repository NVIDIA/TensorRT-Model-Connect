/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view string_view(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

int verify_lance_c(const char* path, const char* runtime, const trtmc_image_input_v1* image,
                   const char* question, trtmc_i32_view prefix, int64_t budget, trtmc_i32_view ids,
                   trtmc_string_view expected) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    int ok = 0;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = string_view(runtime);
    trtmc_config_entry_v1 fields[] = {
        {string_view("max_new_tokens"), {.kind = TRTMC_CONFIG_I64, .as.i64 = budget}},
        {string_view("temperature"), {.kind = TRTMC_CONFIG_F64, .as.f64 = 1}}};
    const trtmc_config_view_v1 config = {fields, 2};
    const trtmc_api_header* h = NULL;
    trtmc_status(TRTMC_CALL * view)(const trtmc_result*, trtmc_text_result_view_v1*,
                                    trtmc_error**) = NULL;
    if (core->model_load(string_view(path), &opts, &model, &error) != TRTMC_OK)
        goto done;
    if (image) {
        if (core->model_get_task_api(model, string_view(TRTMC_TASK_IMAGES_TEXT_TO_TEXT), 1, 0, &h,
                                     &error) != TRTMC_OK ||
            !h || h->byte_size < sizeof(trtmc_images_text_to_text_api_v1))
            goto done;
        const trtmc_images_text_to_text_api_v1* task = (const trtmc_images_text_to_text_api_v1*)h;
        trtmc_images_text_part_v1 parts[] = {
            {.kind = TRTMC_MEDIA_IMAGE, .content.image = *image},
            {.kind = TRTMC_MEDIA_TEXT, .content.text = string_view(question)}};
        trtmc_images_text_message_v1 msg = {TRTMC_ROLE_ASSISTANT, parts, 2};
        const trtmc_images_text_to_text_request_v1 req = {.messages = &msg, .message_count = 1};
        if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
            goto done;
        core->error_release(error);
        error = NULL;
        msg.role = TRTMC_ROLE_USER;
        if (task->run(model, &req, &config, &result, &error) != TRTMC_OK)
            goto done;
        view = task->result_view;
    } else {
        if (core->model_get_task_api(model, string_view(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &h,
                                     &error) != TRTMC_OK ||
            !h || h->byte_size < sizeof(trtmc_text_continuation_api_v1))
            goto done;
        const trtmc_text_continuation_api_v1* task = (const trtmc_text_continuation_api_v1*)h;
        const int32_t invalid = -1;
        trtmc_text_continuation_request_v1 req = {
            .prefix = {.kind = TRTMC_TEXT_TOKEN_IDS, .as.token_ids = {&invalid, 1}}};
        if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
            goto done;
        core->error_release(error);
        error = NULL;
        req.prefix.kind = TRTMC_TEXT_UTF8;
        req.prefix.as.text = string_view(question);
        trtmc_text_result_view_v1 raw = {0};
        if (task->run(model, &req, &config, &result, &error) != TRTMC_OK ||
            task->result_view(result, &raw, &error) != TRTMC_OK || raw.text.size != expected.size ||
            raw.token_ids.size != ids.size ||
            (ids.size && (!raw.token_ids.data ||
                          memcmp(raw.token_ids.data, ids.data, ids.size * sizeof(*ids.data)))) ||
            (expected.size &&
             (!raw.text.data || memcmp(raw.text.data, expected.data, expected.size))))
            goto done;
        core->result_release(result);
        result = NULL;
        req.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
        req.prefix.as.token_ids = prefix;
        if (task->run(model, &req, &config, &result, &error) != TRTMC_OK)
            goto done;
        view = task->result_view;
    }
    core->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 out = {0};
    if (view(result, &out, &error) != TRTMC_OK || out.text.size != expected.size ||
        out.token_ids.size != ids.size)
        goto done;
    ok =
        (!ids.size || (out.token_ids.data &&
                       !memcmp(out.token_ids.data, ids.data, ids.size * sizeof(int32_t)))) &&
        (!expected.size || (out.text.data && !memcmp(out.text.data, expected.data, expected.size)));
done:
    if (error) {
        const trtmc_string_view why = core->error_message(error);
        if (why.size)
            fwrite(why.data, 1, (size_t)why.size, stderr);
        fputc('\n', stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return ok;
}

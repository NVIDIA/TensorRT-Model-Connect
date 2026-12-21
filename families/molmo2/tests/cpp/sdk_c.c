/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_c.h"

#include <string.h>
#include <trtmc/language.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int verify_molmo_c(const char* path, const char* root, const ImageCase* cases, size_t count,
                   const TextCase* continuations, size_t text_count) {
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
        api->model_get_task_api(model, text(TRTMC_TASK_IMAGES_TEXT_TO_TEXT), 1, 0, &table,
                                &error) != TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_images_text_to_text_api_v1))
        goto done;
    const trtmc_images_text_to_text_api_v1* task = (const trtmc_images_text_to_text_api_v1*)table;
    uint64_t available = 0;
    if (api->model_task_count(model, &available, &error) != TRTMC_OK || available != 2 ||
        api->model_get_task_api(model, text(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->byte_size < sizeof(trtmc_text_continuation_api_v1) || table->major != 1 ||
        table->minor != 0)
        goto done;
    const trtmc_text_continuation_api_v1* continuation = (const void*)table;
    for (size_t i = 0; i < text_count; ++i) {
        const TextCase* c = &continuations[i];
        const trtmc_text_continuation_request_v1 request = {c->prefix};
        const trtmc_config_entry_v1 entries[] = {
            {text("max_new_tokens"), {.kind = TRTMC_CONFIG_I64, .as.i64 = 4}},
            {text("use_chat_template"), {.kind = TRTMC_CONFIG_BOOL, .as.boolean = c->chat}},
            {text("seed"), {.kind = TRTMC_CONFIG_I64, .as.i64 = 42}},
            {text("generation_mode"), {.kind = TRTMC_CONFIG_STRING, .as.string = text("raw")}}};
        const trtmc_config_view_v1 config = {entries, sizeof(entries) / sizeof(entries[0])};
        trtmc_text_result_view_v1 view = {0};
        if (continuation->run(model, &request, &config, &result, &error) != TRTMC_OK ||
            continuation->result_view(result, &view, &error) != TRTMC_OK ||
            view.text.size != c->text.size || view.token_ids.size != c->ids.size ||
            (view.text.size &&
             (!view.text.data || memcmp(view.text.data, c->text.data, view.text.size))) ||
            (view.token_ids.size &&
             (!view.token_ids.data ||
              memcmp(view.token_ids.data, c->ids.data, view.token_ids.size * sizeof(int32_t)))))
            goto done;
        api->result_release(result);
        result = NULL;
    }
    for (size_t i = 0; i < count; ++i) {
        const ImageCase* c = &cases[i];
        const trtmc_images_text_part_v1 parts[] = {
            {.kind = TRTMC_MEDIA_IMAGE, .content.image = c->image},
            {.kind = TRTMC_MEDIA_TEXT, .content.text = c->prompt}};
        const trtmc_images_text_message_v1 message = {TRTMC_ROLE_USER, parts, 2};
        const trtmc_images_text_to_text_request_v1 request = {.messages = &message,
                                                              .message_count = 1};
        const trtmc_config_entry_v1 entry = {text("max_new_tokens"),
                                             {.kind = TRTMC_CONFIG_I64, .as.i64 = c->limit}};
        const trtmc_config_view_v1 config = {&entry, 1};
        if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
            goto done;
        // The final generated tokens and text remain readable after releasing the model.
        if (i + 1 == count) {
            api->model_release(model);
            model = NULL;
        }
        trtmc_text_result_view_v1 view = {0};
        if (task->result_view(result, &view, &error) != TRTMC_OK ||
            view.token_ids.size != c->ids.size || view.text.size != c->text.size ||
            (view.token_ids.size &&
             (!view.token_ids.data ||
              memcmp(view.token_ids.data, c->ids.data, c->ids.size * sizeof(int32_t)))) ||
            (view.text.size &&
             (!view.text.data || memcmp(view.text.data, c->text.data, c->text.size))))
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

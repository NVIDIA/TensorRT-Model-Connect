/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#define STBI_ONLY_JPEG
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view string_view(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

static int matches(trtmc_text_result_view_v1 out, trtmc_i32_view ids, trtmc_string_view expected) {
    return out.text.size == expected.size && out.token_ids.size == ids.size &&
           (!ids.size || (out.token_ids.data &&
                          !memcmp(out.token_ids.data, ids.data, ids.size * sizeof(int32_t)))) &&
           (!expected.size ||
            (out.text.data && !memcmp(out.text.data, expected.data, expected.size)));
}

static int verify_internvl_c(const char* path, const char* runtime,
                             const trtmc_image_input_v1* image, trtmc_string_view question,
                             trtmc_i32_view prefix, int64_t budget, trtmc_i32_view ids,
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
            !h || h->major != 1 || h->minor != 0 ||
            h->byte_size < sizeof(trtmc_images_text_to_text_api_v1))
            goto done;
        const trtmc_images_text_to_text_api_v1* task = (const trtmc_images_text_to_text_api_v1*)h;
        trtmc_images_text_part_v1 parts[] = {{.kind = TRTMC_MEDIA_IMAGE, .content.image = *image},
                                             {.kind = TRTMC_MEDIA_TEXT, .content.text = question}};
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
            !h || h->major != 1 || h->minor != 0 ||
            h->byte_size < sizeof(trtmc_text_continuation_api_v1))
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
        req.prefix.as.text = question;
        trtmc_text_result_view_v1 raw = {0};
        if (task->run(model, &req, &config, &result, &error) != TRTMC_OK ||
            task->result_view(result, &raw, &error) != TRTMC_OK || !matches(raw, ids, expected))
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
    ok = view(result, &out, &error) == TRTMC_OK && matches(out, ids, expected);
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

// A local checkpoint fixture contains two native-endian int32 arrays followed by
// the complete UTF-8 prompt and expected text. The optional JPEG uses the CLI decoder.
int main(int argc, char** argv) {
    if (argc != 4 && argc != 5)
        return 2;
    FILE* file = fopen(argv[3], "rb");
    if (!file)
        return 2;
    uint32_t header[5];
    void* data = NULL;
    stbi_uc* rgb = NULL;
    trtmc_image_input_v1 image = {0};
    int ok = 0;
    if (fread(header, sizeof(header), 1, file) != 1 || fseek(file, 0, SEEK_END) != 0)
        goto done;
    const uint64_t prefix = header[0], expected = header[1], prompt_bytes = header[2],
                   text_bytes = header[3];
    const uint64_t bytes = (prefix + expected) * sizeof(int32_t) + prompt_bytes + text_bytes;
    const long end = ftell(file);
    if (end < 0 || bytes > SIZE_MAX || !header[4] || expected > header[4] ||
        (uint64_t)end != sizeof(header) + bytes || fseek(file, sizeof(header), SEEK_SET))
        goto done;
    data = malloc(bytes ? (size_t)bytes : 1);
    if (!data || fread(data, 1, (size_t)bytes, file) != bytes)
        goto done;
    if (argc == 5) {
        int w, h, channels;
        if (!stbi_info(argv[4], &w, &h, &channels) || w <= 0 || h <= 0 ||
            (int64_t)w * h > 1024 * 1024)
            goto done;
        const int initial_w = w, initial_h = h;
        rgb = stbi_load(argv[4], &w, &h, &channels, 3);
        if (!rgb || w != initial_w || h != initial_h)
            goto done;
        image = (trtmc_image_input_v1){rgb, (uint64_t)w * h * 3, (uint32_t)h, (uint32_t)w,
                                       3,   TRTMC_IMAGE_UINT8};
    }
    const int32_t* ids = data;
    const char* prompt = (const char*)(ids + prefix + expected);
    ok = verify_internvl_c(argv[1], argv[2], rgb ? &image : NULL,
                           (trtmc_string_view){prompt, prompt_bytes}, (trtmc_i32_view){ids, prefix},
                           header[4], (trtmc_i32_view){ids + prefix, expected},
                           (trtmc_string_view){prompt + prompt_bytes, text_bytes});
done:
    stbi_image_free(rgb);
    free(data);
    fclose(file);
    if (!ok)
        fputs("InternVL C11 result differs from the checkpoint fixture\n", stderr);
    return ok ? 0 : 1;
}

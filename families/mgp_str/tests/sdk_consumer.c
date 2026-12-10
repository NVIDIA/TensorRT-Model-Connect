/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for the MGP-STR end-to-end test.
 * Loads the bundle once, verifies that no runtime generation fields are
 * advertised, runs images_text_to_text on each image with an empty text part,
 * releases input buffers and the model before reading results, and prints one
 * JSON line per image. */
#include <errno.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/language.h>
#include <trtmc/trtmc.h>

_Static_assert(sizeof(float) == 4, "input uses float32");

static trtmc_string_view text_view(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static uint64_t parse_u64(const char* value, uint64_t limit) {
    char* end = NULL;
    uintmax_t parsed;
    errno = 0;
    parsed = strtoumax(value, &end, 10);
    if (errno || end == value || *end || parsed == 0 || parsed > limit)
        return UINT64_MAX;
    return (uint64_t)parsed;
}

static float* read_rgb_f32(const char* path, uint64_t height, uint64_t width, size_t* count) {
    float* buffer;
    FILE* file;
    if (height == UINT64_MAX || width == UINT64_MAX ||
        (size_t)height > SIZE_MAX / width / 3 / sizeof(float)) {
        fprintf(stderr, "invalid or overflowing image dimensions\n");
        return NULL;
    }
    *count = (size_t)height * width * 3;
    buffer = (float*)malloc(*count * sizeof(float));
    file = fopen(path, "rb");
    if (!buffer || !file || fread(buffer, sizeof(float), *count, file) != *count ||
        fgetc(file) != EOF || ferror(file)) {
        fprintf(stderr, "input must contain exactly HEIGHT x WIDTH x 3 float32 RGB values\n");
        free(buffer);
        buffer = NULL;
    }
    if (file)
        fclose(file);
    return buffer;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_images_text_to_text_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result** results = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_images_text_part_v1 parts[2];
    trtmc_images_text_message_v1 message;
    trtmc_images_text_to_text_request_v1 request = {0};
    trtmc_config_view_v1 config = {0};
    trtmc_text_result_view_v1 view;
    float* input = NULL;
    uint64_t height, width, field_count = 0, i;
    size_t count = 0, idx, image_count;
    int status = 1;

    if (argc < 6 || (argc - 3) % 3 != 0) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH [...]\n", argv[0]);
        return 2;
    }
    image_count = (size_t)(argc - 3) / 3;
    results = (trtmc_result**)calloc(image_count, sizeof(*results));
    if (!results)
        return 1;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain the v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = text_view(argv[2]);
    if (core->model_load(text_view(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, text_view(TRTMC_TASK_IMAGES_TEXT_TO_TEXT), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    if (!header || header->byte_size < sizeof(*task)) {
        fprintf(stderr, "incomplete images_text_to_text C table\n");
        goto cleanup;
    }
    task = (const trtmc_images_text_to_text_api_v1*)header;
    if (core->config_field_count(model, text_view(TRTMC_TASK_IMAGES_TEXT_TO_TEXT), 1, 0,
                                 &field_count, &error) != TRTMC_OK)
        goto cleanup;
    if (field_count != 0) {
        fprintf(stderr, "mgp_str must expose zero runtime config fields\n");
        goto cleanup;
    }

    for (idx = 0; idx < image_count; ++idx) {
        height = parse_u64(argv[4 + 3 * idx], INT32_MAX);
        width = parse_u64(argv[5 + 3 * idx], INT32_MAX);
        input = read_rgb_f32(argv[3 + 3 * idx], height, width, &count);
        if (!input)
            goto cleanup;
        parts[0].kind = TRTMC_MEDIA_IMAGE;
        parts[0].content.image =
            (trtmc_image_input_v1){input, count * sizeof(float), (uint32_t)height, (uint32_t)width,
                                   3,     TRTMC_IMAGE_FLOAT32};
        parts[1].kind = TRTMC_MEDIA_TEXT;
        parts[1].content.text = text_view("");
        message.role = TRTMC_ROLE_USER;
        message.parts = parts;
        message.part_count = 2;
        request.messages = &message;
        request.message_count = 1;
        if (task->run(model, &request, &config, &results[idx], &error) != TRTMC_OK)
            goto cleanup;
        free(input);
        input = NULL;
    }

    core->model_release(model);
    model = NULL;

    for (idx = 0; idx < image_count; ++idx) {
        if (task->result_view(results[idx], &view, &error) != TRTMC_OK)
            goto cleanup;
        if (view.token_ids.size != 0 || (view.text.size && !view.text.data)) {
            fprintf(stderr, "invalid mgp_str text result view\n");
            goto cleanup;
        }
        fputs("{\"task\":\"images_text_to_text\",\"token_ids\":[],\"text_hex\":\"", stdout);
        for (i = 0; i < view.text.size; ++i)
            printf("%02x", (unsigned)(unsigned char)view.text.data[i]);
        puts("\"}");
    }
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "C API error %d: ", (int)core->error_code(error));
        fwrite(msg.data, 1, (size_t)msg.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        for (idx = 0; idx < image_count; ++idx)
            core->result_release(results[idx]);
        core->model_release(model);
    }
    free(results);
    free(input);
    return status;
}

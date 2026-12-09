/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for the DiT end-to-end test. */
#include <errno.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/image.h>
#include <trtmc/trtmc.h>

_Static_assert(sizeof(float) == 4, "latents and pixels use float32");

static trtmc_string_view text_view(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static int same_str(trtmc_string_view left, const char* right) {
    return left.size == strlen(right) && memcmp(left.data, right, (size_t)left.size) == 0;
}

static float* read_f32_file(const char* path, size_t expected_count) {
    FILE* file = fopen(path, "rb");
    float* values = NULL;
    long size = 0;
    const size_t expected_bytes = expected_count * sizeof(float);
    if (!file || expected_count == 0 || expected_bytes / sizeof(float) != expected_count) {
        if (file)
            fclose(file);
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) == 0 && (size = ftell(file)) > 0 &&
        (size_t)size == expected_bytes && fseek(file, 0, SEEK_SET) == 0) {
        values = (float*)malloc(expected_bytes);
        if (values && fread(values, sizeof(float), expected_count, file) != expected_count) {
            free(values);
            values = NULL;
        }
    }
    fclose(file);
    return values;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_text_to_image_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_text_to_image_request_v1 request = {0};
    trtmc_config_entry_v1 entries[3] = {0};
    trtmc_config_view_v1 config = {0};
    trtmc_image_result_view_v1 view = {0};
    float* latents = NULL;
    FILE* output = NULL;
    size_t latent_count = 0;
    uint64_t field_count = 0, index;
    char* end = NULL;
    long long steps = 0;
    double guidance_scale = 4.0;
    long long seed = 0;
    int declares_steps = 0;
    int declares_guidance = 0;
    int declares_class_id = 0;
    int status = 1;

    if (argc != 9) {
        fprintf(stderr,
                "Usage: %s BUNDLE RUNTIME_ROOT PROMPT LATENTS_F32 LATENT_COUNT NUM_STEPS "
                "GUIDANCE_SCALE SEED\n",
                argv[0]);
        return 2;
    }
    errno = 0;
    const unsigned long long raw_count = strtoull(argv[5], &end, 10);
    if (errno || end == argv[5] || *end || raw_count == 0 || raw_count > 16U * 1024U * 1024U) {
        fprintf(stderr, "LATENT_COUNT out of range\n");
        return 2;
    }
    latent_count = (size_t)raw_count;

    errno = 0;
    steps = strtoll(argv[6], &end, 10);
    if (errno || end == argv[6] || *end || steps < 1) {
        fprintf(stderr, "NUM_STEPS must be a positive integer\n");
        return 2;
    }
    errno = 0;
    guidance_scale = strtod(argv[7], &end);
    if (errno || end == argv[7] || *end) {
        fprintf(stderr, "GUIDANCE_SCALE must be a number\n");
        return 2;
    }
    errno = 0;
    seed = strtoll(argv[8], &end, 10);
    if (errno || end == argv[8] || *end || seed < 0) {
        fprintf(stderr, "SEED must be a non-negative integer\n");
        return 2;
    }

    latents = read_f32_file(argv[4], latent_count);
    if (!latents) {
        fprintf(stderr, "LATENTS_F32 byte size must match LATENT_COUNT float32 values\n");
        return 2;
    }

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = text_view(argv[2]);
    if (core->model_load(text_view(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, text_view(TRTMC_TASK_TEXT_TO_IMAGE), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    if (!header || header->byte_size < sizeof(*task)) {
        fprintf(stderr, "incomplete text_to_image C table\n");
        goto cleanup;
    }
    task = (const trtmc_text_to_image_api_v1*)header;

    if (core->config_field_count(model, text_view(TRTMC_TASK_TEXT_TO_IMAGE), 1, 0, &field_count,
                                 &error) != TRTMC_OK)
        goto cleanup;
    for (index = 0; index < field_count; ++index) {
        trtmc_config_field_v1 field;
        if (core->config_field_info(model, text_view(TRTMC_TASK_TEXT_TO_IMAGE), 1, 0, index, &field,
                                    &error) != TRTMC_OK)
            goto cleanup;
        if (same_str(field.name, "num_steps") && field.kind == TRTMC_CONFIG_I64)
            declares_steps = 1;
        if (same_str(field.name, "guidance_scale") && field.kind == TRTMC_CONFIG_F64)
            declares_guidance = 1;
        if (same_str(field.name, "class_id") && field.kind == TRTMC_CONFIG_I64)
            declares_class_id = 1;
    }
    if (!declares_steps || !declares_guidance || !declares_class_id) {
        fprintf(stderr, "DiT must declare num_steps, guidance_scale, and class_id\n");
        goto cleanup;
    }

    entries[0].name = text_view("num_steps");
    entries[0].value.kind = TRTMC_CONFIG_I64;
    entries[0].value.as.i64 = (int64_t)steps;
    entries[1].name = text_view("guidance_scale");
    entries[1].value.kind = TRTMC_CONFIG_F64;
    entries[1].value.as.f64 = guidance_scale;
    entries[2].name = text_view("seed");
    entries[2].value.kind = TRTMC_CONFIG_I64;
    entries[2].value.as.i64 = (int64_t)seed;
    config.entries = entries;
    config.count = 3;

    request.prompt = text_view(argv[3]);
    request.initial_latents.data = latents;
    request.initial_latents.size = (uint64_t)latent_count;
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
        goto cleanup;

    /* Result must remain valid after caller inputs and model handle are released. */
    free(latents);
    latents = NULL;
    core->model_release(model);
    model = NULL;

    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    if (!view.pixels || !view.height || !view.width || view.channels != 3 ||
        view.pixel_count != (uint64_t)view.height * view.width * view.channels) {
        fprintf(stderr, "image result does not describe one RGB HWC image\n");
        goto cleanup;
    }
    /* Exclusively create fixed output in the caller's temporary working directory. */
    output = fopen("sdk_c.f32", "wbx");
    if (!output || fwrite(view.pixels, sizeof(float), (size_t)view.pixel_count, output) !=
                       (size_t)view.pixel_count) {
        fprintf(stderr, "failed to write sdk_c.f32\n");
        goto cleanup;
    }
    if (fclose(output) != 0) {
        output = NULL;
        fprintf(stderr, "failed to close sdk_c.f32\n");
        goto cleanup;
    }
    output = NULL;

    printf("{\"task\":\"text_to_image\",\"height\":%" PRIu32 ",\"width\":%" PRIu32
           ",\"channels\":%" PRIu32 "}\n",
           view.height, view.width, view.channels);
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view message = core->error_message(error);
        fprintf(stderr, "C API error %d: ", (int)core->error_code(error));
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(result);
        core->model_release(model);
    }
    if (output)
        fclose(output);
    free(latents);
    return status;
}

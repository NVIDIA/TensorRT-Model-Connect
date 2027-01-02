/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_pixels.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

static int check_flux_c(const char* bundle, const char* root,
                        trtmc_batch_text_to_image_item_v1* items, size_t count, int batch,
                        uint32_t height, uint32_t width, FILE* output) {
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

static int parse_integer(const char* value, int64_t low, int64_t high, int64_t* out) {
    char* end = NULL;
    errno = 0;
    intmax_t number = strtoimax(value, &end, 10);
    if (errno || end == value || *end || number < low || number > high)
        return 0;
    *out = (int64_t)number;
    return 1;
}

static int read_latents(const char* path, float** data, size_t* count) {
    if (!*path)
        return 1;
    FILE* file = fopen(path, "rb");
    if (!file)
        return 0;
    int ok = 0;
    if (fseek(file, 0, SEEK_END) == 0) {
        const long bytes = ftell(file);
        if (bytes > 0 && (uintmax_t)bytes <= SIZE_MAX && bytes % (long)sizeof(float) == 0 &&
            fseek(file, 0, SEEK_SET) == 0) {
            *count = (size_t)bytes / sizeof(float);
            *data = (float*)malloc((size_t)bytes);
            ok = *data && fread(*data, sizeof(float), *count, file) == *count;
        }
    }
    fclose(file);
    return ok;
}

static trtmc_config_entry_v1 integer_field(const char* name, int64_t value) {
    return (trtmc_config_entry_v1){text(name), {.kind = TRTMC_CONFIG_I64, .as.i64 = value}};
}

static int optional_number(trtmc_config_entry_v1* entries, size_t* count, const char* key,
                           const char* value) {
    if (!*value)
        return 1;
    char* end = NULL;
    errno = 0;
    const double v = strtod(value, &end);
    if (errno || end == value || *end || !isfinite(v))
        return 0;
    entries[(*count)++] =
        (trtmc_config_entry_v1){text(key), {.kind = TRTMC_CONFIG_F64, .as.f64 = v}};
    return 1;
}

int main(int argc, char** argv) {
    // Each trailing seed/prompt pair is passed as two argv entries, including spaces in a prompt.
    if (argc < 14 || (argc - 12) % 2 != 0) {
        fputs("usage: test_flux_sdk_c BUNDLE RUNTIME OUTPUT HEIGHT WIDTH STEPS BATCH LATENTS "
              "GUIDANCE CFG NEGATIVE [SEED PROMPT]...\n",
              stderr);
        return 1;
    }
    const size_t count = (size_t)(argc - 12) / 2;
    int64_t height, width, steps, batch, rank = 0;
    const char* rank_text = getenv("OMPI_COMM_WORLD_RANK");
    if (!parse_integer(argv[4], 1, UINT32_MAX, &height) ||
        !parse_integer(argv[5], 1, UINT32_MAX, &width) ||
        !parse_integer(argv[6], 1, INT32_MAX, &steps) || !parse_integer(argv[7], 0, 1, &batch) ||
        (!batch && count != 1) || (rank_text && !parse_integer(rank_text, 0, INT_MAX, &rank)))
        return 1;
    trtmc_batch_text_to_image_item_v1* items = calloc(count, sizeof(*items));
    trtmc_config_entry_v1(*fields)[7] = calloc(count, sizeof(*fields));
    float* latents = NULL;
    size_t latent_count = 0;
    FILE* output = NULL;
    int ok = 0;
    if (!items || !fields || !read_latents(argv[8], &latents, &latent_count))
        goto done;
    for (size_t i = 0; i < count; ++i) {
        int64_t seed;
        if (!parse_integer(argv[12 + 2 * i], INT64_MIN, INT64_MAX, &seed))
            goto done;
        size_t n = 0;
        fields[i][n++] = integer_field("seed", seed);
        fields[i][n++] = integer_field("num_steps", steps);
        fields[i][n++] = integer_field("height", height);
        fields[i][n++] = integer_field("width", width);
        if (!optional_number(fields[i], &n, "guidance_scale", argv[9]) ||
            !optional_number(fields[i], &n, "cfg_scale", argv[10]))
            goto done;
        if (*argv[11])
            fields[i][n++] =
                (trtmc_config_entry_v1){text("negative_prompt"),
                                        {.kind = TRTMC_CONFIG_STRING, .as.string = text(argv[11])}};
        items[i].input.prompt = text(argv[13 + 2 * i]);
        items[i].input.initial_latents = (trtmc_f32_view){latents, latent_count};
        items[i].config = (trtmc_config_view_v1){fields[i], n};
    }
    if (!rank && !(output = fopen(argv[3], "wb")))
        goto done;
    ok = check_flux_c(argv[1], argv[2], items, count, (int)batch, (uint32_t)height, (uint32_t)width,
                      output);
done:
    if (output && fclose(output) != 0)
        ok = 0;
    free(latents);
    free(fields);
    free(items);
    if (ok)
        printf("{\"flux_sdk\":\"c\",\"rank\":%" PRId64 ",\"worker\":%s,\"items\":%zu}\n", rank,
               rank ? "true" : "false", count);
    return !ok;
}

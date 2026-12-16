/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for Mochi E2E.
 * Loads a text_to_video bundle, verifies Config schema metadata, runs
 * text_to_video with the given prompt, seed, steps and guidance_scale,
 * releases the model before reading the result, writes THWC float32 frames,
 * and prints a JSON summary. */
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>
#include <trtmc/video.h>

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static int64_t parse_i64(const char* value, int64_t minimum, int64_t maximum) {
    char* end = NULL;
    intmax_t parsed;
    errno = 0;
    parsed = strtoimax(value, &end, 10);
    if (errno || end == value || *end || parsed < minimum || parsed > maximum)
        return -1;
    return (int64_t)parsed;
}

static int parse_f64(const char* value, double* out) {
    char* end = NULL;
    double parsed;
    errno = 0;
    parsed = strtod(value, &end);
    if (errno || end == value || *end || !isfinite(parsed))
        return 0;
    *out = parsed;
    return 1;
}

static int same_name(trtmc_string_view name, const char* expected) {
    return name.size == strlen(expected) && memcmp(name.data, expected, (size_t)name.size) == 0;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_text_to_video_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_text_to_video_request_v1 request = {0};
    trtmc_video_result_view_v1 view = {0};
    trtmc_config_entry_v1 entries[5];
    trtmc_config_view_v1 config = {0};
    trtmc_config_field_v1 field = {0};
    FILE* file = NULL;
    float* latents = NULL;
    long input_size = 0;
    int64_t seed, steps;
    double guidance = 0.0, fps = 0.0;
    uint64_t i, j, field_count = 0;
    uint32_t height = 0, width = 0;
    int seen_seed = 0, seen_steps = 0, seen_guidance = 0, status = 1;

    if (argc != 11) {
        fprintf(stderr,
                "Usage: %s BUNDLE RUNTIME_ROOT PROMPT NEGATIVE_PROMPT SEED STEPS GUIDANCE FPS "
                "FRAMES_F32 LATENTS_F32\n",
                argv[0]);
        return 2;
    }
    seed = parse_i64(argv[5], 0, 4294967295LL);
    steps = parse_i64(argv[6], 2, 1000);
    if (seed < 0 || steps < 0 || !parse_f64(argv[7], &guidance) || guidance < 0.0 ||
        !parse_f64(argv[8], &fps) || !(fps > 0.0 && fps <= 240.0)) {
        fprintf(stderr, "invalid seed, step count, guidance scale or fps\n");
        return 2;
    }

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain the v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, text(TRTMC_TASK_TEXT_TO_VIDEO), 1, 0, &header, &error) !=
        TRTMC_OK)
        goto cleanup;
    if (!header || header->byte_size < sizeof(*task)) {
        fprintf(stderr, "incomplete text_to_video C table\n");
        goto cleanup;
    }
    task = (const trtmc_text_to_video_api_v1*)header;
    if (core->config_field_count(model, text(TRTMC_TASK_TEXT_TO_VIDEO), 1, 0, &field_count,
                                 &error) != TRTMC_OK)
        goto cleanup;
    for (i = 0; i < field_count; ++i) {
        if (core->config_field_info(model, text(TRTMC_TASK_TEXT_TO_VIDEO), 1, 0, i, &field,
                                    &error) != TRTMC_OK)
            goto cleanup;
        if (field.kind == TRTMC_CONFIG_I64 && field.has_fixed_default) {
            seen_seed |= same_name(field.name, "seed");
            seen_steps |= same_name(field.name, "num_steps");
        }
        if (field.kind == TRTMC_CONFIG_F64 && field.has_fixed_default)
            seen_guidance |= same_name(field.name, "guidance_scale");
    }
    if (field_count != 8 || !seen_seed || !seen_steps || !seen_guidance) {
        fprintf(stderr, "expected eight Config fields including seed, num_steps, guidance_scale\n");
        goto cleanup;
    }

    file = fopen(argv[10], "rb");
    if (!file || fseek(file, 0, SEEK_END) != 0)
        goto cleanup;
    input_size = ftell(file);
    if (input_size <= 0 || input_size > 12 * 15 * 106 * 106 * 4 || input_size % 4 != 0 ||
        fseek(file, 0, SEEK_SET) != 0)
        goto cleanup;
    latents = (float*)malloc((size_t)input_size);
    if (!latents || fread(latents, 1, (size_t)input_size, file) != (size_t)input_size)
        goto cleanup;
    fclose(file);
    file = NULL;
    request.prompt = text(argv[3]);
    request.initial_latents.data = latents;
    request.initial_latents.size = (uint64_t)input_size / sizeof(float);
    entries[0].name = text("negative_prompt");
    entries[0].value.kind = TRTMC_CONFIG_STRING;
    entries[0].value.as.string = text(argv[4]);
    entries[1].name = text("seed");
    entries[1].value.kind = TRTMC_CONFIG_I64;
    entries[1].value.as.i64 = seed;
    entries[2].name = text("num_steps");
    entries[2].value.kind = TRTMC_CONFIG_I64;
    entries[2].value.as.i64 = steps;
    entries[3].name = text("guidance_scale");
    entries[3].value.kind = TRTMC_CONFIG_F64;
    entries[3].value.as.f64 = guidance;
    entries[4].name = text("fps");
    entries[4].value.kind = TRTMC_CONFIG_F64;
    entries[4].value.as.f64 = fps;
    config.entries = entries;
    config.count = 5;
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
        goto cleanup;

    /* Result must stay readable after the model is released. */
    core->model_release(model);
    model = NULL;

    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    if (!view.frame_count || !view.frames || view.conditioned_prefix_frames != 0 ||
        view.timestamps_seconds.size != view.frame_count) {
        fprintf(stderr, "video result has no frames, a conditioned prefix or no clock\n");
        goto cleanup;
    }
    height = view.frames[0].height;
    width = view.frames[0].width;
    file = fopen(argv[9], "wb");
    if (!file)
        goto cleanup;
    for (i = 0; i < view.frame_count; ++i) {
        const trtmc_image_result_view_v1* frame = &view.frames[i];
        const uint64_t expected_count = (uint64_t)height * (uint64_t)width * 3ULL;
        if (frame->height != height || frame->width != width || frame->channels != 3 ||
            frame->pixel_count != expected_count || !frame->pixels ||
            !isfinite(view.timestamps_seconds.data[i]) ||
            fabs(view.timestamps_seconds.data[i] - (double)i / fps) > 1e-12) {
            fprintf(stderr, "frame %" PRIu64 " does not match the video result contract\n", i);
            goto cleanup;
        }
        for (j = 0; j < frame->pixel_count; ++j) {
            if (!(frame->pixels[j] >= 0.0F && frame->pixels[j] <= 1.0F)) {
                fprintf(stderr, "frame %" PRIu64 " has a pixel outside [0, 1]\n", i);
                goto cleanup;
            }
        }
        if (fwrite(frame->pixels, sizeof(float), (size_t)frame->pixel_count, file) !=
            (size_t)frame->pixel_count)
            goto cleanup;
    }
    if (fclose(file) != 0) {
        file = NULL;
        goto cleanup;
    }
    file = NULL;
    printf("{\"task\":\"text_to_video\",\"frames\":%" PRIu64 ",\"height\":%" PRIu32
           ",\"width\":%" PRIu32 ",\"inference_ms\":%.3f}\n",
           view.frame_count, height, width, view.inference_ms);
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    free(latents);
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
    if (file)
        fclose(file);
    return status;
}

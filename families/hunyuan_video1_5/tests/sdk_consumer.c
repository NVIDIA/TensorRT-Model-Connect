/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for the HunyuanVideo 1.5 text_to_video end-to-end test.
 * Replays caller-supplied CTHW initial latents through text_to_video, releases the
 * model before reading the owned result, writes THWC float32 frames, and prints JSON. */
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

_Static_assert(sizeof(float) == 4, "latents and frames use float32");

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static int same(trtmc_string_view left, const char* right) {
    return left.size == strlen(right) && memcmp(left.data, right, (size_t)left.size) == 0;
}

static float* read_floats(const char* path, size_t* count) {
    FILE* file = fopen(path, "rb");
    float* values = NULL;
    long size = 0;
    if (!file)
        return NULL;
    if (fseek(file, 0, SEEK_END) == 0 && (size = ftell(file)) > 0 && size % 4 == 0 &&
        fseek(file, 0, SEEK_SET) == 0) {
        *count = (size_t)size / sizeof(float);
        values = (float*)malloc((size_t)size);
        if (values && fread(values, sizeof(float), *count, file) != *count) {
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
    const trtmc_text_to_video_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_text_to_video_request_v1 request = {0};
    trtmc_config_entry_v1 entries[4] = {0};
    trtmc_config_view_v1 config = {0};
    trtmc_video_result_view_v1 view = {0};
    float* latents = NULL;
    char prompt[8192];
    FILE* prompt_file = NULL;
    size_t prompt_bytes = 0;
    FILE* output = NULL;
    size_t latent_count = 0;
    uint64_t field_count = 0, index = 0, px = 0;
    uint32_t height = 0, width = 0;
    char* end = NULL;
    long long steps = 0;
    double guidance_scale = 0.0;
    double fps = 15.0;
    int declares_steps = 0, declares_guidance = 0, declares_fps = 0;
    int status = 1;

    if (argc != 8 && argc != 10) {
        fprintf(stderr,
                "Usage: %s BUNDLE RUNTIME_ROOT PROMPT_FILE LATENTS_F32 NUM_STEPS FPS FRAMES_F32 "
                "[CFG_SCALE NEGATIVE_PROMPT]\n",
                argv[0]);
        return 2;
    }
    errno = 0;
    steps = strtoll(argv[5], &end, 10);
    if (errno || end == argv[5] || *end || steps < 1 || steps > 1000) {
        fprintf(stderr, "NUM_STEPS must be an integer in 1..1000\n");
        return 2;
    }
    errno = 0;
    fps = strtod(argv[6], &end);
    if (errno || end == argv[6] || *end || !isfinite(fps) || !(fps > 0.0 && fps <= 240.0)) {
        fprintf(stderr, "FPS must be finite in (0, 240]\n");
        return 2;
    }
    if (argc == 10) {
        errno = 0;
        guidance_scale = strtod(argv[8], &end);
        if (errno || end == argv[8] || *end || !isfinite(guidance_scale) || guidance_scale < 0.0) {
            fprintf(stderr, "CFG_SCALE must be a finite nonnegative number\n");
            return 2;
        }
    }
    prompt_file = fopen(argv[3], "rb");
    if (!prompt_file) {
        fprintf(stderr, "Failed to read PROMPT_FILE\n");
        return 2;
    }
    prompt_bytes = fread(prompt, 1, sizeof(prompt), prompt_file);
    const int invalid_prompt = ferror(prompt_file) || fgetc(prompt_file) != EOF;
    fclose(prompt_file);
    if (invalid_prompt) {
        fprintf(stderr, "PROMPT_FILE must fit within 8192 bytes\n");
        return 2;
    }
    latents = read_floats(argv[4], &latent_count);
    if (!latents) {
        fprintf(stderr, "LATENTS_F32 must be a non-empty float32 file\n");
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
    for (index = 0; index < field_count; ++index) {
        trtmc_config_field_v1 field = {0};
        if (core->config_field_info(model, text(TRTMC_TASK_TEXT_TO_VIDEO), 1, 0, index, &field,
                                    &error) != TRTMC_OK)
            goto cleanup;
        if (same(field.name, "num_steps") && field.kind == TRTMC_CONFIG_I64)
            declares_steps = 1;
        if (same(field.name, "guidance_scale") && field.kind == TRTMC_CONFIG_F64)
            declares_guidance = 1;
        if (same(field.name, "fps") && field.kind == TRTMC_CONFIG_F64)
            declares_fps = 1;
    }
    if (!declares_steps || !declares_guidance || !declares_fps) {
        fprintf(stderr, "HunyuanVideo 1.5 must declare num_steps, guidance_scale, and fps\n");
        goto cleanup;
    }

    entries[0].name = text("num_steps");
    entries[0].value.kind = TRTMC_CONFIG_I64;
    entries[0].value.as.i64 = (int64_t)steps;
    entries[1].name = text("fps");
    entries[1].value.kind = TRTMC_CONFIG_F64;
    entries[1].value.as.f64 = fps;
    config.entries = entries;
    config.count = 2;
    if (argc == 10) {
        entries[2].name = text("guidance_scale");
        entries[2].value.kind = TRTMC_CONFIG_F64;
        entries[2].value.as.f64 = guidance_scale;
        entries[3].name = text("negative_prompt");
        entries[3].value.kind = TRTMC_CONFIG_STRING;
        entries[3].value.as.string = text(argv[9]);
        config.count = 4;
    }
    request.prompt = (trtmc_string_view){prompt, (uint64_t)prompt_bytes};
    request.initial_latents.data = latents;
    request.initial_latents.size = (uint64_t)latent_count;
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
        goto cleanup;

    /* Result must stay readable after its inputs and model are released. */
    free(latents);
    latents = NULL;
    core->model_release(model);
    model = NULL;

    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    if (!view.frame_count || !view.frames || view.conditioned_prefix_frames != 0 ||
        view.timestamps_seconds.size != view.frame_count) {
        fprintf(stderr, "video result has no frames, a conditioned prefix, or no clock\n");
        goto cleanup;
    }
    height = view.frames[0].height;
    width = view.frames[0].width;
    if (!argv[7][0] || strchr(argv[7], '/') != NULL || strchr(argv[7], '\\') != NULL ||
        strcmp(argv[7], ".") == 0 || strcmp(argv[7], "..") == 0) {
        fprintf(stderr, "FRAMES_F32 must be a plain filename in the working directory\n");
        goto cleanup;
    }
    output = fopen(argv[7], "wbx");
    if (!output) {
        fprintf(stderr, "failed to create FRAMES_F32 exclusively\n");
        goto cleanup;
    }
    for (index = 0; index < view.frame_count; ++index) {
        const trtmc_image_result_view_v1* frame = &view.frames[index];
        const uint64_t expected_count = (uint64_t)height * (uint64_t)width * 3ULL;
        if (frame->height != height || frame->width != width || frame->channels != 3 ||
            frame->pixel_count != expected_count || !frame->pixels ||
            !isfinite(view.timestamps_seconds.data[index]) ||
            fabs(view.timestamps_seconds.data[index] - (double)index / fps) > 1e-12) {
            fprintf(stderr, "frame %" PRIu64 " violates video result contract\n", index);
            goto cleanup;
        }
        for (px = 0; px < frame->pixel_count; ++px) {
            if (!(frame->pixels[px] >= 0.0F && frame->pixels[px] <= 1.0F)) {
                fprintf(stderr, "frame %" PRIu64 " has pixel outside [0, 1]\n", index);
                goto cleanup;
            }
        }
        if (fwrite(frame->pixels, sizeof(float), (size_t)frame->pixel_count, output) !=
            (size_t)frame->pixel_count) {
            fprintf(stderr, "failed to write FRAMES_F32\n");
            goto cleanup;
        }
    }
    if (fclose(output) != 0) {
        output = NULL;
        fprintf(stderr, "failed to close FRAMES_F32\n");
        goto cleanup;
    }
    output = NULL;

    printf("{\"task\":\"text_to_video\",\"frames\":%" PRIu64 ",\"height\":%" PRIu32
           ",\"width\":%" PRIu32 ",\"channels\":3}\n",
           view.frame_count, height, width);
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

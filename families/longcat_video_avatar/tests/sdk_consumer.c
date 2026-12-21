/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for LongCat-Video-Avatar 1.6 E2E.
 * Usage:
 *   test_longcat_video_avatar_sdk_c <bundle> <image_raw_u8> <img_w> <img_h>
 *       <audio_raw_f32> <sample_rate> <prompt> <steps> <seed> <fps> <out_video_raw_u8>
 *       [<runtime_root>]
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>
#include <trtmc/video.h>

static trtmc_string_view view_cstr(const char* s) {
    const trtmc_string_view out = {s, (uint64_t)strlen(s)};
    return out;
}

static uint8_t* read_file_bytes(const char* path, size_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

int main(int argc, char** argv) {
    if (argc != 12 && argc != 13) {
        fprintf(stderr, "Expected 11 or 12 arguments, got %d\n", argc - 1);
        return 2;
    }
    const char* bundle_path = argv[1];
    const char* img_path = argv[2];
    const int32_t img_w = (int32_t)strtol(argv[3], NULL, 10);
    const int32_t img_h = (int32_t)strtol(argv[4], NULL, 10);
    const char* audio_path = argv[5];
    const int32_t sample_rate = (int32_t)strtol(argv[6], NULL, 10);
    const char* prompt = argv[7];
    const int64_t steps = (int64_t)strtoll(argv[8], NULL, 10);
    const int64_t seed = (int64_t)strtoll(argv[9], NULL, 10);
    const double fps = strtod(argv[10], NULL);
    const char* out_path = argv[11];
    const char* runtime_root = (argc == 13) ? argv[12] : "";

    size_t img_bytes = 0;
    uint8_t* img_buf = read_file_bytes(img_path, &img_bytes);
    size_t aud_bytes = 0;
    uint8_t* aud_buf = read_file_bytes(audio_path, &aud_bytes);
    if (!img_buf || !aud_buf || img_w <= 0 || img_h <= 0 ||
        img_bytes != (size_t)img_w * (size_t)img_h * 3U || (aud_bytes % sizeof(float)) != 0U) {
        fprintf(stderr, "Invalid image or audio input buffer\n");
        free(img_buf);
        free(aud_buf);
        return 1;
    }

    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* hdr = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    int rc = 1;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        goto done;

    {
        trtmc_load_options_v1 load_opts = {0};
        load_opts.struct_size = sizeof(load_opts);
        if (runtime_root && runtime_root[0] != '\0')
            load_opts.runtime_root = view_cstr(runtime_root);
        if (core->model_load(view_cstr(bundle_path), &load_opts, &model, &error) != TRTMC_OK)
            goto done;
    }

    if (core->model_get_task_api(model, view_cstr(TRTMC_TASK_AUDIO_IMAGE_TEXT_TO_VIDEO), 1, 0, &hdr,
                                 &error) != TRTMC_OK ||
        !hdr)
        goto done;

    {
        const trtmc_audio_image_text_to_video_api_v1* api =
            (const trtmc_audio_image_text_to_video_api_v1*)hdr;
        trtmc_config_entry_v1 entries[3];
        trtmc_config_view_v1 cfg = {0};
        trtmc_audio_image_text_to_video_request_v1 req = {0};
        trtmc_video_result_view_v1 view = {0};

        entries[0].name = view_cstr("seed");
        entries[0].value.kind = TRTMC_CONFIG_I64;
        entries[0].value.as.i64 = seed;
        entries[1].name = view_cstr("num_steps");
        entries[1].value.kind = TRTMC_CONFIG_I64;
        entries[1].value.as.i64 = steps;
        entries[2].name = view_cstr("fps");
        entries[2].value.kind = TRTMC_CONFIG_F64;
        entries[2].value.as.f64 = fps;
        cfg.entries = entries;
        cfg.count = 3;

        req.audio.samples = (const float*)aud_buf;
        req.audio.sample_count = (uint64_t)(aud_bytes / sizeof(float));
        req.audio.has_sample_rate = 1;
        req.audio.sample_rate = (uint32_t)sample_rate;
        req.audio.channels = 1;

        req.initial_image.data = img_buf;
        req.initial_image.byte_size = (uint64_t)img_bytes;
        req.initial_image.height = (uint32_t)img_h;
        req.initial_image.width = (uint32_t)img_w;
        req.initial_image.channels = 3;
        req.initial_image.format = TRTMC_IMAGE_UINT8;
        req.prompt = view_cstr(prompt);

        if (api->run(model, &req, &cfg, &result, &error) != TRTMC_OK)
            goto done;

        /* Release model before inspecting owned result to verify result independence. */
        core->model_release(model);
        model = NULL;

        if (api->result_view(result, &view, &error) != TRTMC_OK || view.frame_count == 0)
            goto done;

        FILE* out = fopen(out_path, "wb");
        if (!out)
            goto done;
        const uint32_t h = view.frames[0].height;
        const uint32_t w = view.frames[0].width;
        const uint32_t ch = view.frames[0].channels;
        const size_t frame_elems = (size_t)h * (size_t)w * (size_t)ch;
        uint8_t* row_u8 = (uint8_t*)malloc(frame_elems);
        if (!row_u8) {
            fclose(out);
            goto done;
        }
        for (uint64_t f = 0; f < view.frame_count; ++f) {
            if (view.frames[f].height != h || view.frames[f].width != w ||
                view.frames[f].channels != ch) {
                fprintf(stderr, "sdk_consumer.c error: inconsistent frame geometry\n");
                free(row_u8);
                fclose(out);
                goto done;
            }
            const float* src = view.frames[f].pixels;
            for (size_t i = 0; i < frame_elems; ++i) {
                float v = src[i];
                if (v < 0.0F)
                    v = 0.0F;
                if (v > 1.0F)
                    v = 1.0F;
                row_u8[i] = (uint8_t)lroundf(v * 255.0F);
            }
            if (fwrite(row_u8, 1, frame_elems, out) != frame_elems) {
                fprintf(stderr, "sdk_consumer.c error: failed to write %s\n", out_path);
                free(row_u8);
                fclose(out);
                goto done;
            }
        }
        free(row_u8);
        if (fclose(out) != 0) {
            fprintf(stderr, "sdk_consumer.c error: failed to close %s\n", out_path);
            goto done;
        }
        printf("{\"width\":%u,\"height\":%u,\"num_frames\":%llu,\"channels\":%u,"
               "\"conditioned_prefix_frames\":%llu,\"timestamps_seconds\":[",
               w, h, (unsigned long long)view.frame_count, ch,
               (unsigned long long)view.conditioned_prefix_frames);
        for (uint64_t i = 0; i < view.timestamps_seconds.size; ++i) {
            printf("%s%.9f", i == 0 ? "" : ",", view.timestamps_seconds.data[i]);
        }
        printf("]}\n");
        rc = 0;
    }

done:
    if (error && core) {
        trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "sdk_consumer.c error: %.*s\n", (int)msg.size, msg.data ? msg.data : "");
        core->error_release(error);
    }
    if (result && core)
        core->result_release(result);
    if (model && core)
        core->model_release(model);
    free(img_buf);
    free(aud_buf);
    return rc;
}

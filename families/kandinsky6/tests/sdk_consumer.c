/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for Kandinsky 6 E2E.
 * Exercises both trtmc_text_to_audio_video_api_v1 (when IMAGE_RAW_U8 == "-")
 * and trtmc_initial_image_text_to_audio_video_api_v1 (when given a raw HWC uint8 RGB buffer),
 * releases the model before inspecting the owned result, and writes raw float32 video and audio. */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <trtmc/trtmc.h>
#include <trtmc/video.h>
#include <unistd.h>

static int write_regular_fd(int fd, const void* data, size_t nbytes) {
    struct stat st;
    const uint8_t* ptr = (const uint8_t*)data;
    size_t done = 0;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
        return 0;
    while (done < nbytes) {
        const ssize_t n = write(fd, ptr + done, nbytes - done);
        if (n <= 0)
            return 0;
        done += (size_t)n;
    }
    return 1;
}

static trtmc_string_view view_cstr(const char* s) {
    const trtmc_string_view out = {s, (uint64_t)strlen(s)};
    return out;
}

static int parse_i64_strict(const char* text, int64_t lo, int64_t hi, int64_t* out) {
    char* end = NULL;
    intmax_t v;
    errno = 0;
    v = strtoimax(text, &end, 10);
    if (errno || end == text || *end != '\0' || v < lo || v > hi)
        return 0;
    *out = (int64_t)v;
    return 1;
}

static int parse_f64_strict(const char* text, double* out) {
    char* end = NULL;
    double v;
    errno = 0;
    v = strtod(text, &end);
    if (errno || end == text || *end != '\0' || !isfinite(v))
        return 0;
    *out = v;
    return 1;
}

static int read_exact_file(const char* path, uint8_t** buf_out, size_t expected_bytes) {
    int flags = O_RDONLY | O_NONBLOCK;
    int fd;
    struct stat st;
    uint8_t* buf = NULL;
    size_t done = 0;
    uint8_t extra = 0;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    fd = open(path, flags);
    if (fd < 0)
        return 0;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (size_t)st.st_size != expected_bytes) {
        close(fd);
        return 0;
    }
    buf = (uint8_t*)malloc(expected_bytes);
    if (!buf) {
        close(fd);
        return 0;
    }
    while (done < expected_bytes) {
        const ssize_t n = read(fd, buf + done, expected_bytes - done);
        if (n <= 0) {
            free(buf);
            close(fd);
            return 0;
        }
        done += (size_t)n;
    }
    if (read(fd, &extra, 1) != 0) {
        free(buf);
        close(fd);
        return 0;
    }
    close(fd);
    *buf_out = buf;
    return 1;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* hdr = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 load_opts = {0};
    trtmc_config_entry_v1 entries[4];
    trtmc_config_view_v1 cfg = {0};
    trtmc_audio_video_result_view_v1 av_view = {0};
    uint8_t* img_bytes = NULL;
    int64_t seed = 0, steps = 0, img_h = 0, img_w = 0, v_fd = -1, a_fd = -1;
    double guidance = 0.0, fps = 0.0;
    uint64_t field_count = 0, i = 0, j = 0;
    int use_image = 0, rc = 1;
    const char* task_name = NULL;

    if (argc != 13) {
        fprintf(stderr,
                "Usage: %s BUNDLE RUNTIME_ROOT PROMPT IMAGE_RAW_U8 IMG_H IMG_W SEED STEPS "
                "GUIDANCE FPS VIDEO_FD AUDIO_FD\n",
                argv[0]);
        return 2;
    }
    use_image = strcmp(argv[4], "-") != 0;
    if (!parse_i64_strict(argv[5], 0, 8192, &img_h) ||
        !parse_i64_strict(argv[6], 0, 8192, &img_w) ||
        !parse_i64_strict(argv[7], 0, 4294967295LL, &seed) ||
        !parse_i64_strict(argv[8], 1, 1000, &steps) || !parse_f64_strict(argv[9], &guidance) ||
        guidance < 0.0 || !parse_f64_strict(argv[10], &fps) || !(fps > 0.0 && fps <= 240.0) ||
        !parse_i64_strict(argv[11], 3, 1048576, &v_fd) ||
        !parse_i64_strict(argv[12], 3, 1048576, &a_fd) || v_fd == a_fd) {
        fprintf(stderr, "Invalid numeric argument\n");
        return 2;
    }

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    load_opts.struct_size = sizeof(load_opts);
    load_opts.runtime_root = view_cstr(argv[2]);
    if (core->model_load(view_cstr(argv[1]), &load_opts, &model, &error) != TRTMC_OK)
        goto done;

    task_name =
        use_image ? TRTMC_TASK_INITIAL_IMAGE_TEXT_TO_AUDIO_VIDEO : TRTMC_TASK_TEXT_TO_AUDIO_VIDEO;
    if (core->config_field_count(model, view_cstr(task_name), 1, 0, &field_count, &error) !=
            TRTMC_OK ||
        field_count != 5) {
        fprintf(stderr, "Expected 5 Config fields on %s\n", task_name);
        goto done;
    }
    if (core->model_get_task_api(model, view_cstr(task_name), 1, 0, &hdr, &error) != TRTMC_OK ||
        !hdr)
        goto done;

    entries[0].name = view_cstr("seed");
    entries[0].value.kind = TRTMC_CONFIG_I64;
    entries[0].value.as.i64 = seed;
    entries[1].name = view_cstr("num_steps");
    entries[1].value.kind = TRTMC_CONFIG_I64;
    entries[1].value.as.i64 = steps;
    entries[2].name = view_cstr("guidance_scale");
    entries[2].value.kind = TRTMC_CONFIG_F64;
    entries[2].value.as.f64 = guidance;
    entries[3].name = view_cstr("fps");
    entries[3].value.kind = TRTMC_CONFIG_F64;
    entries[3].value.as.f64 = fps;
    cfg.entries = entries;
    cfg.count = 4;

    if (use_image) {
        const trtmc_initial_image_text_to_audio_video_api_v1* i2av =
            (const trtmc_initial_image_text_to_audio_video_api_v1*)hdr;
        trtmc_initial_image_text_to_audio_video_request_v1 req = {0};
        const size_t nbytes = (size_t)img_h * (size_t)img_w * 3U;
        if (hdr->byte_size < sizeof(*i2av) || img_h <= 0 || img_w <= 0 ||
            !read_exact_file(argv[4], &img_bytes, nbytes)) {
            fprintf(stderr, "Failed to read raw RGB uint8 image\n");
            goto done;
        }
        req.initial_image.data = img_bytes;
        req.initial_image.byte_size = (uint64_t)nbytes;
        req.initial_image.height = (uint32_t)img_h;
        req.initial_image.width = (uint32_t)img_w;
        req.initial_image.channels = 3U;
        req.initial_image.format = TRTMC_IMAGE_UINT8;
        req.prompt = view_cstr(argv[3]);
        if (i2av->run(model, &req, &cfg, &result, &error) != TRTMC_OK)
            goto done;
        core->model_release(model);
        model = NULL;
        if (i2av->result_view(result, &av_view, &error) != TRTMC_OK)
            goto done;
    } else {
        const trtmc_text_to_audio_video_api_v1* t2av = (const trtmc_text_to_audio_video_api_v1*)hdr;
        trtmc_text_to_audio_video_request_v1 req = {0};
        if (hdr->byte_size < sizeof(*t2av))
            goto done;
        req.prompt = view_cstr(argv[3]);
        if (t2av->run(model, &req, &cfg, &result, &error) != TRTMC_OK)
            goto done;
        core->model_release(model);
        model = NULL;
        if (t2av->result_view(result, &av_view, &error) != TRTMC_OK)
            goto done;
    }

    if (!av_view.video.frame_count || !av_view.video.frames ||
        av_view.video.conditioned_prefix_frames != 0 ||
        av_view.video.timestamps_seconds.size != av_view.video.frame_count ||
        av_view.audio_start_seconds != 0.0 || av_view.audio.audio.channels != 1 ||
        av_view.audio.audio.sample_rate != 44100 || !av_view.audio.audio.sample_count ||
        !av_view.audio.audio.samples) {
        fprintf(stderr, "AudioVideoResult contract check failed\n");
        goto done;
    }

    for (i = 0; i < av_view.video.frame_count; ++i) {
        const trtmc_image_result_view_v1* fr = &av_view.video.frames[i];
        const uint64_t exp_px = (uint64_t)fr->height * (uint64_t)fr->width * 3ULL;
        if (fr->channels != 3 || fr->height != av_view.video.frames[0].height ||
            fr->width != av_view.video.frames[0].width || fr->pixel_count != exp_px ||
            !fr->pixels || !isfinite(av_view.video.timestamps_seconds.data[i]) ||
            fabs(av_view.video.timestamps_seconds.data[i] - (double)i / fps) > 1e-12) {
            fprintf(stderr, "Frame %" PRIu64 " metadata mismatch\n", i);
            goto done;
        }
        for (j = 0; j < fr->pixel_count; ++j) {
            if (!(fr->pixels[j] >= 0.0F && fr->pixels[j] <= 1.0F))
                goto done;
        }
        if (!write_regular_fd((int)v_fd, fr->pixels, (size_t)fr->pixel_count * sizeof(float)))
            goto done;
    }
    for (j = 0; j < av_view.audio.audio.sample_count; ++j) {
        if (!(av_view.audio.audio.samples[j] >= -1.0F && av_view.audio.audio.samples[j] <= 1.0F))
            goto done;
    }
    if (!write_regular_fd((int)a_fd, av_view.audio.audio.samples,
                          (size_t)av_view.audio.audio.sample_count * sizeof(float)))
        goto done;

    printf("{\"task\":\"%s\",\"frames\":%" PRIu64 ",\"height\":%" PRIu32 ",\"width\":%" PRIu32
           ",\"audio_samples\":%" PRIu64 ",\"sample_rate\":%" PRIu32 "}\n",
           task_name, av_view.video.frame_count, av_view.video.frames[0].height,
           av_view.video.frames[0].width, av_view.audio.audio.sample_count,
           av_view.audio.audio.sample_rate);
    rc = (fflush(stdout) == 0 && !ferror(stdout)) ? 0 : 1;

done:
    if (error && core) {
        const trtmc_string_view m = core->error_message(error);
        fprintf(stderr, "C SDK error %d: ", (int)core->error_code(error));
        fwrite(m.data, 1, (size_t)m.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(result);
        core->model_release(model);
    }
    free(img_bytes);
    return rc;
}

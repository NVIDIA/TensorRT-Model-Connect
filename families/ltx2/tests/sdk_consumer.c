/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>
#include <trtmc/video.h>

static trtmc_string_view sv(const char* text) {
    const trtmc_string_view value = {text, strlen(text)};
    return value;
}
static void check(trtmc_status status, const trtmc_core_api_v1* api, trtmc_error* error) {
    if (status != TRTMC_OK) {
        if (api && error) {
            const trtmc_string_view message = api->error_message(error);
            fprintf(stderr, "%.*s\n", (int)message.size, message.data);
            api->error_release(error);
        }
        exit(1);
    }
}
int main(int argc, char** argv) {
    if (argc < 3 || argc > 5)
        return 2;
    const trtmc_core_api_v1* api = NULL;
    check(trtmc_get_api(1, 0, &api), NULL, NULL);
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = sv(argv[2]);
    trtmc_model* model = NULL;
    trtmc_status status = api->model_load(sv(argv[1]), &options, &model, &error);
    check(status, api, error);
    const trtmc_api_header* header = NULL;
    status =
        api->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_AUDIO_VIDEO), 1, 0, &header, &error);
    check(status, api, error);
    const trtmc_text_to_audio_video_api_v1* task = (const trtmc_text_to_audio_video_api_v1*)header;
    const trtmc_text_to_audio_video_request_v1 request = {
        sv(argc >= 4 ? argv[3]
                     : "A red ball rolls across a wooden floor, making a soft rolling sound.")};
    trtmc_config_entry_v1 entry = {0};
    entry.name = sv("seed");
    entry.value.kind = TRTMC_CONFIG_I64;
    if (argc == 5) {
        char* end = NULL;
        entry.value.as.i64 = strtoll(argv[4], &end, 10);
        if (!end || end == argv[4] || *end || entry.value.as.i64 < 0 ||
            entry.value.as.i64 > 4294967295LL)
            return 2;
    } else {
        entry.value.as.i64 = 42;
    }
    const trtmc_config_view_v1 config = {&entry, 1};
    trtmc_result* result = NULL;
    status = task->run(model, &request, &config, &result, &error);
    check(status, api, error);
    trtmc_audio_video_result_view_v1 view = {0};
    status = task->result_view(result, &view, &error);
    check(status, api, error);
    if (!view.video.frame_count || view.video.timestamps_seconds.size != view.video.frame_count ||
        !view.audio.audio.sample_count || !view.audio.audio.has_sample_rate ||
        view.audio.audio.sample_rate != 24000 || view.audio.audio.channels != 2 ||
        view.audio_start_seconds != 0.0)
        return 1;
    for (uint64_t frame = 0; frame < view.video.frame_count; ++frame) {
        const trtmc_image_result_view_v1 image = view.video.frames[frame];
        if (!image.pixels || image.channels != 3 ||
            image.pixel_count != (uint64_t)image.width * image.height * 3 ||
            !isfinite(view.video.timestamps_seconds.data[frame]))
            return 1;
        for (uint64_t i = 0; i < image.pixel_count; ++i)
            if (!isfinite(image.pixels[i]) || image.pixels[i] < 0 || image.pixels[i] > 1)
                return 1;
    }
    for (uint64_t i = 0; i < view.audio.audio.sample_count; ++i)
        if (!isfinite(view.audio.audio.samples[i]))
            return 1;
    printf("LTX-2 C SDK: %llu video frames and %llu actual audio samples\n",
           (unsigned long long)view.video.frame_count,
           (unsigned long long)view.audio.audio.sample_count);
    api->result_release(result);
    api->model_release(model);
    return 0;
}

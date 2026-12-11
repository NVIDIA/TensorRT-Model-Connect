/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}
int verify_ltx_video_c(const char* bundle, const char* runtime, const char* prompt,
                       trtmc_f32_view latents, const trtmc_config_view_v1* config, unsigned frames,
                       unsigned h, unsigned w, double fps, const char* output) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_result* still = NULL;
    const trtmc_text_to_image_api_v1* image_task = NULL;
    trtmc_error* error = NULL;
    FILE* file = NULL;
    int ok = 0;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = text(runtime);
    if (core->model_load(text(bundle), &load, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, text(TRTMC_TASK_TEXT_TO_VIDEO), 1, 0, &header, &error) !=
            TRTMC_OK ||
        !header || header->major != 1 || header->minor != 0 ||
        header->byte_size < sizeof(trtmc_text_to_video_api_v1))
        goto done;
    const trtmc_text_to_video_api_v1* task = (const trtmc_text_to_video_api_v1*)header;
    const float short_replay = 0.0f;
    trtmc_text_to_video_request_v1 request = {text(prompt), {&short_replay, 1}};
    if (task->run(model, &request, config, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    request.initial_latents = latents;
    if (task->run(model, &request, config, &result, &error) != TRTMC_OK)
        goto done;
    if (frames == 1) {
        if (core->model_get_task_api(model, text(TRTMC_TASK_TEXT_TO_IMAGE), 1, 0, &header,
                                     &error) != TRTMC_OK ||
            !header || header->byte_size < sizeof(trtmc_text_to_image_api_v1))
            goto done;
        image_task = (const trtmc_text_to_image_api_v1*)header;
        const trtmc_text_to_image_request_v1 image_request = {text(prompt), latents};
        if (image_task->run(model, &image_request, config, &still, &error) != TRTMC_OK)
            goto done;
    }
    core->model_release(model);
    model = NULL;
    trtmc_video_result_view_v1 view = {0};
    if (task->result_view(result, &view, &error) != TRTMC_OK || view.frame_count != frames ||
        !view.frames || view.conditioned_prefix_frames || view.timestamps_seconds.size != frames ||
        !view.timestamps_seconds.data)
        goto done;
    file = fopen(output, "wb");
    if (!file)
        goto done;
    for (unsigned i = 0; i < frames; ++i) {
        const trtmc_image_result_view_v1* frame = &view.frames[i];
        const uint64_t n = (uint64_t)h * w * 3;
        if (frame->height != h || frame->width != w || frame->channels != 3 ||
            frame->pixel_count != n || !frame->pixels ||
            !isfinite(view.timestamps_seconds.data[i]) ||
            fabs(view.timestamps_seconds.data[i] - i / fps) > 1e-12)
            goto done;
        for (uint64_t j = 0; j < n; ++j)
            if (!(frame->pixels[j] >= 0 && frame->pixels[j] <= 1))
                goto done;
        if (fwrite(frame->pixels, sizeof(float), (size_t)n, file) != n)
            goto done;
    }
    if (still) {
        trtmc_image_result_view_v1 one = {0};
        if (image_task->result_view(still, &one, &error) != TRTMC_OK || !one.pixels ||
            one.width != w || one.height != h || one.channels != 3 ||
            one.pixel_count != view.frames[0].pixel_count ||
            memcmp(one.pixels, view.frames[0].pixels, one.pixel_count * sizeof(float)))
            goto done;
    }
    ok = 1;
done:
    if (error) {
        const trtmc_string_view why = core->error_message(error);
        if (why.data)
            fwrite(why.data, 1, why.size, stderr);
    }
    if (file && fclose(file))
        ok = 0;
    core->result_release(still);
    core->result_release(result);
    core->model_release(model);
    core->error_release(error);
    return ok;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_check.h"

#include <stdio.h>
#include <string.h>
#include <trtmc/trtmc.h>
static trtmc_string_view sv(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}
struct delivery {
    const float* samples;
    size_t size, offset;
    int ok;
};
static trtmc_status TRTMC_CALL check_chunk(void* ctx, const trtmc_audio_view_v1* chunk,
                                           trtmc_audio_chunk_reply_v1* reply) {
    (void)reply;
    struct delivery* d = ctx;
    if (!chunk || !chunk->samples || !chunk->sample_count || chunk->channels != 1 ||
        !chunk->has_sample_rate || chunk->sample_rate != 22050 ||
        chunk->sample_count > d->size - d->offset ||
        memcmp(d->samples + d->offset, chunk->samples, chunk->sample_count * sizeof(float))) {
        d->ok = 0;
        return TRTMC_END;
    }
    d->offset += chunk->sample_count;
    return TRTMC_OK;
}
int magpie_check_c(const char* path, const char* dir, const char* prompt, int64_t budget,
                   int64_t seed, int chunk_frames, const float* samples, size_t size) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* h = NULL;
    int ok = 0;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = sv(dir);
    trtmc_config_entry_v1 entries[] = {
        {sv("max_new_tokens"), {.kind = TRTMC_CONFIG_I64, .as.i64 = budget}},
        {sv("seed"), {.kind = TRTMC_CONFIG_I64, .as.i64 = seed}},
        {sv("chunk_frames"), {.kind = TRTMC_CONFIG_I64, .as.i64 = chunk_frames}}};
    trtmc_config_view_v1 cfg = {entries, chunk_frames ? 3 : 2};
    trtmc_text_to_speech_request_v1 req = {
        .text = sv(prompt), .has_language = 1, .language = sv("en")};
    if (core->model_load(sv(path), &load, &model, &error) != TRTMC_OK)
        goto done;
    if (chunk_frames) {
        if (core->model_get_task_api(model, sv(TRTMC_TASK_STREAMING_TEXT_TO_SPEECH), 1, 0, &h,
                                     &error) != TRTMC_OK ||
            !h || h->byte_size < sizeof(trtmc_streaming_text_to_speech_api_v1))
            goto done;
        const trtmc_streaming_text_to_speech_api_v1* task =
            (const trtmc_streaming_text_to_speech_api_v1*)h;
        struct delivery d = {samples, size, 0, 1};
        if (task->run(model, &req, &cfg, check_chunk, &d, &result, &error) != TRTMC_OK || !d.ok ||
            d.offset != size)
            goto done;
        core->model_release(model);
        model = NULL;
        trtmc_streaming_audio_summary_v1 summary = {0};
        ok = task->summary_view(result, &summary, &error) == TRTMC_OK &&
             summary.emitted_frame_count == size && summary.emitted_sample_count == size &&
             summary.channels == 1 && summary.sample_rate == 22050 &&
             summary.outcome == TRTMC_AUDIO_DELIVERY_COMPLETE;
    } else {
        if (core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_SPEECH), 1, 0, &h, &error) !=
                TRTMC_OK ||
            !h || h->byte_size < sizeof(trtmc_text_to_speech_api_v1))
            goto done;
        const trtmc_text_to_speech_api_v1* task = (const trtmc_text_to_speech_api_v1*)h;
        req.language = sv("fr");
        if (task->run(model, &req, &cfg, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
            goto done;
        core->error_release(error);
        error = NULL;
        req.language = sv("en");
        if (task->run(model, &req, &cfg, &result, &error) != TRTMC_OK)
            goto done;
        core->model_release(model);
        model = NULL;
        trtmc_audio_result_view_v1 v = {0};
        ok = task->result_view(result, &v, &error) == TRTMC_OK && v.audio.has_sample_rate &&
             v.audio.sample_rate == 22050 && v.audio.channels == 1 &&
             v.audio.sample_count == size && v.audio.samples &&
             !memcmp(v.audio.samples, samples, size * sizeof(float));
    }
done:
    if (error) {
        trtmc_string_view msg = core->error_message(error);
        if (msg.size)
            fwrite(msg.data, 1, msg.size, stderr);
        fputc('\n', stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return ok;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Public C SDK consumer for the canary family.
 * Exercises speech_transcription, speech_translation, batch_speech_transcription,
 * and batch_speech_translation, including config validation and result lifetime.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/audio.h>
#include <trtmc/trtmc.h>

static void check(trtmc_status status, const trtmc_core_api_v1* api, trtmc_error** err,
                  const char* label) {
    if (status != TRTMC_OK) {
        if (api && *err) {
            trtmc_string_view msg = api->error_message(*err);
            fprintf(stderr, "%s failed: %.*s\n", label, (int)msg.size, msg.data ? msg.data : "");
        } else {
            fprintf(stderr, "%s failed\n", label);
        }
        if (api && *err)
            api->error_release(*err);
        exit(1);
    }
}

static trtmc_string_view sv(const char* s) {
    trtmc_string_view v;
    v.data = s;
    v.size = strlen(s);
    return v;
}

static float* load_wav_pcm(const char* path, uint64_t* out_frames, uint32_t* out_rate,
                           uint32_t* out_channels) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open wav: %s\n", path);
        exit(1);
    }
    uint8_t header[44];
    if (fread(header, 1, 44, f) != 44 || memcmp(header, "RIFF", 4) != 0) {
        fprintf(stderr, "invalid wav header: %s\n", path);
        fclose(f);
        exit(1);
    }
    uint16_t channels = (uint16_t)(header[22] | (header[23] << 8));
    uint32_t sample_rate =
        (uint32_t)(header[24] | (header[25] << 8) | (header[26] << 16) | (header[27] << 24));
    uint32_t data_bytes =
        (uint32_t)(header[40] | (header[41] << 8) | (header[42] << 16) | (header[43] << 24));
    uint64_t total_samples = data_bytes / sizeof(int16_t);
    int16_t* raw = (int16_t*)malloc(data_bytes);
    float* pcm = (float*)malloc(total_samples * sizeof(float));
    if (!raw || !pcm || fread(raw, 1, data_bytes, f) != data_bytes) {
        fprintf(stderr, "failed reading wav samples\n");
        free(raw);
        free(pcm);
        fclose(f);
        exit(1);
    }
    fclose(f);
    for (uint64_t i = 0; i < total_samples; ++i)
        pcm[i] = (float)raw[i] / 32768.0f;
    free(raw);
    *out_frames = total_samples / channels;
    *out_rate = sample_rate;
    *out_channels = channels;
    return pcm;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <bundle_path> <runtime_root> <wav_path>\n", argv[0]);
        return 1;
    }
    uint64_t frames = 0;
    uint32_t sample_rate = 16000;
    uint32_t channels = 1;
    float* pcm = load_wav_pcm(argv[3], &frames, &sample_rate, &channels);

    const trtmc_core_api_v1* api = NULL;
    trtmc_error* err = NULL;
    check(trtmc_get_api(1, 0, &api), NULL, &err, "trtmc_get_api");

    trtmc_load_options_v1 opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = sizeof(opts);
    opts.runtime_root = sv(argv[2]);

    trtmc_model* model = NULL;
    check(api->model_load(sv(argv[1]), &opts, &model, &err), api, &err, "model_load");

    const trtmc_api_header* h_tr = NULL;
    const trtmc_api_header* h_tl = NULL;
    const trtmc_api_header* h_btr = NULL;
    const trtmc_api_header* h_btl = NULL;
    check(api->model_get_task_api(model, sv(TRTMC_TASK_SPEECH_TRANSCRIPTION), 1, 0, &h_tr, &err),
          api, &err, "get speech_transcription");
    check(api->model_get_task_api(model, sv(TRTMC_TASK_SPEECH_TRANSLATION), 1, 0, &h_tl, &err), api,
          &err, "get speech_translation");
    check(api->model_get_task_api(model, sv(TRTMC_TASK_BATCH_SPEECH_TRANSCRIPTION), 1, 0, &h_btr,
                                  &err),
          api, &err, "get batch_speech_transcription");
    check(
        api->model_get_task_api(model, sv(TRTMC_TASK_BATCH_SPEECH_TRANSLATION), 1, 0, &h_btl, &err),
        api, &err, "get batch_speech_translation");

    const trtmc_speech_transcription_api_v1* t_tr = (const trtmc_speech_transcription_api_v1*)h_tr;
    const trtmc_speech_translation_api_v1* t_tl = (const trtmc_speech_translation_api_v1*)h_tl;
    const trtmc_batch_speech_transcription_api_v1* t_btr =
        (const trtmc_batch_speech_transcription_api_v1*)h_btr;
    const trtmc_batch_speech_translation_api_v1* t_btl =
        (const trtmc_batch_speech_translation_api_v1*)h_btl;

    trtmc_audio_view_v1 audio;
    memset(&audio, 0, sizeof(audio));
    audio.samples = pcm;
    audio.sample_count = frames * channels;
    audio.channels = channels;
    audio.has_sample_rate = 1;
    audio.sample_rate = sample_rate;

    trtmc_config_entry_v1 item_entry;
    memset(&item_entry, 0, sizeof(item_entry));
    item_entry.name = sv("max_output_tokens");
    item_entry.value.kind = TRTMC_CONFIG_I64;
    item_entry.value.as.i64 = 64;
    trtmc_config_view_v1 cfg = {&item_entry, 1};

    /* 1. speech_transcription + read before and after model_release */
    trtmc_speech_transcription_request_v1 req_tr;
    memset(&req_tr, 0, sizeof(req_tr));
    req_tr.audio = audio;
    req_tr.has_source_language = 1;
    req_tr.source_language = sv("en");
    trtmc_result* res_tr = NULL;
    check(t_tr->run(model, &req_tr, &cfg, &res_tr, &err), api, &err, "speech_transcription");
    trtmc_text_result_view_v1 view_before;
    memset(&view_before, 0, sizeof(view_before));
    check(t_tr->result_view(res_tr, &view_before, &err), api, &err, "result_view before");
    if (view_before.text.size == 0) {
        fprintf(stderr, "expected non-empty transcription\n");
        return 1;
    }

    /* 2. speech_translation */
    trtmc_speech_translation_request_v1 req_tl;
    memset(&req_tl, 0, sizeof(req_tl));
    req_tl.audio = audio;
    req_tl.has_source_language = 1;
    req_tl.source_language = sv("en");
    req_tl.has_target_language = 1;
    req_tl.target_language = sv("es");
    trtmc_result* res_tl = NULL;
    check(t_tl->run(model, &req_tl, &cfg, &res_tl, &err), api, &err, "speech_translation");

    /* 3. batch_speech_transcription with non-empty item config */
    trtmc_batch_speech_transcription_item_v1 btr_item = {req_tr, cfg};
    trtmc_batch_speech_transcription_request_v1 btr_req = {&btr_item, 1};
    trtmc_result* res_btr = NULL;
    check(t_btr->run_batch(model, &btr_req, &res_btr, &err), api, &err,
          "batch_speech_transcription");

    /* 4. batch_speech_translation with non-empty item config */
    trtmc_batch_speech_translation_item_v1 btl_item = {req_tl, cfg};
    trtmc_batch_speech_translation_request_v1 btl_req = {&btl_item, 1};
    trtmc_result* res_btl = NULL;
    check(t_btl->run_batch(model, &btl_req, &res_btl, &err), api, &err, "batch_speech_translation");

    /* 5. Negative tests: unknown config, mistyped config, empty audio */
    trtmc_config_entry_v1 bad_key = item_entry;
    bad_key.name = sv("unknown_key");
    trtmc_config_view_v1 bad_cfg = {&bad_key, 1};
    trtmc_batch_speech_transcription_item_v1 bad_btr_item = {req_tr, bad_cfg};
    trtmc_batch_speech_transcription_request_v1 bad_btr_req = {&bad_btr_item, 1};
    trtmc_result* dummy = NULL;
    if (t_btr->run_batch(model, &bad_btr_req, &dummy, &err) == TRTMC_OK) {
        fprintf(stderr, "expected unknown batch item config to fail\n");
        return 1;
    }
    if (err) {
        api->error_release(err);
        err = NULL;
    }

    trtmc_config_entry_v1 mistyped = item_entry;
    mistyped.value.kind = TRTMC_CONFIG_BOOL;
    mistyped.value.as.boolean = 1;
    trtmc_config_view_v1 mis_cfg = {&mistyped, 1};
    trtmc_batch_speech_transcription_item_v1 mis_item = {req_tr, mis_cfg};
    trtmc_batch_speech_transcription_request_v1 mis_req = {&mis_item, 1};
    if (t_btr->run_batch(model, &mis_req, &dummy, &err) == TRTMC_OK) {
        fprintf(stderr, "expected mistyped batch item config to fail\n");
        return 1;
    }
    if (err) {
        api->error_release(err);
        err = NULL;
    }

    trtmc_speech_transcription_request_v1 empty_req = req_tr;
    empty_req.audio.samples = NULL;
    empty_req.audio.sample_count = 0;
    if (t_tr->run(model, &empty_req, NULL, &dummy, &err) == TRTMC_OK) {
        fprintf(stderr, "expected empty audio to fail\n");
        return 1;
    }
    if (err) {
        api->error_release(err);
        err = NULL;
    }

    /* Release model before reading result_view after release */
    api->model_release(model);
    trtmc_text_result_view_v1 view_after;
    memset(&view_after, 0, sizeof(view_after));
    check(t_tr->result_view(res_tr, &view_after, &err), api, &err, "result_view after");
    if (view_after.text.size == 0) {
        fprintf(stderr, "expected non-empty result after model release\n");
        return 1;
    }

    api->result_release(res_tr);
    api->result_release(res_tl);
    api->result_release(res_btr);
    api->result_release(res_btl);
    free(pcm);
    return 0;
}

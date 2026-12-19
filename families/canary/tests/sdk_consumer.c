/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Public C SDK consumer for the canary family.
 * Exercises speech_transcription, speech_translation, batch_speech_transcription,
 * and batch_speech_translation, including config validation and result lifetime.
 */

#include "pcm16_wav.h"

#include <errno.h>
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

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s BUNDLE RUNTIME_ROOT PCM16_WAV MAX_OUTPUT_TOKENS\n", argv[0]);
        return 1;
    }
    char* end;
    errno = 0;
    long limit = strtol(argv[4], &end, 10);
    if (errno || end == argv[4] || *end || limit < 1 || limit > INT32_MAX)
        return 1;
    size_t sample_count = 0;
    uint32_t sample_rate = 0, channels = 0;
    float* pcm = read_canary_pcm16(argv[3], &sample_count, &sample_rate, &channels);
    if (!pcm) {
        fprintf(stderr, "invalid PCM16 WAV fixture\n");
        return 1;
    }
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
    audio.sample_count = sample_count;
    audio.channels = channels;
    audio.has_sample_rate = 1;
    audio.sample_rate = sample_rate;

    trtmc_config_entry_v1 item_entry;
    memset(&item_entry, 0, sizeof(item_entry));
    item_entry.name = sv("max_output_tokens");
    item_entry.value.kind = TRTMC_CONFIG_I64;
    item_entry.value.as.i64 = limit;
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

    const trtmc_api_header* h_mixed = NULL;
    check(api->model_get_task_api(model, sv(TRTMC_TASK_MIXED_BATCH_SPEECH_TO_TEXT), 1, 0, &h_mixed,
                                  &err),
          api, &err, "get mixed speech batch");
    if (!h_mixed || h_mixed->major != 1 || h_mixed->minor != 0 ||
        h_mixed->byte_size < sizeof(trtmc_mixed_batch_speech_to_text_api_v1))
        return 1;
    const trtmc_mixed_batch_speech_to_text_api_v1* t_mixed =
        (const trtmc_mixed_batch_speech_to_text_api_v1*)h_mixed;
    const trtmc_mixed_batch_speech_to_text_item_v1 mixed_items[] = {
        {.kind = TRTMC_SPEECH_TEXT_TRANSLATION, .input.translation = req_tl, .config = cfg},
        {.kind = TRTMC_SPEECH_TEXT_TRANSCRIPTION, .input.transcription = req_tr, .config = cfg},
    };
    const trtmc_mixed_batch_speech_to_text_request_v1 mixed = {mixed_items, 2};
    trtmc_result* res_mixed = NULL;
    check(t_mixed->run_batch(model, &mixed, &res_mixed, &err), api, &err, "mixed speech batch");
    uint64_t mixed_count = 0;
    check(t_mixed->result_count(res_mixed, &mixed_count, &err), api, &err, "mixed result count");
    if (mixed_count != 2)
        return 1;
    trtmc_text_result_view_v1 single_translation, mixed_translation, mixed_transcription;
    check(t_tl->result_view(res_tl, &single_translation, &err), api, &err,
          "single translation view");
    check(t_mixed->result_item_view(res_mixed, 0, &mixed_translation, &err), api, &err,
          "mixed translation view");
    check(t_mixed->result_item_view(res_mixed, 1, &mixed_transcription, &err), api, &err,
          "mixed transcription view");
    if (single_translation.text.size != mixed_translation.text.size ||
        view_before.text.size != mixed_transcription.text.size ||
        memcmp(single_translation.text.data, mixed_translation.text.data,
               single_translation.text.size) ||
        memcmp(view_before.text.data, mixed_transcription.text.data, view_before.text.size))
        return 1;
    api->result_release(res_mixed);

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

    fwrite(view_after.text.data, 1, (size_t)view_after.text.size, stdout);
    api->result_release(res_tr);
    api->result_release(res_tl);
    api->result_release(res_btr);
    api->result_release(res_btl);
    free(pcm);
    return 0;
}

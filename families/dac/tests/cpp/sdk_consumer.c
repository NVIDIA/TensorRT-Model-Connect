/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <string.h>
#include <trtmc/audio.h>

static trtmc_string_view str(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int check_dac_c(const char* bundle, const char* root, const struct DacSample* samples, size_t count,
                trtmc_string_view expected_id) {
    const trtmc_core_api_v1* api = NULL;
    if (!count || trtmc_get_api(1, 0, &api) != TRTMC_OK || !api ||
        api->header.byte_size < sizeof(*api))
        return 0;
    trtmc_model* encoder = NULL;
    trtmc_model* decoder = NULL;
    trtmc_error* error = NULL;
    trtmc_result *encoded = NULL, *audio = NULL;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = str(root);
    const trtmc_api_header *et = NULL, *dt = NULL;
    int ok = 0;
    if (api->model_load(str(bundle), &load, &encoder, &error) != TRTMC_OK ||
        api->model_load(str(bundle), &load, &decoder, &error) != TRTMC_OK ||
        api->model_get_task_api(encoder, str(TRTMC_TASK_AUDIO_TO_CODEC_TOKENS), 1, 0, &et,
                                &error) != TRTMC_OK ||
        api->model_get_task_api(decoder, str(TRTMC_TASK_CODEC_TOKENS_TO_AUDIO), 1, 0, &dt,
                                &error) != TRTMC_OK ||
        !et || et->major != 1 || et->minor != 0 ||
        et->byte_size < sizeof(trtmc_audio_to_codec_tokens_api_v1) || !dt || dt->major != 1 ||
        dt->minor != 0 || dt->byte_size < sizeof(trtmc_codec_tokens_to_audio_api_v1))
        goto done;
    const trtmc_audio_to_codec_tokens_api_v1* encode = (const void*)et;
    const trtmc_codec_tokens_to_audio_api_v1* decode = (const void*)dt;
    for (size_t i = 0; i < count; ++i) {
        const struct DacSample* sample = &samples[i];
        const trtmc_audio_to_codec_tokens_request_v1 input = {
            {sample->input.data, sample->input.size, 1, 44100, 1}};
        if (encode->run(encoder, &input, NULL, &encoded, &error) != TRTMC_OK)
            goto done;
        if (i + 1 == count) {
            api->model_release(encoder);
            encoder = NULL;
        }
        trtmc_codec_tokens_to_audio_request_v1 codes = {0};
        if (encode->result_view(encoded, &codes.packet, &error) != TRTMC_OK ||
            codes.packet.codec_id.size != expected_id.size || !codes.packet.codec_id.data ||
            memcmp(codes.packet.codec_id.data, expected_id.data, expected_id.size) ||
            codes.packet.audio_frames != sample->input.size || codes.packet.codes.codebooks != 9 ||
            codes.packet.codes.frames != (sample->input.size + 511) / 512 ||
            codes.packet.sample_rate != 44100 || codes.packet.channels != 1 ||
            codes.packet.codes.tokens.size != sample->expected_codes.size ||
            !codes.packet.codes.tokens.data ||
            memcmp(codes.packet.codes.tokens.data, sample->expected_codes.data,
                   sample->expected_codes.size * sizeof(int32_t)))
            goto done;
        if (i == 0) {
            trtmc_codec_tokens_to_audio_request_v1 bad = codes;
            bad.packet.audio_frames = 0;
            if (decode->run(decoder, &bad, NULL, &audio, &error) != TRTMC_INVALID_ARGUMENT || audio)
                goto done;
            api->error_release(error);
            error = NULL;
        }
        if (decode->run(decoder, &codes, NULL, &audio, &error) != TRTMC_OK)
            goto done;
        api->result_release(encoded);
        encoded = NULL;
        if (i + 1 == count) {
            api->model_release(decoder);
            decoder = NULL;
        }
        trtmc_audio_result_view_v1 out = {0};
        if (decode->result_view(audio, &out, &error) != TRTMC_OK || !out.audio.has_sample_rate ||
            out.audio.sample_rate != 44100 || out.audio.channels != 1 ||
            out.audio.sample_count != sample->expected_pcm.size || !out.audio.samples ||
            memcmp(out.audio.samples, sample->expected_pcm.data,
                   sample->expected_pcm.size * sizeof(float)))
            goto done;
        api->result_release(audio);
        audio = NULL;
    }
    ok = 1;
done:
    api->result_release(encoded);
    api->result_release(audio);
    api->model_release(encoder);
    api->model_release(decoder);
    api->error_release(error);
    return ok;
}

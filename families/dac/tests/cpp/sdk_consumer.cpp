/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <algorithm>
#include <fstream>
#include <trtmc/trtmc.hpp>

std::string check_dac_sdk(const char* path, const char* root, const nlohmann::json& requests,
                          const nlohmann::json& expected) {
    trtmc::LoadOptions load;
    load.runtime_root = root;
    auto model = trtmc::Model::load(path, load);
    const auto encoder = model.task<trtmc::AudioToCodecTokens>();
    const auto decoder = model.task<trtmc::CodecTokensToAudio>();
    const auto id = expected.at(0).at("codec_id").get<std::string>();
    std::vector<std::vector<float>> inputs(requests.size()), waveforms(requests.size());
    std::vector<std::vector<int32_t>> codes(requests.size());
    std::vector<DacSample> cases;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& sample = requests.at(i);
        const auto count = sample.at("samples").get<int>();
        if (count < 1 || count > 65536)
            throw std::runtime_error("invalid fixture PCM length");
        auto& input = inputs[i];
        input.resize(count);
        std::ifstream file(sample.at("file").get<std::string>(), std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(input.data()), count * sizeof(float)))
            throw std::runtime_error("cannot read fixture PCM");
        const auto result =
            encoder.run({{{input.data(), input.size()}, 44100, 1}}, {{"num_codebooks", 9}});
        auto packet = result.packet();
        codes[i] = expected.at(i).at("codes").get<std::vector<int32_t>>();
        if (packet.codec_id != id || packet.audio_frames != input.size() ||
            packet.sample_rate != 44100 || packet.channels != 1 || packet.codes.codebooks != 9 ||
            packet.codes.frames != (input.size() + 511) / 512 ||
            !std::equal(codes[i].begin(), codes[i].end(), packet.codes.tokens.begin(),
                        packet.codes.tokens.end()))
            throw std::runtime_error("C++ codec packet differs from the native encoder");
        if (i == 0) {
            auto bad = packet;
            bad.codec_id = "unrelated-codec";
            try {
                (void)decoder.run({bad});
                throw std::runtime_error("C++ decoder accepted an unrelated codec ID");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
            }
        }
        const auto decoded = decoder.run({packet});
        waveforms[i] = expected.at(i).at("pcm").get<std::vector<float>>();
        if (decoded.frame_count() != input.size() || decoded.sample_rate() != 44100 ||
            decoded.channels() != 1 ||
            !std::equal(waveforms[i].begin(), waveforms[i].end(), decoded.samples().begin(),
                        decoded.samples().end()))
            throw std::runtime_error("C++ decoding differs from the native waveform");
        cases.push_back({{input.data(), input.size()},
                         {waveforms[i].data(), waveforms[i].size()},
                         {codes[i].data(), codes[i].size()}});
    }
    if (!check_dac_c(path, root, cases.data(), cases.size(), {id.data(), id.size()}))
        throw std::runtime_error("C11 codec packet, waveform or result lifetime differs");
    return std::string(decoder.kTask);
}

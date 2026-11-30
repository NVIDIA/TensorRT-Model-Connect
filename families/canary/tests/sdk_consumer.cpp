/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Public C++ SDK consumer for the canary family.
 * Exercises all 4 semantic Tasks, config validation, and result lifetime.
 */

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/audio.hpp>
#include <trtmc/trtmc.hpp>
#include <vector>

namespace {

struct WavData {
    std::vector<float> pcm;
    std::uint32_t sample_rate{16000};
    std::uint32_t channels{1};
};

WavData load_wav(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open wav: " + path);
    uint8_t hdr[44]{};
    file.read(reinterpret_cast<char*>(hdr), 44);
    if (!file || std::memcmp(hdr, "RIFF", 4) != 0)
        throw std::runtime_error("invalid wav: " + path);
    WavData out;
    out.channels = static_cast<uint32_t>(hdr[22] | (hdr[23] << 8));
    out.sample_rate =
        static_cast<uint32_t>(hdr[24] | (hdr[25] << 8) | (hdr[26] << 16) | (hdr[27] << 24));
    const uint32_t data_bytes =
        static_cast<uint32_t>(hdr[40] | (hdr[41] << 8) | (hdr[42] << 16) | (hdr[43] << 24));
    std::vector<int16_t> raw(data_bytes / sizeof(int16_t));
    file.read(reinterpret_cast<char*>(raw.data()), data_bytes);
    out.pcm.resize(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i)
        out.pcm[i] = static_cast<float>(raw[i]) / 32768.0F;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <bundle_path> <runtime_root> <wav_path>\n";
        return 1;
    }
    try {
        const auto wav = load_wav(argv[3]);
        trtmc::SpeechTranscriptionRequest req_tr;
        req_tr.audio.samples = {wav.pcm.data(), wav.pcm.size()};
        req_tr.audio.sample_rate = wav.sample_rate;
        req_tr.audio.channels = wav.channels;
        req_tr.source_language = "en";

        auto res_tr = [&] {
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);

            auto t_tr = model.task<trtmc::SpeechTranscription>();
            auto t_tl = model.task<trtmc::SpeechTranslation>();
            auto t_btr = model.task<trtmc::BatchSpeechTranscription>();
            auto t_btl = model.task<trtmc::BatchSpeechTranslation>();

            trtmc::Config cfg;
            cfg.add("max_output_tokens", std::int64_t{64});

            auto res = t_tr.run(req_tr, cfg);
            if (res.text().empty())
                throw std::runtime_error("empty transcription result before model release");

            trtmc::SpeechTranslationRequest req_tl;
            req_tl.audio = req_tr.audio;
            req_tl.source_language = "en";
            req_tl.target_language = "es";
            auto res_tl = t_tl.run(req_tl, cfg);
            if (res_tl.text().empty())
                throw std::runtime_error("empty translation result");

            trtmc::BatchSpeechTranscriptionRequest btr_req;
            btr_req.items.push_back({req_tr, cfg});
            auto res_btr = t_btr.run(btr_req);

            trtmc::BatchSpeechTranslationRequest btl_req;
            btl_req.items.push_back({req_tl, cfg});
            auto res_btl = t_btl.run(btl_req);
            if (res_btr.size() != 1 || res_btl.size() != 1)
                throw std::runtime_error("unexpected batch result count");

            trtmc::Config bad_cfg;
            bad_cfg.add("unknown_key", std::int64_t{1});
            bool threw = false;
            try {
                trtmc::BatchSpeechTranscriptionRequest bad_btr_req;
                bad_btr_req.items.push_back({req_tr, bad_cfg});
                t_btr.run(bad_btr_req);
            } catch (const std::exception&) {
                threw = true;
            }
            if (!threw)
                throw std::runtime_error("expected unknown batch item config to fail");

            trtmc::Config mistyped_cfg;
            mistyped_cfg.add("max_output_tokens", true);
            threw = false;
            try {
                trtmc::BatchSpeechTranscriptionRequest mis_btr_req;
                mis_btr_req.items.push_back({req_tr, mistyped_cfg});
                t_btr.run(mis_btr_req);
            } catch (const std::exception&) {
                threw = true;
            }
            if (!threw)
                throw std::runtime_error("expected mistyped batch item config to fail");

            trtmc::SpeechTranscriptionRequest empty_req = req_tr;
            empty_req.audio.samples = {};
            threw = false;
            try {
                t_tr.run(empty_req);
            } catch (const std::exception&) {
                threw = true;
            }
            if (!threw)
                throw std::runtime_error("expected empty audio to fail");
            return res;
        }();
        // Model is released now; verify result remains valid and non-empty.
        if (res_tr.text().empty())
            throw std::runtime_error("empty transcription result after model release");
    } catch (const std::exception& ex) {
        std::cerr << "canary C++ SDK consumer error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}

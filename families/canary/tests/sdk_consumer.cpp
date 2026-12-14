/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Public C++ SDK consumer for the canary family.
 * Exercises all 4 semantic Tasks, config validation, and result lifetime.
 */

#include "pcm16_wav.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <trtmc/audio.hpp>
#include <trtmc/trtmc.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: test_canary_sdk_cpp BUNDLE RUNTIME_ROOT PCM16_WAV MAX_OUTPUT_TOKENS\n";
        return 1;
    }
    try {
        size_t count = 0;
        uint32_t sample_rate = 0, channels = 0;
        std::unique_ptr<float, decltype(&std::free)> pcm(
            read_canary_pcm16(argv[3], &count, &sample_rate, &channels), &std::free);
        if (!pcm)
            throw std::runtime_error("invalid PCM16 WAV fixture");
        std::size_t pos = 0;
        const auto limit = std::stoll(argv[4], &pos);
        if (pos != std::strlen(argv[4]) || limit < 1 || limit > INT32_MAX)
            throw std::invalid_argument("invalid max_output_tokens");
        trtmc::SpeechTranscriptionRequest req_tr;
        req_tr.audio.samples = {pcm.get(), count};
        req_tr.audio.sample_rate = sample_rate;
        req_tr.audio.channels = channels;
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
            cfg.add("max_output_tokens", static_cast<std::int64_t>(limit));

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

            auto mixed = model.task<trtmc::MixedBatchSpeechToText>();
            trtmc::MixedBatchSpeechToTextRequest request{{{req_tl, cfg}, {req_tr, cfg}}};
            const auto mixed_result = mixed.run(request);
            if (mixed_result.size() != 2 || mixed_result[0].text != res_tl.text() ||
                mixed_result[1].text != res.text())
                throw std::runtime_error("mixed batch must return translation then transcription");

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
        std::cout << res_tr.text();
    } catch (const std::exception& ex) {
        std::cerr << "canary C++ SDK consumer error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/audio.hpp>
#include <trtmc/trtmc.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToAudio>();
        const auto run = [&](const trtmc::Config& config) {
            auto result = task.run({"Energetic rock music with electric guitar."}, config);
            if (result.sample_rate() != 32000 || result.channels() != 1 || result.samples().empty())
                throw std::runtime_error("wrong native audio format");
            std::vector<float> pcm(result.samples().begin(), result.samples().end());
            if (!std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("non-finite native audio");
            return pcm;
        };
        trtmc::Config sampled{{"seed", std::int64_t{42}}};
        const auto first = run(sampled);

        const auto expect_reject = [&](const trtmc::Config& bad_cfg, trtmc_status expected_code,
                                       const char* label) {
            bool rejected = false;
            try {
                (void)run(bad_cfg);
            } catch (const trtmc::Error& err) {
                if (err.code() != expected_code)
                    throw std::runtime_error(std::string("unexpected error status for ") + label +
                                             ": got " + std::to_string(err.code()) + ", expected " +
                                             std::to_string(expected_code));
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error(std::string("invalid config was accepted: ") + label);
        };
        expect_reject(trtmc::Config{{"temperature", 0.0}}, TRTMC_INVALID_CONFIG, "temperature=0");
        expect_reject(trtmc::Config{{"top_k", std::int64_t{-1}}}, TRTMC_INVALID_CONFIG, "top_k=-1");
        expect_reject(trtmc::Config{{"top_k", std::int64_t{2049}}}, TRTMC_INVALID_CONFIG,
                      "top_k=2049");
        expect_reject(trtmc::Config{{"guidance_scale", 0.5}}, TRTMC_INVALID_CONFIG,
                      "guidance_scale=0.5");

        if (first != run(sampled))
            throw std::runtime_error("request reset or seeded sampling reproducibility failed");
        if (first == run(trtmc::Config{{"seed", std::int64_t{43}}}))
            throw std::runtime_error("sampling seed did not affect the audio");

        // top_k=0 must match explicit full-vocabulary top_k=2048 and diverge from top_k=50
        // under flat high-temperature sampling.
        const auto full_from_zero = run(trtmc::Config{
            {"seed", std::int64_t{42}}, {"top_k", std::int64_t{0}}, {"temperature", 5.0}});
        const auto full_explicit = run(trtmc::Config{
            {"seed", std::int64_t{42}}, {"top_k", std::int64_t{2048}}, {"temperature", 5.0}});
        const auto top50_high_temp = run(trtmc::Config{
            {"seed", std::int64_t{42}}, {"top_k", std::int64_t{50}}, {"temperature", 5.0}});
        if (full_from_zero != full_explicit)
            throw std::runtime_error("top_k=0 did not match explicit top_k=2048");
        if (full_from_zero == top50_high_temp)
            throw std::runtime_error("top_k=0 matched top_k=50 instead of full vocabulary");

        bool rejected = false;
        try {
            (void)task.run({std::string(10000, 'a')}, sampled);
        } catch (const trtmc::Error& err) {
            if (err.code() != TRTMC_INVALID_ARGUMENT)
                throw std::runtime_error("oversized prompt returned wrong status: " +
                                         std::to_string(err.code()));
            rejected = true;
        }
        if (!rejected || first != run(sampled))
            throw std::runtime_error("prompt bounds or recovery after invalid prompt failed");

        std::cout << "MusicGen Melody public SDK: sampling, top_k=0==2048, repeated calls, "
                     "typed error codes, and recovery passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

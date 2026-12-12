/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

void check_dia_sdk(const char* path, const char* root, const nlohmann::json& requests,
                   const nlohmann::json& native, const char* output_dir) {
    std::vector<std::vector<float>> expected(requests.size());
    std::vector<DiaSample> cases;
    cases.reserve(requests.size());
    trtmc::LoadOptions options;
    options.runtime_root = root;
    {
        auto model = trtmc::Model::load(path, options);
        const auto task = model.task<trtmc::TextToSpeech>();
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto& q = requests.at(i);
            const auto& text = q.at("prompt").get_ref<const std::string&>();
            const auto budget = q.at("max_new_tokens").get<int32_t>();
            const auto seed = q.at("seed").get<int32_t>();
            const auto& ref = native.at(i);
            const int count = ref.at("samples").get<int>();
            if (count < 1 || count > 128 * 512)
                throw std::runtime_error("invalid Dia reference waveform length");
            auto& pcm = expected[i];
            pcm.resize(static_cast<std::size_t>(count));
            std::ifstream file(std::filesystem::path(output_dir) /
                                   ref.at("file").get<std::string>(),
                               std::ios::binary);
            if (!file.read(reinterpret_cast<char*>(pcm.data()), count * sizeof(float)) ||
                file.peek() != EOF)
                throw std::runtime_error("invalid Dia PCM fixture");
            const trtmc::Config config{{"max_new_tokens", static_cast<int64_t>(budget)},
                                       {"seed", static_cast<int64_t>(seed)}};
            if (i == 0) {
                try {
                    (void)task.run({text, "fr"}, config);
                    throw std::runtime_error("Dia accepted an unsupported language");
                } catch (const trtmc::Error& error) {
                    if (error.code() != TRTMC_INVALID_ARGUMENT)
                        throw;
                }
            }
            const auto speech = task.run({text, "en"}, config);
            if (speech.sample_rate() != 44100 || speech.channels() != 1 ||
                speech.frame_count() != pcm.size() ||
                !std::equal(pcm.begin(), pcm.end(), speech.samples().begin(),
                            speech.samples().end()))
                throw std::runtime_error("Dia C++ speech differs from native generation");
            cases.push_back({{text.data(), text.size()}, budget, seed, {pcm.data(), pcm.size()}});
        }
    }
    if (!check_dia_c(path, root, cases.data(), cases.size()))
        throw std::runtime_error(
            "Dia C11 waveform or result ownership differs from native generation");
}

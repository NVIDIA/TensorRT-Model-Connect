/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Family-owned native CLI command: `trtmc audioflamingo3 run BUNDLE --audio CLIP.wav --prompt
// TEXT`. It reads the WAV file and calls the public audio_text_to_text Task; the Task validates the
// audio and the options.

#include "trtmc/internal/cli.h"

#include "families/audioflamingo3/runtime/wav.h"

#include <cstdint>
#include <exception>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <trtmc/language.hpp>
#include <vector>

namespace {

using Json = nlohmann::json;

std::string run(const Json& values, const char* default_runtime_root) {
    const auto audio = trtmc::audioflamingo3::read_wav(values.at("audio").get<std::string>());
    trtmc::LoadOptions options;
    if (values.contains("runtime_root") && !values.at("runtime_root").is_null())
        options.runtime_root = values.at("runtime_root").get<std::string>();
    else if (default_runtime_root != nullptr)
        options.runtime_root = default_runtime_root;
    auto model = trtmc::Model::load(values.at("bundle").get<std::string>(), options);
    const auto task = model.task<trtmc::AudioTextToText>();

    trtmc::AudioTextToTextRequest request;
    if (values.contains("system") && !values.at("system").is_null())
        request.messages.push_back({trtmc::MessageRole::System,
                                    {trtmc::TextPart{values.at("system").get<std::string>()}}});
    trtmc::AudioView view{
        {audio.samples.data(), audio.samples.size()}, audio.sample_rate, audio.channels};
    request.messages.push_back({trtmc::MessageRole::User,
                                {trtmc::TextPart{values.at("prompt").get<std::string>()}, view}});

    trtmc::Config config;
    for (const auto* name : {"max_new_tokens", "top_k", "seed"})
        if (values.contains(name) && !values.at(name).is_null())
            config.add(name, values.at(name).get<std::int64_t>());
    for (const auto* name : {"temperature", "top_p"})
        if (values.contains(name) && !values.at(name).is_null())
            config.add(name, values.at(name).get<double>());

    const auto result = task.run(request, config);
    const auto ids = result.token_ids();
    Json output{{"task", "audio_text_to_text"},
                {"text", std::string(result.text())},
                {"token_ids", std::vector<std::int32_t>(ids.data(), ids.data() + ids.size())},
                {"setup_ms", result.setup_ms()},
                {"prefill_ms", result.prefill_ms()},
                {"decode_ms", result.decode_ms()}};
    return output.dump() + '\n';
}

} // namespace

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    try {
        if (std::string(handler) != "run")
            throw std::invalid_argument("unknown audioflamingo3 command");
        const auto response = run(Json::parse(values_json), default_runtime_root);
        output(context, response.data(), response.size());
        return 0;
    } catch (const std::exception& exception) {
        const auto message = std::string("Error: ") + exception.what() + '\n';
        error(context, message.data(), message.size());
        return 1;
    }
}

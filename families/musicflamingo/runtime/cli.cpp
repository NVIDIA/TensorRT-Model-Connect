/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/cli.h"

#include "families/musicflamingo/runtime/wav.h"
#include "trtmc/control.hpp"
#include "trtmc/core.hpp"
#include "trtmc/language.hpp"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

nlohmann::json run(const nlohmann::json& values, const char* default_runtime_root) {
    const auto bundle = values.at("bundle").get<std::string>();
    if (trtmc::Bundle::open(bundle).info().family != "musicflamingo")
        throw std::invalid_argument("run requires a musicflamingo bundle");
    const auto audio_path = values.at("audio").get<std::string>();
    const auto samples = trtmc::musicflamingo::read_pcm16_wav(audio_path.c_str());
    const trtmc::AudioView audio{{samples.data(), samples.size()}, 16000, 1};
    const auto prompt = values.at("prompt").get<std::string>();
    trtmc::Config config;
    if (values.contains("max_new_tokens"))
        config.add("max_new_tokens", values.at("max_new_tokens").get<std::int64_t>());
    trtmc::LoadOptions options{};
    options.runtime_root = values.value("runtime_root", std::string(default_runtime_root));
    const auto model = trtmc::Model::load(bundle, options);
    const auto result = model.task<trtmc::AudioTextToText>().run(
        trtmc::AudioTextToTextRequest::from_parts({audio, trtmc::TextPart{prompt}}), config);
    const auto ids = result.token_ids();
    return {{"text", std::string(result.text())},
            {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())}};
}

} // namespace

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    if (error == nullptr)
        return 1;
    auto fail = [&](const std::string& reason) {
        const auto message = "Error: " + reason + '\n';
        error(context, message.data(), message.size());
        return 1;
    };
    try {
        if (!handler || !values_json || !default_runtime_root || !output)
            return fail("the CLI host passed an incomplete call");
        if (std::string_view(handler) != "run")
            return fail("unknown Music Flamingo command");
        const auto text =
            run(nlohmann::json::parse(values_json), default_runtime_root).dump() + '\n';
        output(context, text.data(), text.size());
        return 0;
    } catch (const std::exception& exception) {
        return fail(exception.what());
    } catch (...) {
        return fail("unknown failure");
    }
}

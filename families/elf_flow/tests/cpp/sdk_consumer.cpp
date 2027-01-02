/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

namespace {
using Json = nlohmann::json;

std::vector<float> floats(const Json& files, const char* key) {
    if (!files.contains(key))
        return {};
    std::ifstream stream(files.at(key).get<std::string>(), std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamoff>(stream.tellg());
    if (bytes <= 0 || bytes % sizeof(float))
        throw std::runtime_error(std::string("invalid replay file: ") + key);
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(values.data()), bytes))
        throw std::runtime_error(std::string("cannot read replay file: ") + key);
    return values;
}

struct Output {
    explicit Output(const trtmc::TextContinuationResult& result) : text(result.text()) {
        const auto values = result.token_ids();
        if (!values.empty())
            ids.assign(values.begin(), values.end());
    }
    ElfExpected view() const { return {{ids.data(), ids.size()}, {text.data(), text.size()}}; }
    std::string text;
    std::vector<int32_t> ids;
};

trtmc::Span<const float> span(const std::vector<float>& values) {
    return {values.data(), values.size()};
}

trtmc_f32_view view(const std::vector<float>& values) {
    return {values.data(), values.size()};
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_elf_flow_sdk BUNDLE RUNTIME_ROOT FIXTURE");
        std::ifstream file(argv[3]);
        const auto fixture = Json::parse(file);
        const auto& files = fixture.at("files");
        const auto initial = floats(files, "initial_latents_raw");
        const auto condition = floats(files, "condition_latents_raw");
        const auto mask = floats(files, "condition_mask_raw");
        const auto noise = floats(files, "sde_noise_raw");
        const auto steps = floats(files, "sampling_steps_raw");
        const auto source = fixture.at("source").get<std::string>();
        const std::string replay_prompt = condition.empty() ? source : "";
        const auto& options = fixture.at("config");
        const trtmc::Config primary_options{{"num_steps", 2}, {"seed", 42}, {"max_new_tokens", 4}};
        trtmc::Config replay_options{
            {"max_new_tokens", options.at("max_new_tokens").get<int64_t>()},
            {"num_steps", options.at("num_steps").get<int64_t>()},
            {"seed", options.at("seed").get<int64_t>()},
            {"guidance_scale", options.at("guidance_scale").get<double>()},
            {"cfg_scale", options.at("cfg_scale").get<double>()},
            {"sde_gamma", options.at("sde_gamma").get<double>()}};
        if (!steps.empty())
            replay_options.add("sampling_steps", std::vector<double>(steps.begin(), steps.end()));
        trtmc::LoadOptions load;
        load.runtime_root = argv[2];
        auto cpp = [&] {
            auto model = trtmc::Model::load(argv[1], load);
            auto primary =
                source.empty()
                    ? model.task<trtmc::UnconditionalTextGeneration>().run(primary_options)
                    : model.task<trtmc::ConditionalTextGeneration>().run({source}, primary_options);
            auto replay =
                condition.empty()
                    ? model.task<trtmc::LatentReplayToText>().run(
                          {span(initial), replay_prompt, span(noise)}, replay_options)
                    : model.task<trtmc::LatentConditionedTextGeneration>().run(
                          {span(condition), span(mask), span(initial), span(noise), replay_prompt},
                          replay_options);
            return std::make_pair(std::move(primary), std::move(replay));
        }();
        const Output primary(cpp.first), replay(cpp.second);
        if (primary.ids.empty() || primary.ids.size() > 4 ||
            replay.ids != fixture.at("expected").at("token_ids").get<std::vector<int32_t>>() ||
            replay.text != fixture.at("expected").at("text").get<std::string>())
            throw std::runtime_error("ELF C++ replay differs from native generation");
        const auto primary_config = primary_options.c_entries();
        const auto replay_config = replay_options.c_entries();
        const ElfSample sample{{source.data(), source.size()},
                               {view(condition),
                                view(mask),
                                view(initial),
                                view(noise),
                                {replay_prompt.data(), replay_prompt.size()}},
                               primary_config.view(),
                               replay_config.view(),
                               primary.view(),
                               replay.view()};
        if (!check_elf_c(argv[1], argv[2], &sample))
            throw std::runtime_error("ELF C11 generation or result lifetime check failed");
        std::cout << Json{{"primary_tokens", primary.ids.size()},
                          {"replay_tokens", replay.ids.size()}}
                         .dump()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

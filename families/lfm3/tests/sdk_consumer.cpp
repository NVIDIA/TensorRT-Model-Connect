/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
extern "C" int check_lfm3_c(const char*, const char*, trtmc_i32_view, const trtmc_config_view_v1*,
                            trtmc_i32_view, trtmc_string_view);
namespace {
trtmc::Config config(const nlohmann::json& fields, bool text) {
    trtmc::Config out;
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const auto& v = it.value();
        if (!text && it.key() == "use_chat_template")
            continue;
        if (v.is_boolean())
            out.add(it.key(), v.get<bool>());
        else if (v.is_number_integer())
            out.add(it.key(), v.get<std::int64_t>());
        else if (v.is_number_float())
            out.add(it.key(), v.get<double>());
        else
            throw std::invalid_argument("unexpected fixture Config value");
    }
    return out;
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_lfm3_sdk_cpp BUNDLE RUNTIME_ROOT FIXTURE");
        std::ifstream input(argv[3]);
        const auto fixture = nlohmann::json::parse(input);
        const auto prefix = fixture.at("source_ids").get<std::vector<int32_t>>();
        const auto expected = fixture.at("target_ids").get<std::vector<int32_t>>();
        const auto text = fixture.at("text").get<std::string>();
        auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto task = trtmc::Model::load(argv[1], options).task<trtmc::TextContinuation>();
            return task.run({fixture.at("prompt").get<std::string>()},
                            config(fixture.at("config"), true));
        }();
        const auto output = result.token_ids();
        if (!std::equal(output.begin(), output.end(), expected.begin(), expected.end()) ||
            result.text() != text)
            throw std::runtime_error("C++ continuation differs from the CLI");
        const auto opts = config(fixture.at("config"), false);
        const auto entries = opts.c_entries();
        const auto view = entries.view();
        if (!check_lfm3_c(argv[1], argv[2], {prefix.data(), prefix.size()}, &view,
                          {expected.data(), expected.size()}, {text.data(), text.size()}))
            throw std::runtime_error("C token prefix differs from text generation");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}

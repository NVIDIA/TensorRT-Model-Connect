/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
extern "C" int check_llama_c(const char*, const char*, uint64_t, trtmc_string_view, trtmc_i32_view,
                             const trtmc_config_view_v1*, const trtmc_config_view_v1*,
                             trtmc_i32_view, trtmc_string_view);
namespace {
trtmc::Config config(const nlohmann::json& fields, bool text) {
    trtmc::Config out;
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const auto& v = it.value();
        if (!text && (it.key() == "use_chat_template" || it.key() == "enable_thinking"))
            continue;
        if (v.is_boolean())
            out.add(it.key(), v.get<bool>());
        else if (v.is_number_integer())
            out.add(it.key(), v.get<std::int64_t>());
        else if (v.is_number_float())
            out.add(it.key(), v.get<double>());
        else if (v.is_string())
            out.add(it.key(), v.get<std::string>());
        else
            throw std::invalid_argument("unexpected fixture Config value");
    }
    return out;
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: test_llama_sdk BUNDLE RUNTIME_ROOT FIXTURE c|cpp");
        std::ifstream input(argv[3]);
        const auto fixture = nlohmann::json::parse(input);
        const auto prefix = fixture.at("source_ids").get<std::vector<int32_t>>();
        const auto expected = fixture.at("target_ids").get<std::vector<int32_t>>();
        const auto text = fixture.at("text").get<std::string>();
        const auto kv_bytes = fixture.value("kv_cache_size_bytes", std::uint64_t{});
        const std::string mode = argv[4];
        if (mode == "c") {
            const auto prompt = fixture.at("prompt").get<std::string>();
            const auto text_controls = config(fixture.at("config"), true);
            const auto id_controls = config(fixture.at("config"), false);
            const auto text_entries = text_controls.c_entries();
            const auto id_entries = id_controls.c_entries();
            const auto text_config = text_entries.view();
            const auto id_config = id_entries.view();
            if (!check_llama_c(argv[1], argv[2], kv_bytes, {prompt.data(), prompt.size()},
                               {prefix.data(), prefix.size()}, &text_config, &id_config,
                               {expected.data(), expected.size()}, {text.data(), text.size()}))
                throw std::runtime_error("C continuation differs from the CLI");
        } else if (mode == "cpp") {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            options.kv_cache_size_bytes = kv_bytes;
            auto task = trtmc::Model::load(argv[1], options).task<trtmc::TextContinuation>();
            auto validate = [&](const trtmc::TextContinuationRequest& req,
                                const trtmc::Config& cfg) {
                auto result = task.run(req, cfg);
                const auto ids = result.token_ids();
                if (!std::equal(ids.begin(), ids.end(), expected.begin(), expected.end()) ||
                    result.text() != text)
                    throw std::runtime_error("C++ continuation differs from the CLI");
            };
            validate({fixture.at("prompt").get<std::string>()}, config(fixture.at("config"), true));
            validate({prefix}, config(fixture.at("config"), false));
        } else {
            throw std::invalid_argument("expected SDK language c or cpp");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}

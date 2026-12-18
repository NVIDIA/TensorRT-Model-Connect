/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
extern "C" int k2_check_c(const char*, const char*, trtmc_i32_view, int64_t, trtmc_i32_view,
                          trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: k2_horizon_sdk BUNDLE RUNTIME CHECKPOINT_EXPECTATIONS");
        std::ifstream stream(argv[3]);
        const auto record = nlohmann::json::parse(stream);
        const auto prefix = record.at("prefix_ids").get<std::vector<int32_t>>();
        const auto prompt = record.at("prompt").get<std::string>();
        const auto limit = record.at("max_new_tokens").get<int64_t>();
        const auto ids = record.at("token_ids").get<std::vector<int32_t>>();
        const auto text = record.at("text").get<std::string>();
        auto result = [&] {
            trtmc::LoadOptions load;
            load.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], load);
            return model.task<trtmc::TextContinuation>().run({prompt}, {{"max_new_tokens", limit}});
        }();
        if (!std::equal(result.token_ids().begin(), result.token_ids().end(), ids.begin(),
                        ids.end()) ||
            result.text() != text)
            throw std::runtime_error(
                "K2-Horizon C++ text or IDs differ from the expected continuation");
        if (!k2_check_c(argv[1], argv[2], {prefix.data(), prefix.size()}, limit,
                        {ids.data(), ids.size()}, {text.data(), text.size()}))
            throw std::runtime_error("K2-Horizon C11 token prefix or owned result differs");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

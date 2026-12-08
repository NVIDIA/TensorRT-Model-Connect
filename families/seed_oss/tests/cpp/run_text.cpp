/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/language.hpp"
#include "trtmc/text.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        std::ifstream file(argv[3], std::ios::binary);
        if (!file)
            throw std::runtime_error("Could not open prompt file");
        const auto prompt = nlohmann::json::parse(file).at("prompt").get<std::string>();
        trtmc::LoadOptions opts{};
        opts.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], opts);
        const auto task = model.task<trtmc::TextContinuation>();
        const trtmc::Config config{
            {"max_new_tokens", static_cast<std::int64_t>(std::stoll(argv[4]))}};
        const auto result = task.run({prompt}, config);
        const auto ids = result.token_ids();
        const nlohmann::json payload{
            {"text", std::string(result.text())},
            {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())}};
        std::cout << payload.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

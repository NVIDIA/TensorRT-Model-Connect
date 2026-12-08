/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xmod/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/config.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: xmod_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto payload = nlohmann::json::parse(input);
        const auto& requests = payload.at("texts");
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IEncoding*>(model.get());
        if (!task || std::string(task->task()) != "encoding")
            throw std::runtime_error("X-MOD must expose the abstract encoding Task");
        const trtmc::BundleReader bundle(argv[1]);
        const auto data = bundle.read_section("tokenizer.json");
        auto tokenizer = trtmc::xmod::CreateUnigramTokenizer(data.data(), data.size(), true);
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto text = request.get<std::string>();
            const auto result = task->encode(text);
            results.push_back({{"data", result.data},
                               {"dim", result.dim},
                               {"source_ids", tokenizer->encode(text)}});
        }
        const auto capacity = payload.at("capacity").get<std::size_t>();
        const auto overflow = payload.at("overflow").get<std::string>();
        if (tokenizer->encode(overflow).size() != capacity + 1)
            throw std::runtime_error(
                "X-MOD overflow fixture disagrees with the reference tokenizer");
        bool rejected = false;
        try {
            task->encode(overflow);
        } catch (const trtmc::internal::ConfigError& error) {
            rejected = std::string_view(error.what()) == "xmod text exceeds the bundle capacity";
        }
        if (!rejected)
            throw std::runtime_error("X-MOD accepted text beyond its capacity");
        const auto recovered = task->encode(requests.at(0));
        if (recovered.data != results.at(0).at("data").get<std::vector<float>>())
            throw std::runtime_error("X-MOD request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

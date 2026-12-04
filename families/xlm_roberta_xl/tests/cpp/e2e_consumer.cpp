/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xlm_roberta_xl/runtime/tokenizer.h"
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
            throw std::invalid_argument(
                "usage: xlm_roberta_xl_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IEncoding*>(model.get());
        if (!task || std::string(task->task()) != "encoding")
            throw std::runtime_error("XLM-RoBERTa-XL must expose the abstract encoding Task");
        const trtmc::BundleReader bundle(argv[1]);
        const auto data = bundle.read_section("tokenizer.json");
        const auto metadata = bundle.read_section("runtime.json");
        const auto runtime = nlohmann::json::parse(metadata.begin(), metadata.end());
        auto tokenizer = trtmc::xlm_roberta_xl::CreateUnigramTokenizer(
            data.data(), data.size(), runtime.at("vocab_size").get<std::int32_t>(), true);
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto text = request.get<std::string>();
            const auto result = task->encode(text);
            results.push_back({{"data", result.data},
                               {"dim", result.dim},
                               {"source_ids", tokenizer->encode(text)}});
        }
        bool rejected = false;
        try {
            std::string overflow;
            for (int i = 0; i < 1024; ++i)
                overflow += "overflow ";
            task->encode(overflow);
        } catch (const trtmc::internal::ConfigError& error) {
            if (std::string_view(error.what()) != "xlm_roberta_xl text exceeds the bundle capacity")
                throw;
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("XLM-RoBERTa-XL accepted text beyond its capacity");
        const auto recovered = task->encode(requests.at(0));
        if (recovered.data != results.at(0).at("data").get<std::vector<float>>())
            throw std::runtime_error("XLM-RoBERTa-XL request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

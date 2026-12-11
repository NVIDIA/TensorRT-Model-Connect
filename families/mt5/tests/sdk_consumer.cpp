/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/text.hpp>

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: mt5_sdk_cpp BUNDLE RUNTIME_ROOT SOURCE_TOKEN_IDS_JSON "
                     "LIMIT_OR_DEFAULT_OR_DISCOVER [EOS]\n";
        return 2;
    }
    try {
        auto result = [&] {
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);
            const auto tasks = model.tasks();
            if (tasks.size() != 1 || tasks.front().id != trtmc::ConditionalTextGeneration::kTask ||
                tasks.front().major != 1 || tasks.front().minor != 0)
                throw std::runtime_error("unexpected mT5 Task binding");
            auto task = model.task<trtmc::ConditionalTextGeneration>();
            const auto ids = nlohmann::json::parse(argv[3]).get<std::vector<std::int32_t>>();
            try {
                task.run({std::vector<std::int32_t>{-1}});
                throw std::runtime_error("mT5 accepted a negative token ID");
            } catch (const trtmc::Error& e) {
                if (e.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
            }
            trtmc::Config cfg;
            if (std::string_view(argv[4]) == "discover") {
                const auto fields = task.config_fields();
                const auto limit = std::find_if(fields.begin(), fields.end(), [](const auto& f) {
                    return f.name == "max_new_tokens";
                });
                if (limit == fields.end() || !limit->default_value)
                    throw std::runtime_error("missing bundle max_new_tokens default");
                const auto tokens = limit->default_value->get<std::int64_t>();
                std::cout << tokens << '\n';
                cfg.add("max_new_tokens", tokens);
            } else if (std::string_view(argv[4]) != "default")
                cfg.add("max_new_tokens", std::int64_t{std::stol(argv[4])});
            if (argc == 6)
                cfg.add("eos_token_id", std::int64_t{std::stol(argv[5])});
            return task.run({ids}, cfg);
        }();
        bool first = true;
        for (auto id : result.token_ids()) {
            std::cout << (first ? "" : " ") << id;
            first = false;
        }
        std::cout << '\n' << result.text();
        return std::cout ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

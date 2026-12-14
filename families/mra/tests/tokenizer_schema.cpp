/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mra/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        using Json = nlohmann::json;
        std::ifstream input(argv[1]);
        const auto source = Json::parse(input);
        trtmc::mra::Tokenizer valid(source.dump());

        const auto reject = [&](const char* path, const Json& value, std::string_view diagnostic) {
            auto mutated = source;
            mutated[Json::json_pointer(path)] = value;
            try {
                trtmc::mra::Tokenizer rejected(mutated.dump());
            } catch (const std::runtime_error& error) {
                if (error.what() == diagnostic)
                    return;
                throw;
            }
            throw std::runtime_error(std::string("Tokenizer accepted invalid field ") + path);
        };

        const char* framing = "Invalid MRA RoBERTa tokenizer framing";
        reject("/version", "2.0", framing);
        reject("/padding", Json::object(), framing);
        reject("/truncation", Json::object(), framing);
        reject("/post_processor/type", "ByteLevel", framing);
        reject("/post_processor/cls/1", 1, framing);
        reject("/post_processor/sep/1", 1, framing);
        reject("/post_processor/add_prefix_space", true, framing);

        const char* topology = "Invalid MRA RoBERTa tokenizer topology";
        reject("/model/ignore_merges", true, topology);
        reject("/model/byte_fallback", true, topology);
        for (std::size_t i = 0; i < source.at("added_tokens").size(); ++i) {
            const auto path = "/added_tokens/" + std::to_string(i) + "/normalized";
            reject(path.c_str(), false, "Invalid MRA special token definition");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/squeezebert/runtime/tokenizer.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using trtmc::squeezebert::Tokenizer;

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--compare") {
        const auto fixture = nlohmann::json::parse(std::cin);
        const Tokenizer tokenizer(fixture.at("tokenizer"), fixture.at("vocab_size").get<int32_t>(),
                                  fixture.at("pad_id").get<int32_t>());
        for (const auto& sample : fixture.at("samples")) {
            const auto text = sample.at("text").get<std::string>();
            if (tokenizer.encode(text, sample.at("length").get<std::size_t>()) !=
                sample.at("ids").get<std::vector<int32_t>>()) {
                throw std::runtime_error("SqueezeBERT tokenizer differs from reference for: " +
                                         text);
            }
        }
        return 0;
    }
    const auto json = nlohmann::json::parse(R"({"vocab": {
        "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4,
        "cafe": 5, "北": 6, "京": 7, "!": 8, "a": 9, "##a": 10
    }})");
    const Tokenizer tokenizer(json, 11, 0);
    if (tokenizer.encode("CAFÉ[MASK]北京!", 8) != std::vector<int32_t>{2, 5, 4, 6, 7, 8, 3} ||
        tokenizer.encode("CAFÉ[MASK]北京!", 4) != std::vector<int32_t>{2, 5, 4, 3} ||
        tokenizer.encode(std::string(101, 'a'), 5) != std::vector<int32_t>{2, 1, 3} ||
        tokenizer.encode("", 2) != std::vector<int32_t>{2, 3}) {
        throw std::runtime_error("unexpected SqueezeBERT tokenizer output");
    }
    try {
        (void)tokenizer.encode("\xf0\x80\x80\x80", 8);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("SqueezeBERT tokenizer accepted overlong UTF-8");
}

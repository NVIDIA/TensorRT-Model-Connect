/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nystromformer/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

template <class Exception, class Callback>
void require_error(Callback callback, std::string_view message) {
    try {
        callback();
    } catch (const Exception& error) {
        if (std::string_view(error.what()).find(message) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("missing expected tokenizer error");
}

int main(int argc, char** argv) {
    using trtmc::nystromformer::make_tokenizer;
    if (argc != 2)
        return 2;
    try {
        std::ifstream input(argv[1]);
        if (!input)
            throw std::runtime_error("cannot open tokenizer bundle data");
        const std::string serialized{std::istreambuf_iterator<char>(input), {}};
        auto tokenizer = make_tokenizer(serialized);
        require_error<std::invalid_argument>([&] { tokenizer->encode("\xc3", 510); }, "truncated");
        require_error<std::invalid_argument>([&] { tokenizer->encode("\xc0\xaf", 510); }, "UTF-8");
        require_error<std::invalid_argument>([&] { tokenizer->encode("[MASK]", 2); },
                                             "engine profile");
        const std::string oversized((1U << 20U) + 1U, ' ');
        require_error<std::invalid_argument>([&] { tokenizer->encode(oversized, 510); },
                                             "byte limit");

        auto altered = nlohmann::json::parse(serialized);
        altered["specials"]["[MASK]"] = 4.5;
        require_error<std::runtime_error>([&] { make_tokenizer(altered.dump()); },
                                          "bundle integer");
        altered["specials"]["[MASK]"] = 4294967300ULL;
        require_error<std::runtime_error>([&] { make_tokenizer(altered.dump()); },
                                          "bundle integer");

        altered["specials"]["[MASK]"] = 4;
        altered["vocab"] = nlohmann::json::array({
            {"<pad>", 0},
            {"<unk>", 0},
            {"[CLS]", 0},
            {"[SEP]", 0},
            {"[MASK]", 0},
            {"▁a", -0.99999999},
            {"b", -1.0},
            {"▁ab", -2.0},
        });
        const auto precise = make_tokenizer(altered.dump());
        if (precise->encode("ab", 4) != std::vector<std::int32_t>{2, 5, 6, 3})
            throw std::runtime_error("Unigram scoring lost a near-tie at float32 precision");

        nlohmann::json cases;
        std::cin >> cases;
        auto result = nlohmann::json::array();
        for (const auto& item : cases)
            result.push_back(tokenizer->encode(item.get<std::string>(), 510));
        std::cout << result.dump() << '\n';
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

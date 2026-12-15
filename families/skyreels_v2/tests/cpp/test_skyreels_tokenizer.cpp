/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/prompt_cleaner.h"
#include "families/skyreels_v2/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    using trtmc::skyreels_v2::clean_t5_prompt;
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
        if (clean_t5_prompt(" Ａ ‘toy’ &copy; caf&eacute;\n") != "A 'toy' © café")
            return 1;
        if (clean_t5_prompt("AT&T and R&D play rock&roll") != "AT&T and R&D play rock&roll")
            return 1;
        if (clean_t5_prompt("AT&T;") != "AT&T;" ||
            clean_t5_prompt("&#xFF21;\n<toy>") != "A <toy>" ||
            clean_t5_prompt("&#xFF21;\nx<y\n&amp;amp;amp;amp;") != "A x<y &amp;amp;" ||
            clean_t5_prompt("＆#xFF21;") != "A" ||
            clean_t5_prompt("&amp;amp;amp;amp;amp;amp;#65;") != "A" ||
            clean_t5_prompt("a\x0b"
                            "b\x1f"
                            "c") != "abc" ||
            clean_t5_prompt("&#11;x") != "x")
            return 1;
        for (const std::string_view unsupported :
             {"&#150;", "&amp", "&notebook", "é", "\xc0\x80"}) {
            try {
                clean_t5_prompt(unsupported);
                return 2;
            } catch (const std::invalid_argument&) {
            }
        }
        return 0;
    }
    if (argc != 2)
        return 3;
    std::ifstream file(argv[1]);
    if (!file)
        return 4;
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    trtmc::skyreels_v2::Tokenizer tokenizer(source);
    for (std::string line; std::getline(std::cin, line);) {
        const auto prompt = nlohmann::json::parse(line).get<std::string>();
        std::cout << nlohmann::json(tokenizer.encode(prompt)).dump() << '\n';
    }
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cosmos2_video/runtime/unigram_tokenizer.cpp"

#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            trtmc::Trie trie;
            trie.insert("a", 1, -0.1F);
            const std::string unknown = "\xf4\x8f\xbf\xbd";
            if (trtmc::viterbi_encode(unknown, trie, 0, -10) != std::vector<int32_t>{0} ||
                trtmc::viterbi_encode(unknown + unknown, trie, 0, -10) != std::vector<int32_t>{0} ||
                trtmc::viterbi_encode(unknown + "a" + unknown, trie, 0, -10) !=
                    std::vector<int32_t>{0, 1, 0})
                throw std::runtime_error("Unigram must fuse each adjacent unknown run only");
            return 0;
        }
        if (argc != 2)
            return 2;
        std::ifstream file(argv[1]);
        const std::string data((std::istreambuf_iterator<char>(file)), {});
        const auto tokenizer = trtmc::CreateUnigramTokenizer(data.data(), data.size(), true);
        nlohmann::json input;
        std::cin >> input;
        auto output = nlohmann::json::array();
        for (const auto& text : input)
            output.push_back(tokenizer->encode(text.get<std::string>()));
        std::cout << output.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

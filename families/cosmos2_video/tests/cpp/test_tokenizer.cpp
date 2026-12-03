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
            const auto valid = nlohmann::json::parse(
                R"({"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0],["a",-1]]}})");
            const auto control = valid.dump();
            trtmc::CreateUnigramTokenizer(control.data(), control.size(), false);
            for (int kind = 0; kind < 4; ++kind) {
                auto config = valid;
                if (kind == 0)
                    config["model"]["unk_id"] = 2;
                if (kind == 1)
                    config["model"]["vocab"][1] = {"a"};
                if (kind == 2)
                    config["model"]["vocab"][1] = nlohmann::json::array();
                if (kind == 3)
                    config["model"]["unk_id"] = 0.5;
                const auto raw = config.dump();
                bool rejected = false;
                try {
                    trtmc::CreateUnigramTokenizer(raw.data(), raw.size(), false);
                } catch (const std::runtime_error& error) {
                    rejected =
                        std::string(error.what())
                            .find(kind == 1 || kind == 2 ? "vocabulary row" : "unknown token ID") !=
                        std::string::npos;
                }
                if (!rejected)
                    throw std::runtime_error("Invalid Unigram metadata accepted");
            }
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

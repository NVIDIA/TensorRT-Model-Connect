/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/clvp/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, const char** argv) {
    if (argc >= 3) {
        std::ifstream source(argv[1]);
        if (!source)
            throw std::runtime_error("Missing CLVP tokenizer JSON");
        const std::string document{std::istreambuf_iterator<char>(source), {}};
        const trtmc::clvp::Tokenizer tokenizer(document);
        for (int i = 2; i < argc; ++i)
            std::cout << nlohmann::json(tokenizer.encode(argv[i], 160)).dump() << '\n';
        return 0;
    }
    auto vocab = nlohmann::json::object({{"[STOP]", 0}, {"[UNK]", 1}, {"[SPACE]", 2}});
    std::uint32_t next = 3;
    for (char c : std::string("!'(),-./:;?abcdefghijklmnopqrstuvwxyz"))
        vocab[std::string(1, c)] = next++;
    auto merges = nlohmann::json::array({"? !"});
    vocab["?!"] = next++;
    for (std::uint32_t i = 0; i < 214; ++i) {
        std::string left(1, static_cast<char>('a' + i / 26));
        std::string right(1, static_cast<char>('a' + i % 26));
        vocab[left + right] = next++;
        merges.push_back(left + " " + right);
    }
    const nlohmann::json document = {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"pre_tokenizer", {{"type", "Whitespace"}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", "[UNK]"},
          {"vocab", vocab},
          {"merges", merges}}},
    };
    const trtmc::clvp::Tokenizer tokenizer(document.dump());
    std::vector<std::int32_t> expected;
    for (const auto* piece : {"hi", "[SPACE]", "?!", "[SPACE]", "do", "n", "'", "t"})
        expected.push_back(vocab.at(piece).get<std::int32_t>());
    if (tokenizer.encode("Hi  ?!  don't", 160) != expected)
        return 1;
    const std::vector<std::int32_t> quoted{vocab.at("a"), vocab.at("[SPACE]"), vocab.at("'"),
                                           vocab.at("hi"), vocab.at("'")};
    if (tokenizer.encode("a 'hi'", 160) != quoted)
        return 1;
    const std::vector<std::int32_t> quoted_contraction{
        vocab.at("a"), vocab.at("[SPACE]"), vocab.at("'"), vocab.at("da"), vocab.at("'")};
    if (tokenizer.encode("a 'da'", 160) != quoted_contraction)
        return 1;
    if (tokenizer.encode("Mr. Smith", 160) != tokenizer.encode("mister smith", 160) ||
        tokenizer.encode("Dr. Who", 160) != tokenizer.encode("doctor who", 160) ||
        tokenizer.encode("Mr.St. John", 160) != tokenizer.encode("misterst. john", 160) ||
        tokenizer.encode("St.Mr.", 160) != tokenizer.encode("saintmister", 160) ||
        tokenizer.encode("He said \"go\"", 160) != tokenizer.encode("he said go", 160))
        return 1;
    const auto with_spaces = tokenizer.encode("  hi  ", 160);
    if (with_spaces != std::vector<std::int32_t>{2, expected[0], 2})
        return 1;
    try {
        auto invalid = document;
        invalid["pre_tokenizer"]["type"] = "ByteLevel";
        const trtmc::clvp::Tokenizer rejected(invalid.dump());
        return 1;
    } catch (const std::invalid_argument&) {
    }
    return 0;
}

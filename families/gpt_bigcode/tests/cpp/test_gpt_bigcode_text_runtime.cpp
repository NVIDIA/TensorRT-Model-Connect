/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gpt_bigcode/runtime/sampler.h"
#include "families/gpt_bigcode/runtime/tokenizer.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using nlohmann::json;
using trtmc::gpt_bigcode::Sampler;
using trtmc::gpt_bigcode::SamplingParams;
using trtmc::gpt_bigcode::Tokenizer;
using Ids = std::vector<std::int32_t>;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Fn>
void rejects(Fn action, const char* message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

json tokenizer_document() {
    auto vocab = json::object();
    int extra = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool literal =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int cp = literal ? byte : extra++;
        std::string encoded;
        if (cp < 128) {
            encoded += static_cast<char>(cp);
        } else {
            encoded += static_cast<char>(0xc0 | (cp >> 6));
            encoded += static_cast<char>(0x80 | (cp & 63));
        }
        vocab[encoded] = byte;
    }
    vocab["12"] = 256;
    vocab["ab"] = 257;
    vocab["<fim_prefix>"] = 258;
    auto document = json::parse(R"({
        "version": "1.0", "normalizer": null, "post_processor": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Digits", "individual_digits": true},
            {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}
        ]},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": 258, "content": "<fim_prefix>", "special": true,
            "lstrip": false, "rstrip": false, "single_word": false, "normalized": false}],
        "model": {"type": "BPE", "merges": ["1 2", "a b"]}
    })");
    document["model"]["vocab"] = std::move(vocab);
    return document;
}

void test_tokenizer() {
    const auto document = tokenizer_document();
    const Tokenizer tokenizer(document.dump());
    require(tokenizer.vocab_size() == 259, "vocabulary size");
    require(tokenizer.encode("ab12<fim_prefix> ab", 6) == Ids{257, 49, 50, 258, 32, 257},
            "Digits splits the mergeable number and the FIM marker stays whole");
    require(tokenizer.encode("é", 2) == Ids{195, 169}, "Unicode becomes UTF-8 byte units");
    require(tokenizer.decode({257, 195, 169, 258, 49, 50}) == "abé12",
            "decode joins UTF-8 bytes and skips the FIM marker");
    require(tokenizer.decode({195, 65}) == "�A", "decode keeps bytes after malformed UTF-8");
    rejects([&] { tokenizer.encode("ab12", 2); }, "digits must obey the token budget");
    rejects([&] { tokenizer.encode("x<fim_prefix>", 1); }, "specials must obey the token budget");
    rejects([&] { tokenizer.encode(std::string("a\xff", 2), 8); }, "malformed UTF-8 input");
    auto sparse = document;
    sparse["model"]["vocab"].erase("ñ"); // Byte 0xf1 is an omitted leading byte.
    for (auto& [token, id] : sparse["model"]["vocab"].items()) {
        if (id.get<int>() > 241)
            id = id.get<int>() - 1;
    }
    sparse["added_tokens"][0]["id"] = 257;
    const Tokenizer sparse_tokenizer(sparse.dump());
    require(sparse_tokenizer.encode("𐐷", 4) == Ids{240, 144, 144, 183},
            "other supplementary letters keep all bytes");
    require(sparse_tokenizer.encode("񀀀", 3) == Ids{128, 128, 128},
            "BPE with no unknown token drops an unavailable leading byte");
    auto signed_zero = document.dump();
    const std::string zero_entry = R"("Ā":0)";
    const auto zero_pos = signed_zero.find(zero_entry);
    require(zero_pos != std::string::npos, "fixture has a serialized zero vocabulary ID");
    signed_zero.insert(zero_pos + zero_entry.size() - 1, "-");
    rejects([&] { Tokenizer invalid(signed_zero); },
            "signed zero is not an unsigned vocabulary ID");
    for (const auto& id : {json(-1), json(0.0), json(std::numeric_limits<uint64_t>::max())}) {
        auto invalid_id = document;
        invalid_id["model"]["vocab"]["Ā"] = id;
        rejects([&] { Tokenizer invalid(invalid_id.dump()); }, "invalid vocabulary ID");
    }
    auto duplicate = document;
    duplicate["model"]["vocab"]["12"] = 49;
    rejects([&] { Tokenizer invalid(duplicate.dump()); }, "duplicate vocabulary ID");
    auto special = document;
    auto& added = special["added_tokens"];
    special["model"]["vocab"]["cd"] = 259;
    added.push_back(added[0]);
    added[1]["id"] = 259;
    added[1]["content"] = "cd";
    special["model"]["merges"].push_back("c d");
    rejects([&] { Tokenizer invalid(special.dump()); }, "ordinary merge to special token");
}

void test_sampler() {
    Sampler greedy(SamplingParams{});
    require(greedy.sample({1.0F, 3.0F, 3.0F}) == 1, "first maximum for greedy ties");
    // A tiny positive temperature stays a double. Stable normalization keeps
    // the finite maximum even when subtracting the opposite extreme.
    Sampler narrow(SamplingParams{1e-100, 0, 1.0, 0.0, 7});
    const auto extreme = std::numeric_limits<float>::max();
    require(narrow.sample({-extreme, extreme}) == 1, "stable sampling at extreme logits");
    Sampler full(SamplingParams{1.0, 0, 1.0, 0.0, 7});
    bool saw_last = false;
    for (int i = 0; i < 128; ++i)
        saw_last |= full.sample({0.0F, 0.0F, 0.0F, 0.0F}) == 3;
    require(saw_last, "top_k=0 includes the entire vocabulary");

    Sampler combined(SamplingParams{1.0, 0, 0.7, 0.3, 7});
    for (int i = 0; i < 128; ++i)
        require(combined.sample({0.0F, -1.0F, -2.0F}) == 0,
                "top_p uses the mass retained by min_p");
}

void probe(const char* path) {
    std::ifstream file(path);
    require(static_cast<bool>(file), "tokenizer file is required");
    const Tokenizer tokenizer(json::parse(file).dump());
    for (std::string line; std::getline(std::cin, line);) {
        const auto request = json::parse(line);
        if (request.contains("encode")) {
            const auto ids = tokenizer.encode(request.at("encode").get<std::string>(), 2048);
            std::cout << json{{"ids", ids}}.dump() << '\n';
        } else {
            const auto decoded = tokenizer.decode(request.at("decode").get<Ids>());
            std::cout << json{{"text", decoded}}.dump() << '\n';
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2)
            probe(argv[1]);
        else {
            require(argc == 1, "unexpected arguments");
            test_tokenizer();
            test_sampler();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

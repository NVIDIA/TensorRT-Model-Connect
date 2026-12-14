/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mamba2/runtime/json.h"
#include "families/mamba2/runtime/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void self_test() {
    auto spec = nlohmann::json::parse(R"({
        "version":"1.0","truncation":null,"padding":null,"pre_tokenizer":null,
        "normalizer":{"type":"Sequence","normalizers":[
            {"type":"Prepend","prepend":"\u2581"},
            {"type":"Replace","pattern":{"String":" "},"content":"\u2581"}]},
        "decoder":{"type":"Sequence","decoders":[
            {"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":" ","start":1,"stop":0}]},
        "post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}],
            "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],
            "special_tokens":{}},
        "added_tokens":[],
        "model":{"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,
            "end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"ignore_merges":false,
            "vocab":{"<unk>":0,"\u2581":1,"a":2,"\u2581a":3},"merges":[["\u2581","a"]]}
    })");
    for (int byte = 0; byte < 256; ++byte) {
        char token[8];
        std::snprintf(token, sizeof(token), "<0x%02X>", static_cast<unsigned>(byte));
        spec["model"]["vocab"][token] = byte + 4;
    }
    spec["added_tokens"].push_back(nlohmann::json::parse(
        R"({"id":260,"content":"</s>","single_word":false,"lstrip":false,"rstrip":true,"normalized":false,"special":true})"));
    const trtmc::mamba2::Tokenizer tokenizer(spec.dump(), 262);
    const auto ids = tokenizer.encode("a", 8);
    if (ids != std::vector<std::int32_t>{3} || tokenizer.decode({3, 261}) != "a")
        throw std::runtime_error("Mamba-2 BPE self-test output differs");
    for (const std::size_t spaces : {0, 4, 100}) {
        if (tokenizer.encode("</s>" + std::string(spaces, ' '), 1) !=
            std::vector<std::int32_t>{260})
            throw std::runtime_error("Mamba-2 rstrip consumed the token budget");
    }
    spec["post_processor"]["pair"][1]["Sequence"]["type_id"] = 1.0;
    try {
        (void)trtmc::mamba2::Tokenizer(spec.dump(), 262);
        throw std::runtime_error("Mamba-2 accepted a float type_id");
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("type_id") == std::string_view::npos)
            throw;
    }
    spec["post_processor"]["pair"][1]["Sequence"]["type_id"] = 1;
    spec["model"]["unk_token"] = nullptr;
    try {
        (void)trtmc::mamba2::Tokenizer(spec.dump(), 262);
        throw std::runtime_error("Mamba-2 accepted a null unknown token");
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("unk") == std::string_view::npos)
            throw;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            self_test();
            return 0;
        }
        if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--invalid-utf8")) {
            std::cerr << "Usage: " << argv[0] << " TOKENIZER_JSON CASES_JSON\n";
            return 2;
        }
        std::ifstream tokenizer_file(argv[1], std::ios::binary);
        std::ifstream cases_file(argv[2], std::ios::binary);
        if (!tokenizer_file || !cases_file)
            throw std::runtime_error("Cannot open tokenizer inputs");
        const std::string tokenizer_json{std::istreambuf_iterator<char>(tokenizer_file), {}};
        const std::string cases_json{std::istreambuf_iterator<char>(cases_file), {}};
        const auto cases = trtmc::mamba2::parse_no_duplicates(cases_json);
        const trtmc::mamba2::Tokenizer tokenizer(tokenizer_json, cases.at("vocab_size").get<int>());
        if (argc == 4) {
            int rejected = 0;
            for (const auto* probe : {"\xE2\x82", "\xC0\xAF"}) {
                try {
                    (void)tokenizer.encode(probe, 32);
                } catch (const std::invalid_argument& error) {
                    if (std::string_view(error.what()).find("valid UTF-8") ==
                        std::string_view::npos)
                        throw;
                    ++rejected;
                }
            }
            std::cout << nlohmann::json{{"rejected", rejected}}.dump() << '\n';
            return 0;
        }
        nlohmann::json encoded = nlohmann::json::array();
        nlohmann::json decoded = nlohmann::json::array();
        for (const auto& prompt : cases.at("encode"))
            encoded.push_back(tokenizer.encode(prompt.get<std::string>(), 4096));
        for (const auto& ids : cases.at("decode")) {
            const auto tokens = ids.get<std::vector<std::int32_t>>();
            decoded.push_back({tokenizer.decode(tokens, false), tokenizer.decode(tokens, true)});
        }
        std::cout << nlohmann::json{{"encoded", encoded}, {"decoded", decoded}}.dump() << '\n';
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

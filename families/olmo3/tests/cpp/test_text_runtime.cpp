/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo3/runtime/chat_template.h"
#include "families/olmo3/runtime/sampler.h"
#include "families/olmo3/runtime/tokenizer.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
nlohmann::json tokenizer_config() {
    auto vocabulary = nlohmann::json::object();
    unsigned extra = 256;
    for (unsigned byte = 0; byte < 256; ++byte) {
        const bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                               (byte >= 174 && byte <= 255);
        const unsigned cp = printable ? byte : extra++;
        std::string key;
        if (cp < 128) {
            key.push_back(static_cast<char>(cp));
        } else {
            key.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            key.push_back(static_cast<char>(0x80 | (cp & 63)));
        }
        vocabulary[key] = byte;
    }
    auto config = nlohmann::json::parse(R"json({
      "version":"1.0","truncation":null,"padding":null,"normalizer":null,"post_processor":null,
      "decoder":{"type":"ByteLevel"},
      "pre_tokenizer":{"type":"Sequence","pretokenizers":[
        {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Removed","invert":true},
        {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
      "model":{"type":"BPE","byte_fallback":false,"ignore_merges":false,"fuse_unk":false,
        "unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","merges":[]},
      "added_tokens":[]
    })json");
    config["model"]["vocab"] = std::move(vocabulary);
    return config;
}
} // namespace

int main() {
    using namespace trtmc::olmo3;
    const auto words = pre_tokenize("Ég'LL 12345\n東京💡");
    const std::vector<std::string> expected{"Ég", "'LL", " ", "123", "45", "\n", "東京", "💡"};
    if (words != expected)
        throw std::runtime_error("Olmo 3 Split must keep groups of up to three numbers");
    if (pre_tokenize("'ſaid") != std::vector<std::string>{"'ſ", "aid"} ||
        pre_tokenize("'Said") != std::vector<std::string>{"'S", "aid"} ||
        pre_tokenize("'ﬆill") != std::vector<std::string>{"'ﬆill"})
        throw std::runtime_error("Olmo 3 contraction boundaries must match Unicode simple folding");
    auto config = tokenizer_config();
    auto tokenizer = Tokenizer::create(config.dump());
    for (std::string input : {"\x85", "\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE2\x82"}) {
        bool rejected = false;
        try {
            tokenizer->encode(input);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Olmo 3 must reject malformed UTF-8 input");
    }
    config["model"]["vocab"]["ÿ"] = 256;
    bool rejected_gap = false;
    try {
        Tokenizer::create(config.dump());
    } catch (const std::runtime_error& error) {
        rejected_gap = std::string_view(error.what()).find("token IDs must be contiguous") !=
                       std::string_view::npos;
    }
    if (!rejected_gap)
        throw std::runtime_error("Olmo 3 must reject a gap in the token IDs");
    const auto chat = render_chat("  Hello\n", "Use short answers.");
    if (chat != "<|im_start|>system\nUse short answers.<|im_end|>\n"
                "<|im_start|>user\n  Hello\n<|im_end|>\n<|im_start|>assistant\n" ||
        chat.size() != chat_text_bytes("  Hello\n", "Use short answers."))
        throw std::runtime_error("Olmo 3 chat formatting changed the user text");

    SamplingParams params;
    params.top_k = 0;
    params.temperature = 1;
    const std::vector<float> tied{0, 0, 0, 0};
    auto sampler = create_sampler(params);
    bool varied = false;
    for (int i = 0; i < 32; ++i)
        varied |= sampler->sample(tied.data(), 4, params).token_id != 0;
    if (!varied)
        throw std::runtime_error("top_k=0 must sample the full vocabulary");

    params.seed = 0;
    auto seed_zero = create_sampler(params);
    params.seed = 1;
    auto seed_one = create_sampler(params);
    bool differs = false;
    for (int i = 0; i < 32; ++i)
        differs |= seed_zero->sample(tied.data(), 4, params).token_id !=
                   seed_one->sample(tied.data(), 4, params).token_id;
    if (!differs)
        throw std::runtime_error("seeds zero and one must not share a stream");
}

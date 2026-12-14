/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky3/runtime/tokenizer.h"
#include "trtmc/bundle.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void print_bundle_tokens(const char* bundle) {
    const trtmc::BundleReader reader(bundle);
    const auto data = reader.read_section("tokenizer.json");
    using namespace trtmc::kandinsky3;
    const auto tokenizer = CreateUnigramTokenizer(data.data(), data.size(), kVocabularySize);
    const auto prompts = nlohmann::json::parse(std::cin);
    auto encoded = nlohmann::json::array();
    for (const auto& prompt : prompts) {
        auto tokens = tokenize_prompt(*tokenizer, prompt.get<std::string>());
        encoded.push_back(
            {{"input_ids", std::move(tokens.ids)}, {"attention_mask", std::move(tokens.mask)}});
    }
    std::cout << encoded << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        print_bundle_tokens(argv[1]);
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument("Expected at most one bundle path");
    const std::string json = R"({
      "normalizer":null,
      "word_ranges":[[65,90],[97,122]],
      "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"WhitespaceSplit"},
        {"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}]},
      "model":{"type":"Unigram","unk_id":2,"byte_fallback":false,
        "vocab":[["<pad>",0],["</s>",0],["<unk>",0],["▁",-3],["▁red",-1]]},
      "added_tokens":[{"id":5,"content":"<extra_id_0>","special":true,"normalized":false,
        "single_word":false,"lstrip":false,"rstrip":false},
        {"id":6,"content":"<separate>","special":true,"normalized":false,
        "single_word":true,"lstrip":true,"rstrip":true}]
    })";
    const auto tokenizer =
        trtmc::kandinsky3::CreateUnigramTokenizer(json.data(), json.size(), 32128);
    if (tokenizer->encode("red\xC2\xA0red") != std::vector<int32_t>{4, 4})
        throw std::runtime_error("Unigram tokenizer must split Unicode whitespace");
    if (tokenizer->encode("red<extra_id_0>red") != std::vector<int32_t>{4, 5, 4})
        throw std::runtime_error("Unigram tokenizer must recognize literal added tokens");
    if (tokenizer->encode("red <separate> red") != std::vector<int32_t>{4, 6, 4})
        throw std::runtime_error("Unigram tokenizer must extract standalone added tokens");
    for (auto id : tokenizer->encode("red<separate>red"))
        if (id == 6)
            throw std::runtime_error("Single-word added tokens require word boundaries");
    const auto valid = nlohmann::json::parse(json);
    auto rejects = [&](const nlohmann::json& candidate, std::string_view diagnostic) {
        try {
            const auto bytes = candidate.dump();
            (void)trtmc::kandinsky3::CreateUnigramTokenizer(bytes.data(), bytes.size(), 32128);
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find(diagnostic) == std::string_view::npos)
                throw;
            return;
        }
        throw std::runtime_error("Kandinsky 3 tokenizer accepted malformed metadata");
    };
    auto bad = valid;
    bad["model"]["unk_id"] = 2.5;
    rejects(bad, "unk_id");
    bad = valid;
    bad["model"]["vocab"][3][1] = true;
    rejects(bad, "Unigram score");
    bad = valid;
    bad["word_ranges"][0][0] = -4294967231LL;
    rejects(bad, "word range start");
    bad = valid;
    bad["added_tokens"][0]["id"] = 5.5;
    rejects(bad, "added token id");
    bad = valid;
    bad["added_tokens"][1]["id"] = 5;
    auto third = valid["added_tokens"][0];
    third["id"] = 7;
    third["content"] = "<third>";
    bad["added_tokens"].push_back(third);
    rejects(bad, "Invalid or duplicate");
    bad = valid;
    bad["added_tokens"][1]["id"] = 8;
    rejects(bad, "must be contiguous");
    bad = valid;
    bad["added_tokens"][1]["id"] = 4;
    rejects(bad, "aliases a base");
    bad = valid;
    bad["added_tokens"].push_back(bad["added_tokens"][0]);
    rejects(bad, "Invalid or duplicate");
    for (const std::string malformed :
         {"\xE0", "\x80", "\xC0\x80", "\xE0\x80\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80"}) {
        try {
            (void)tokenizer->encode(malformed);
            throw std::runtime_error("Malformed UTF-8 accepted");
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find("UTF-8") == std::string_view::npos)
                throw;
        }
    }
    class ViewProbe final : public trtmc::kandinsky3::ITokenizer {
      public:
        explicit ViewProbe(std::string_view expected) : expected_(expected) {}
        std::vector<int32_t> encode(std::string_view actual) const override {
            if (actual.data() != expected_.data() || actual.size() != expected_.size())
                throw std::runtime_error("The prompt view must be passed without a copy");
            return {};
        }
        int32_t id_for_token(std::string_view) const override { return -1; }

      private:
        std::string_view expected_;
    };
    const std::string borrowed(256, 'a');
    (void)trtmc::kandinsky3::tokenize_prompt(ViewProbe(borrowed), borrowed);
    auto overlapping = valid;
    overlapping["added_tokens"][0]["content"] = "<a";
    overlapping["added_tokens"][1]["content"] = "<a>";
    const auto overlapping_bytes = overlapping.dump();
    const auto overlapping_tokenizer = trtmc::kandinsky3::CreateUnigramTokenizer(
        overlapping_bytes.data(), overlapping_bytes.size(), 32128);
    for (const auto id : overlapping_tokenizer->encode("red<a>red"))
        if (id == 5 || id == 6)
            throw std::runtime_error(
                "A failed longest match must not fall back at the same offset");
    overlapping["added_tokens"][0]["content"] = "<y>";
    overlapping["added_tokens"][1]["content"] = "<x<y>";
    const auto nested_bytes = overlapping.dump();
    const auto nested =
        trtmc::kandinsky3::CreateUnigramTokenizer(nested_bytes.data(), nested_bytes.size(), 32128);
    for (const auto id : nested->encode("a<x<y>b"))
        if (id == 5 || id == 6)
            throw std::runtime_error(
                "A rejected added-token match must also suppress nested matches");
    auto close_scores = valid;
    close_scores["model"]["vocab"][3][1] = -1.0;
    close_scores["model"]["vocab"][4][1] = -2.0000000001;
    close_scores["model"]["vocab"].push_back({"red", -1.0});
    close_scores["added_tokens"][0]["id"] = 6;
    close_scores["added_tokens"][1]["id"] = 7;
    const auto close_bytes = close_scores.dump();
    const auto precise =
        trtmc::kandinsky3::CreateUnigramTokenizer(close_bytes.data(), close_bytes.size(), 32128);
    if (precise->encode("red") != std::vector<int32_t>{3, 5})
        throw std::runtime_error("Unigram scoring must preserve near-tie ordering");
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/tokenizer.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;

Json make_minimal_tokenizer_json() {
    Json vocab = Json::object();
    vocab["<unk>"] = 0;
    vocab["<s>"] = 1;
    vocab["</s>"] = 2;
    int id = 3;
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        vocab[buf] = id++;
    }
    vocab["\xe2\x96\x81"] = id++;
    vocab["h"] = id++;
    vocab["i"] = id++;
    vocab["hi"] = id++;
    vocab["\xe2\x96\x81hi"] = id++;

    Json added = Json::array({
        {{"id", 0},
         {"content", "<unk>"},
         {"special", true},
         {"normalized", false},
         {"single_word", false},
         {"lstrip", false},
         {"rstrip", false}},
        {{"id", 1},
         {"content", "<s>"},
         {"special", true},
         {"normalized", false},
         {"single_word", false},
         {"lstrip", false},
         {"rstrip", false}},
        {{"id", 2},
         {"content", "</s>"},
         {"special", true},
         {"normalized", false},
         {"single_word", false},
         {"lstrip", false},
         {"rstrip", false}},
        {{"id", id},
         {"content", "<image>"},
         {"special", true},
         {"normalized", false},
         {"single_word", false},
         {"lstrip", false},
         {"rstrip", false}},
        {{"id", id + 1},
         {"content", "<video>"},
         {"special", true},
         {"normalized", false},
         {"single_word", false},
         {"lstrip", false},
         {"rstrip", false}},
    });

    return {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", added},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Metaspace"},
          {"replacement", "\xe2\x96\x81"},
          {"prepend_scheme", "first"},
          {"split", false}}},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single",
           {{{"SpecialToken", {{"id", "<s>"}, {"type_id", 0}}}},
            {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}}},
          {"special_tokens", {{"<s>", {{"id", "<s>"}, {"ids", {1}}, {"tokens", {"<s>"}}}}}}}},
        {"decoder",
         {{"type", "Sequence"},
          {"decoders",
           {{{"type", "Replace"}, {"pattern", {{"String", "\xe2\x96\x81"}}}, {"content", " "}},
            {{"type", "ByteFallback"}},
            {{"type", "Fuse"}},
            {{"type", "Strip"}, {"content", " "}, {"start", 1}, {"stop", 0}}}}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", "<unk>"},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", true},
          {"byte_fallback", true},
          {"ignore_merges", false},
          {"vocab", vocab},
          {"merges", {"h i", "\xe2\x96\x81 hi"}}}},
    };
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg, const char* expected_substr = nullptr) {
    try {
        fn();
    } catch (const std::invalid_argument& err) {
        if (expected_substr &&
            std::string_view(err.what()).find(expected_substr) == std::string_view::npos) {
            std::cerr << "FAIL (unexpected error '" << err.what() << "', expected '"
                      << expected_substr << "'): " << msg << '\n';
            std::exit(1);
        }
        return;
    }
    std::cerr << "FAIL (expected invalid_argument): " << msg << '\n';
    std::exit(1);
}

} // namespace

int main() {
    using trtmc::video_llava::Tokenizer;
    const auto base = make_minimal_tokenizer_json();
    Tokenizer tok(base.dump(), 512);

    // Prepend scheme "first": start-of-string gets ▁, after <image> does NOT.
    const auto ids_hi = tok.encode("hi");
    const auto ids_space_hi = tok.encode(" hi");
    const auto ids_after_img = tok.encode("<image>hi");
    require(ids_hi == std::vector<int32_t>({1, tok.id_for_token("\xe2\x96\x81hi")}),
            "start-of-string prepends metaspace");
    require(ids_space_hi == ids_hi, "leading space does not double-prepend metaspace");
    require(ids_after_img ==
                std::vector<int32_t>({1, tok.id_for_token("<image>"), tok.id_for_token("hi")}),
            "post-special segment does not prepend metaspace");
    require(tok.decode(ids_hi) == "hi", "decode strips single leading space");
    require(tok.decode(ids_after_img) == "hi", "decode skips special token");

    // Malformed UTF-8 must be rejected during encode.
    require_throws([&] { static_cast<void>(tok.encode("\xC0\xAF")); }, "overlong UTF-8 rejected");
    require_throws([&] { static_cast<void>(tok.encode("\xF0\x9F\x9A")); },
                   "truncated 4-byte UTF-8 rejected");

    // Byte fallback decoding: valid UTF-8 vs invalid byte sequence -> U+FFFD.
    const std::vector<int32_t> rocket{tok.id_for_token("<0xF0>"), tok.id_for_token("<0x9F>"),
                                      tok.id_for_token("<0x9A>"), tok.id_for_token("<0x80>")};
    require(tok.decode(rocket) == "\xF0\x9F\x9A\x80", "valid byte-fallback UTF-8 decoded");
    const std::vector<int32_t> bad_bytes{tok.id_for_token("<0xFF>"), tok.id_for_token("<0xFE>")};
    require(tok.decode(bad_bytes) == "\xef\xbf\xbd\xef\xbf\xbd",
            "invalid byte-fallback emits replacement chars");

    // Reject #version-free malformed merges and non-contiguous added IDs.
    {
        auto bad = base;
        bad["model"]["merges"] = {"#version: 0.2", "h i", "\xe2\x96\x81 hi"};
        Tokenizer with_header(bad.dump(), 512);
        require(with_header.encode("hi") == ids_hi, "#version merge header skipped");
    }
    {
        auto bad = base;
        bad["model"]["merges"] = Json::array({Json::array({"h", "i"})});
        require_throws([&] { Tokenizer t(bad.dump(), 512); }, "non-string merge rejected",
                       "uniform string pairs");
    }
    {
        auto bad = base;
        bad["pre_tokenizer"]["prepend_scheme"] = "always";
        require_throws([&] { Tokenizer t(bad.dump(), 512); }, "wrong prepend_scheme rejected");
    }
    {
        auto bad = base;
        bad["added_tokens"][3]["id"] = 400;
        require_throws([&] { Tokenizer t(bad.dump(), 512); }, "non-contiguous added id rejected");
    }
    {
        auto bad = base;
        const auto ff_id = bad["model"]["vocab"].at("<0xFF>");
        bad["model"]["vocab"].erase("<0xFF>");
        bad["model"]["vocab"]["<unused_ff>"] = ff_id;
        require_throws([&] { Tokenizer t(bad.dump(), 512); }, "missing byte fallback rejected",
                       "byte-fallback");
    }
    return 0;
}

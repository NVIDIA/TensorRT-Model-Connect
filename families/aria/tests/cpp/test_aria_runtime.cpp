/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Host-only C++ unit tests for Aria tokenizer, image preprocessing, prompt formatting, and sampler.

#include "families/aria/runtime/image_preprocess.h"
#include "families/aria/runtime/prompt.h"
#include "families/aria/runtime/sampler.h"
#include "families/aria/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace trtmc::aria;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++g_failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::cerr << "FAIL (did not throw): " << msg << '\n';
        ++g_failures;
    } catch (const std::exception&) {
    }
}

Json make_minimal_tokenizer_json() {
    Json vocab = Json::object();
    int32_t next_id = 0;
    auto add_v = [&](const std::string& tok) -> int32_t {
        if (vocab.contains(tok))
            return vocab.at(tok).get<int32_t>();
        const int32_t id = next_id++;
        vocab[tok] = id;
        return id;
    };

    const int32_t unk_id = add_v("<unk>");
    const int32_t bos_id = add_v("<|startoftext|>");
    const int32_t eos_id = add_v("<|endoftext|>");
    const int32_t img_id = add_v("<|img|>");
    const int32_t fim_pre_id = add_v("<fim_prefix>");
    const int32_t fim_suf_id = add_v("<fim_suffix>");
    const int32_t dig0_id = add_v("0");
    const int32_t dig1_id = add_v("1");
    add_v("\xE2\x96\x81"); // ▁
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        add_v(buf);
    }
    for (const char* s : {"a",
                          "b",
                          "c",
                          "h",
                          "i",
                          "<",
                          "|",
                          "m",
                          "_",
                          "s",
                          "t",
                          "r",
                          "e",
                          "n",
                          "d",
                          ">",
                          "u",
                          "o",
                          "\n",
                          "\xE2\x96\x81"
                          "a",
                          "\xE2\x96\x81"
                          "b",
                          "\xE2\x96\x81"
                          "hi",
                          "\xE2\x96\x81"
                          "h"}) {
        add_v(s);
    }

    auto added_entry = [](int32_t id, const std::string& content, bool special) {
        return Json{{"id", id},          {"content", content}, {"single_word", false},
                    {"lstrip", false},   {"rstrip", false},    {"normalized", false},
                    {"special", special}};
    };

    const int32_t pad_id = next_id; // Extra added token beyond base vocab (like <pad>=100352)
    return Json{
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", Json::array({
                             added_entry(unk_id, "<unk>", true),
                             added_entry(bos_id, "<|startoftext|>", true),
                             added_entry(eos_id, "<|endoftext|>", true),
                             added_entry(img_id, "<|img|>", true),
                             added_entry(fim_pre_id, "<fim_prefix>", false),
                             added_entry(fim_suf_id, "<fim_suffix>", false),
                             added_entry(dig0_id, "0", false),
                             added_entry(dig1_id, "1", false),
                             added_entry(pad_id, "<pad>", true),
                         })},
        {"normalizer",
         {{"type", "Sequence"},
          {"normalizers",
           Json::array({
               {{"type", "Prepend"}, {"prepend", "\xE2\x96\x81"}},
               {{"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", "\xE2\x96\x81"}},
           })}}},
        {"pre_tokenizer", nullptr},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single", Json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}})},
          {"pair", Json::array()},
          {"special_tokens", Json::object()}}},
        {"decoder",
         {{"type", "Sequence"},
          {"decoders",
           Json::array({
               {{"type", "Replace"}, {"pattern", {{"String", "\xE2\x96\x81"}}}, {"content", " "}},
               {{"type", "ByteFallback"}},
               {{"type", "Fuse"}},
               {{"type", "Strip"}, {"content", " "}, {"start", 1}, {"stop", 0}},
           })}}},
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
          {"merges", Json::array({
                         Json::array({"\xE2\x96\x81", "a"}),
                         Json::array({"\xE2\x96\x81", "b"}),
                         Json::array({"\xE2\x96\x81", "h"}),
                         Json::array({"\xE2\x96\x81"
                                      "h",
                                      "i"}),
                     })}}},
    };
}

void test_tokenizer() {
    const std::string dump = make_minimal_tokenizer_json().dump();
    auto tok = CreateTokenizer(dump.data(), dump.size());
    check(tok != nullptr, "tokenizer constructs");

    // Added tokens split before normalization; each non-added segment gets Prepended ▁.
    const auto ids = tok->encode("a<|img|>b");
    check(ids.size() == 3, "a<|img|>b produces 3 tokens");
    if (ids.size() == 3) {
        check(ids[0] == tok->id_for_token("\xE2\x96\x81"
                                          "a"),
              "segment before added token prepends ▁");
        check(ids[1] == tok->id_for_token("<|img|>"), "added token matched verbatim");
        check(ids[2] == tok->id_for_token("\xE2\x96\x81"
                                          "b"),
              "segment after added token prepends ▁");
    }
    check(tok->decode(ids, true) == "a b",
          "decode skips special <|img|> and strips 1 leading space");

    // Non-special added tokens (digits) split without merging into BPE.
    const auto dig_ids = tok->encode("hi 01");
    check(dig_ids.size() == 4, "hi 01 -> [▁hi, ▁, 0, 1]");
    if (dig_ids.size() == 4) {
        check(dig_ids[0] == tok->id_for_token("\xE2\x96\x81"
                                              "hi"),
              "BPE merge ▁+h+i");
        check(dig_ids[2] == tok->id_for_token("0") && dig_ids[3] == tok->id_for_token("1"),
              "non-special added digits preserved");
    }

    // Byte fallback on unknown UTF-8 and malformed UTF-8 (whole-run ByteFallback semantics).
    const std::string bad_utf8("\xFF\xFE", 2);
    const auto bad_ids = tok->encode(bad_utf8);
    check(bad_ids.size() == 3, "malformed UTF-8 falls back to byte tokens after ▁");
    check(tok->decode(bad_ids, true) == "\xEF\xBF\xBD\xEF\xBF\xBD",
          "malformed UTF-8 decodes to replacement chars");
    // Adjacent valid+invalid byte tokens <0x61><0xFF> both become U+FFFD (matches HF ByteFallback).
    const std::vector<int32_t> mixed_bytes{tok->id_for_token("<0x61>"),
                                           tok->id_for_token("<0xFF>")};
    check(tok->decode(mixed_bytes, true) == "\xEF\xBF\xBD\xEF\xBF\xBD",
          "ByteFallback replaces entire invalid byte run with U+FFFD per byte");
    // Valid multi-byte UTF-8 run <0xC3><0xA9> decodes cleanly to U+00E9.
    const std::vector<int32_t> valid_utf8_bytes{tok->id_for_token("<0xC3>"),
                                                tok->id_for_token("<0xA9>")};
    check(tok->decode(valid_utf8_bytes, true) == "\xC3\xA9",
          "ByteFallback decodes valid multi-byte UTF-8 run");

    // Token budget enforcement.
    expect_throws([&] { tok->encode("hi 01", 2); }, "encode enforces max_tokens budget");

    // Schema rejection tests.
    auto bad_ver = make_minimal_tokenizer_json();
    bad_ver["version"] = "2.0";
    const std::string bad_ver_s = bad_ver.dump();
    expect_throws([&] { CreateTokenizer(bad_ver_s.data(), bad_ver_s.size()); },
                  "rejects version != 1.0");

    auto mixed_merges = make_minimal_tokenizer_json();
    mixed_merges["model"]["merges"].push_back("\xE2\x96\x81 a");
    const std::string mixed_s = mixed_merges.dump();
    expect_throws([&] { CreateTokenizer(mixed_s.data(), mixed_s.size()); },
                  "rejects mixed pair and string merges");

    auto missing_byte = make_minimal_tokenizer_json();
    const int32_t byte0_id = missing_byte["model"]["vocab"]["<0x00>"].get<int32_t>();
    missing_byte["model"]["vocab"].erase("<0x00>");
    missing_byte["model"]["vocab"]["<not_byte_0>"] = byte0_id;
    const std::string mb_s = missing_byte.dump();
    bool saw_missing_byte = false;
    try {
        CreateTokenizer(mb_s.data(), mb_s.size());
    } catch (const std::invalid_argument& err) {
        saw_missing_byte = std::string(err.what()).find("byte-fallback") != std::string::npos ||
                           std::string(err.what()).find("byte") != std::string::npos;
    }
    check(saw_missing_byte, "rejects missing byte-fallback token with contiguous vocab");

    auto dup_merge = make_minimal_tokenizer_json();
    dup_merge["model"]["merges"].push_back(Json::array({"\xE2\x96\x81", "a"}));
    const std::string dup_s = dup_merge.dump();
    expect_throws([&] { CreateTokenizer(dup_s.data(), dup_s.size()); },
                  "rejects duplicate merge pair");
}

void test_image_preprocess() {
    ImageProcessorConfig cfg;
    cfg.max_image_size = 56;
    cfg.min_image_size = 28;
    cfg.patch_size = 14;
    cfg.patches_per_side = 4;
    cfg.patch_grid_side = 4;
    cfg.tokens_per_image = 4;
    cfg.mean = {0.5F, 0.5F, 0.5F};
    cfg.stddev = {0.5F, 0.5F, 0.5F};
    cfg.bf16_coords = false;

    // 20x40 landscape -> resized to 28x56 (2x4 valid patches out of 4x4).
    std::vector<uint8_t> rgb(20U * 40U * 3U, 255);
    const auto out = preprocess_image(rgb.data(), 20, 40, cfg);
    check(out.resized_height == 28 && out.resized_width == 56, "landscape resize dimensions");
    check(out.pixel_values.size() == 3U * 56U * 56U, "pixel_values CHW size");
    check(out.patch_attention_mask.size() == 16U, "patch_attention_mask size");
    check(out.position_ids.size() == 16U, "position_ids size");
    if (out.pixel_values.size() == 3U * 56U * 56U) {
        // Valid top-left pixel (255 -> 1.0), padded bottom-left pixel (0 -> -1.0).
        check(std::abs(out.pixel_values[0] - 1.0F) < 1e-5F, "valid white pixel normalized to +1");
        check(std::abs(out.pixel_values[28 * 56] - (-1.0F)) < 1e-5F,
              "padded pixel normalized to -1");
    }
    // Patch mask: rows 0..1 valid (0.0), rows 2..3 masked (-inf).
    if (out.patch_attention_mask.size() == 16U && out.position_ids.size() == 16U) {
        for (int py = 0; py < 4; ++py) {
            for (int px = 0; px < 4; ++px) {
                const float m = out.patch_attention_mask[static_cast<std::size_t>(py * 4 + px)];
                const bool expect_valid = (py < 2);
                check(expect_valid ? (m == 0.0F) : (std::isinf(m) && m < 0.0F),
                      "patch_attention_mask validity");
                if (!expect_valid) {
                    check(out.position_ids[static_cast<std::size_t>(py * 4 + px)] == 0,
                          "masked patch position_id is 0");
                }
            }
        }
    }
    // Check non-finite / invalid config rejections.
    ImageProcessorConfig bad_cfg = cfg;
    bad_cfg.stddev = {0.0F, 0.5F, 0.5F};
    expect_throws([&] { preprocess_image(rgb.data(), 20, 40, bad_cfg); }, "rejects zero std");

    // Finite mean=-3e38 with std=0.5 overflows float32 normalization at pixel endpoints.
    ImageProcessorConfig overflow_cfg = cfg;
    overflow_cfg.mean = {-3.0e38F, 0.5F, 0.5F};
    overflow_cfg.stddev = {0.5F, 0.5F, 0.5F};
    expect_throws([&] { preprocess_image(rgb.data(), 20, 40, overflow_cfg); },
                  "rejects normalization endpoint float32 overflow");

    // Finite float32 mean=3.4e38, std=1.0 overflows BF16 when bf16_coords is true.
    ImageProcessorConfig bf16_overflow_cfg = cfg;
    bf16_overflow_cfg.bf16_coords = true;
    bf16_overflow_cfg.mean = {3.4e38F, 3.4e38F, 3.4e38F};
    bf16_overflow_cfg.stddev = {1.0F, 1.0F, 1.0F};
    expect_throws([&] { preprocess_image(rgb.data(), 20, 40, bf16_overflow_cfg); },
                  "rejects normalization endpoint BF16 overflow");
}

void test_prompt_and_sampler() {
    const std::string dump = make_minimal_tokenizer_json().dump();
    auto tok = CreateTokenizer(dump.data(), dump.size());

    ImageProcessorConfig pcfg;
    pcfg.max_image_size = 56;
    pcfg.min_image_size = 28;
    pcfg.patch_size = 14;
    pcfg.patches_per_side = 4;
    pcfg.patch_grid_side = 4;
    pcfg.tokens_per_image = 2;

    RequestContext ctx{pcfg, *tok, 128, static_cast<int32_t>(tok->vocab_size()),
                       tok->id_for_token("<|img|>")};

    std::vector<uint8_t> rgb(28U * 28U * 3U, 128);
    trtmc::internal::ImageView img{rgb.data(), rgb.size(), 28,
                                   28,         3,          trtmc::internal::ImageFormat::UInt8};
    std::vector<trtmc::internal::ImagesTextPart> parts{img, trtmc::internal::TextPartView{"hi"}};
    trtmc::internal::ImagesTextMessage msg{trtmc::internal::MessageRole::User,
                                           {parts.data(), parts.size()}};
    trtmc::internal::ImagesTextToTextRequest req{{&msg, 1}, {}};
    const auto prepared = prepare_request(req, {}, ctx);
    check(prepared.images.size() == 1, "1 image preprocessed");
    int img_tokens = 0;
    for (int32_t id : prepared.input_ids)
        img_tokens += (id == ctx.image_token_id);
    check(img_tokens == 2, "image expanded to tokens_per_image=2 placeholders");

    // Reject reserved <|img|> in text part.
    std::vector<trtmc::internal::ImagesTextPart> bad_parts{
        trtmc::internal::TextPartView{"hi <|img|>"}};
    trtmc::internal::ImagesTextMessage bad_msg{trtmc::internal::MessageRole::User,
                                               {bad_parts.data(), bad_parts.size()}};
    trtmc::internal::ImagesTextToTextRequest bad_req{{&bad_msg, 1}, {}};
    expect_throws([&] { prepare_request(bad_req, {}, ctx); },
                  "rejects literal <|img|> in user text");

    // Reject <pad> token whose ID == base vocab_size (out of decoder embedding table).
    std::vector<trtmc::internal::ImagesTextPart> pad_parts{trtmc::internal::TextPartView{"<pad>"}};
    trtmc::internal::ImagesTextMessage pad_msg{trtmc::internal::MessageRole::User,
                                               {pad_parts.data(), pad_parts.size()}};
    trtmc::internal::ImagesTextToTextRequest pad_req{{&pad_msg, 1}, {}};
    expect_throws([&] { prepare_request(pad_req, {}, ctx); },
                  "rejects out-of-vocab <pad> token ID");

    // Reject oversized image count BEFORE image preprocessing (passing null data proves early
    // check).
    ImageProcessorConfig tight_cfg = pcfg;
    tight_cfg.tokens_per_image = 64;
    RequestContext tight_ctx{tight_cfg, *tok, 100, static_cast<int32_t>(tok->vocab_size()),
                             tok->id_for_token("<|img|>")};
    trtmc::internal::ImageView null_img{nullptr, 0, 0, 0, 3, trtmc::internal::ImageFormat::UInt8};
    // Put null_img first so the capacity check must reject before any image preprocessing runs.
    std::vector<trtmc::internal::ImagesTextPart> too_many{null_img, img};
    trtmc::internal::ImagesTextMessage too_many_msg{trtmc::internal::MessageRole::User,
                                                    {too_many.data(), too_many.size()}};
    trtmc::internal::ImagesTextToTextRequest too_many_req{{&too_many_msg, 1}, {}};
    bool rejected_capacity = false;
    try {
        prepare_request(too_many_req, {}, tight_ctx);
    } catch (const std::invalid_argument& err) {
        rejected_capacity = std::string(err.what()).find("capacity") != std::string::npos;
    }
    check(rejected_capacity, "rejects excess images before copying/preprocessing them");

    // Reject huge segment early in tokenizer before BPE allocation.
    const std::string huge_text(10000, 'a');
    expect_throws([&] { tok->encode(huge_text, 4); }, "tokenizer rejects oversized segment early");
    check(tok->total_vocab_size() == tok->vocab_size() + 1,
          "total_vocab_size includes extra <pad>");

    // Extra added token longer than any base vocab entry must update max_token_bytes().
    auto long_added = make_minimal_tokenizer_json();
    const std::string long_tok = "<|very_long_added_only_token_for_budget_check|>";
    const int32_t next_extra = static_cast<int32_t>(long_added["model"]["vocab"].size()) + 1;
    long_added["added_tokens"].push_back({{"id", next_extra},
                                          {"content", long_tok},
                                          {"single_word", false},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", false},
                                          {"special", false}});
    const std::string long_dump = long_added.dump();
    auto long_tok_inst = CreateTokenizer(long_dump.data(), long_dump.size());
    check(long_tok_inst->max_token_bytes() >= long_tok.size(),
          "max_token_bytes includes extra added tokens");

    // Nested added tokens ("a", "aa", "aaa") resolve leftmost-longest with bounded memory.
    auto nested = make_minimal_tokenizer_json();
    int32_t nested_id = static_cast<int32_t>(nested["model"]["vocab"].size()) + 1;
    for (const char* pat : {"aa", "aaa"}) {
        nested["added_tokens"].push_back({{"id", nested_id++},
                                          {"content", pat},
                                          {"single_word", false},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", false},
                                          {"special", false}});
    }
    const std::string nested_dump = nested.dump();
    auto nested_tok = CreateTokenizer(nested_dump.data(), nested_dump.size());
    const auto nested_ids = nested_tok->encode("aaaaa");
    check(nested_ids.size() == 2 && nested_ids[0] == nested_tok->id_for_token("aaa") &&
              nested_ids[1] == nested_tok->id_for_token("aa"),
          "nested added tokens resolve leftmost-longest (aaa + aa)");

    // Reject oversized prompt text before decoding/preprocessing any attached image.
    std::vector<trtmc::internal::ImagesTextPart> over_text{
        null_img, trtmc::internal::TextPartView{huge_text}};
    trtmc::internal::ImagesTextMessage over_msg{trtmc::internal::MessageRole::User,
                                                {over_text.data(), over_text.size()}};
    trtmc::internal::ImagesTextToTextRequest over_req{{&over_msg, 1}, {}};
    bool rejected_text_first = false;
    try {
        prepare_request(over_req, {}, ctx);
    } catch (const std::invalid_argument& err) {
        rejected_text_first = std::string(err.what()).find("capacity") != std::string::npos ||
                              std::string(err.what()).find("budget") != std::string::npos;
    }
    check(rejected_text_first, "rejects oversized prompt text before preprocessing images");

    // Reject non-finite Float32 pixels.
    std::vector<float> nan_px(4U * 4U * 3U, std::numeric_limits<float>::quiet_NaN());
    trtmc::internal::ImageView nan_img{nan_px.data(),
                                       nan_px.size() * sizeof(float),
                                       4,
                                       4,
                                       3,
                                       trtmc::internal::ImageFormat::Float32};
    expect_throws([&] { image_to_rgb8(nan_img); }, "rejects NaN Float32 pixels");

    // Sampler tests: greedy, top_k=0 full vocab, non-finite logits rejected.
    Sampler greedy(SamplingConfig{1.0, 1, 1.0, 42});
    check(greedy.sample({-1.0F, 3.5F, 2.0F}) == 1, "greedy picks argmax");
    expect_throws([&] { greedy.sample({1.0F, std::numeric_limits<float>::infinity()}); },
                  "sampler rejects non-finite logits");
    expect_throws([&] { Sampler(SamplingConfig{1.0, 1, 0.0, 0}); }, "sampler rejects top_p=0");

    // top_k=0 samples across the entire vocabulary (must be able to select index > 1).
    Sampler full_vocab(SamplingConfig{10.0, 0, 1.0, 7});
    bool saw_high_index = false;
    std::vector<float> flat(32, 0.0F);
    for (int i = 0; i < 64; ++i) {
        if (full_vocab.sample(flat) >= 16) {
            saw_high_index = true;
            break;
        }
    }
    check(saw_high_index, "top_k=0 samples across full vocabulary");

    // top_p < 1.0 with default top_k=1 uses full-vocabulary nucleus rather than greedy argmax.
    Sampler nucleus_default_k(SamplingConfig{1.0, 1, 0.9, 123});
    bool saw_non_zero_nucleus = false;
    std::vector<float> tied_three{1.0F, 1.0F, 1.0F};
    for (int i = 0; i < 64; ++i) {
        if (nucleus_default_k.sample(tied_three) != 0) {
            saw_non_zero_nucleus = true;
            break;
        }
    }
    check(saw_non_zero_nucleus, "top_p alone (default top_k=1) samples across nucleus");

    // Default top_k=1 and top_p=1.0 remains strictly greedy argmax.
    Sampler default_greedy(SamplingConfig{1.0, 1, 1.0, 123});
    bool always_zero = true;
    for (int i = 0; i < 16; ++i) {
        if (default_greedy.sample(tied_three) != 0)
            always_zero = false;
    }
    check(always_zero, "default top_k=1 and top_p=1.0 stays greedy argmax");

    // Two samplers with the same explicit seed replay identical stochastic token sequences.
    const SamplingConfig seeded_cfg{1.0, 1, 0.9, 12345};
    Sampler seeded_a(seeded_cfg);
    Sampler seeded_b(seeded_cfg);
    const std::vector<float> four_equal{1.0F, 1.0F, 1.0F, 1.0F};
    std::vector<int32_t> seq_a;
    std::vector<int32_t> seq_b;
    seq_a.reserve(32);
    seq_b.reserve(32);
    bool saw_variation = false;
    for (int i = 0; i < 32; ++i) {
        seq_a.push_back(seeded_a.sample(four_equal));
        seq_b.push_back(seeded_b.sample(four_equal));
        if (seq_a.back() != seq_a.front())
            saw_variation = true;
    }
    check(seq_a == seq_b, "same explicit seed reproduces identical stochastic sequence");
    check(saw_variation, "seeded nucleus sampling produces non-constant draws");
}

} // namespace

int main() {
    test_tokenizer();
    test_image_preprocess();
    test_prompt_and_sampler();
    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All Aria runtime unit tests passed.\n";
    return 0;
}

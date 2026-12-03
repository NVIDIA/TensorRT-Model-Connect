/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bridgetower/runtime/image_preprocess.h"
#include "families/bridgetower/runtime/normalize.h"
#include "families/bridgetower/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("test_bridgetower_runtime FAILED: " + message);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const std::string& message, const std::string& expected_substr = "") {
    bool threw = false;
    std::string caught;
    try {
        fn();
    } catch (const std::exception& error) {
        threw = true;
        caught = error.what();
    }
    check(threw, "expected exception: " + message);
    if (!expected_substr.empty()) {
        check(caught.find(expected_substr) != std::string::npos,
              message + " threw unexpected message: " + caught);
    }
}

std::vector<float> make_lcg_image(std::int32_t h, std::int32_t w, std::uint32_t seed) {
    std::uint32_t state = seed;
    std::vector<float> pixels(static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 3U);
    for (float& value : pixels) {
        state = state * 1664525U + 1013904223U;
        value = static_cast<float>((state >> 24U) & 0xFFU) / 255.0F;
    }
    return pixels;
}

void test_image_preprocess_golden(const std::string& golden_path) {
    std::ifstream in(golden_path);
    check(static_cast<bool>(in), "failed to open golden json: " + golden_path);
    const auto doc = nlohmann::json::parse(in);
    for (const auto& entry : doc.at("cases")) {
        const auto name = entry.at("name").get<std::string>();
        const auto h = entry.at("height").get<std::int32_t>();
        const auto w = entry.at("width").get<std::int32_t>();
        const auto seed = entry.at("seed").get<std::uint32_t>();
        trtmc::bridgetower::PreprocessConfig cfg;
        cfg.shortest_edge = entry.at("shortest_edge").get<std::int32_t>();
        cfg.crop_size = entry.at("crop_size").get<std::int32_t>();
        cfg.size_divisor = entry.at("size_divisor").get<std::int32_t>();
        const auto pixels = make_lcg_image(h, w, seed);
        const auto actual = trtmc::bridgetower::preprocess_image(pixels.data(), h, w, cfg);
        const std::size_t plane =
            static_cast<std::size_t>(cfg.crop_size) * static_cast<std::size_t>(cfg.crop_size);
        check(actual.size() == 3U * plane, name + " output size mismatch");
        float worst = 0.0F;
        for (const auto& sample : entry.at("samples")) {
            const auto c = sample.at(0).get<std::size_t>();
            const auto y = sample.at(1).get<std::size_t>();
            const auto x = sample.at(2).get<std::size_t>();
            const auto expected = sample.at(3).get<float>();
            const float got = actual[c * plane + y * static_cast<std::size_t>(cfg.crop_size) + x];
            check(std::isfinite(got) && std::isfinite(expected), name + " non-finite pixel sample");
            const float diff = std::abs(got - expected);
            check(std::isfinite(diff), name + " non-finite pixel difference");
            worst = std::max(worst, diff);
        }
        check(worst <= 1e-6F, name + " pixel mismatch: max abs diff = " + std::to_string(worst));
    }

    // Reject NaN/Inf pixel inputs and invalid configs.
    auto bad_img = make_lcg_image(32, 32, 1U);
    bad_img[5] = std::numeric_limits<float>::quiet_NaN();
    trtmc::bridgetower::PreprocessConfig cfg;
    expect_throws([&] { trtmc::bridgetower::preprocess_image(bad_img.data(), 32, 32, cfg); },
                  "NaN image sample");
    bad_img[5] = std::numeric_limits<float>::infinity();
    expect_throws([&] { trtmc::bridgetower::preprocess_image(bad_img.data(), 32, 32, cfg); },
                  "Inf image sample");
    bad_img[5] = -0.01F;
    expect_throws([&] { trtmc::bridgetower::preprocess_image(bad_img.data(), 32, 32, cfg); },
                  "negative image sample");
    bad_img[5] = 1.01F;
    expect_throws([&] { trtmc::bridgetower::preprocess_image(bad_img.data(), 32, 32, cfg); },
                  "above-1 image sample");
    auto bad_cfg = cfg;
    bad_cfg.resample = 2;
    auto ok_img = make_lcg_image(32, 32, 2U);
    expect_throws([&] { trtmc::bridgetower::preprocess_image(ok_img.data(), 32, 32, bad_cfg); },
                  "non-bicubic resample");
}

std::string utf8_from_cp(std::uint32_t cp) {
    std::string out;
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | ((cp >> 6U) & 0x1FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return out;
}

nlohmann::json make_minimal_tokenizer_json() {
    nlohmann::json vocab = nlohmann::json::object();
    vocab["<s>"] = 0;
    vocab["<pad>"] = 1;
    vocab["</s>"] = 2;
    vocab["<unk>"] = 3;
    std::int32_t next_id = 4;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool literal = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const std::uint32_t cp = static_cast<std::uint32_t>(literal ? b : extra++);
        vocab[utf8_from_cp(cp)] = next_id++;
    }
    vocab["ca"] = next_id++;
    vocab["cat"] = next_id++;
    const std::string g_space = utf8_from_cp(288U); // Ġ
    vocab[g_space + "c"] = next_id++;
    vocab[g_space + "ca"] = next_id++;
    vocab[g_space + "car"] = next_id++;
    const std::int32_t mask_id = next_id++;
    vocab["<mask>"] = mask_id;

    return {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}}},
        {"post_processor",
         {{"type", "RobertaProcessing"},
          {"cls", {"<s>", 0}},
          {"sep", {"</s>", 2}},
          {"trim_offsets", true},
          {"add_prefix_space", false}}},
        {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}}},
        {"added_tokens",
         {{{"id", 0},
           {"special", true},
           {"content", "<s>"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", true}},
          {{"id", 1},
           {"special", true},
           {"content", "<pad>"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", true}},
          {{"id", 2},
           {"special", true},
           {"content", "</s>"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", true}},
          {{"id", 3},
           {"special", true},
           {"content", "<unk>"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", true}},
          {{"id", mask_id},
           {"special", true},
           {"content", "<mask>"},
           {"single_word", false},
           {"lstrip", true},
           {"rstrip", false},
           {"normalized", true}}}},
        {"model",
         {{"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", false},
          {"vocab", vocab},
          {"merges", {g_space + " c", g_space + "c a", g_space + "ca r", "c a", "ca t"}}}},
    };
}

void test_tokenizer_and_position_ids() {
    const auto doc = make_minimal_tokenizer_json();
    const trtmc::bridgetower::Tokenizer tok(doc.dump());
    check(tok.cls_id() == 0 && tok.sep_id() == 2, "cls/sep ids");

    // Empty text -> [<s>, </s>]
    const auto empty_ids = tok.encode("", 16);
    check(empty_ids == std::vector<std::int32_t>({0, 2}), "empty text encoding");

    // Regular BPE merge: "cat car" -> [<s>, "cat", "Ġcar", </s>]
    const auto cat_car = tok.encode("cat car", 16);
    const auto cat_id = doc.at("model").at("vocab").at("cat").get<std::int32_t>();
    const auto gcar_id =
        doc.at("model").at("vocab").at(utf8_from_cp(288U) + "car").get<std::int32_t>();
    check(cat_car == std::vector<std::int32_t>({0, cat_id, gcar_id, 2}), "cat car BPE merges");

    // lstrip on <mask>: "cat   <mask> car" consumes whitespace before <mask>.
    const auto mask_id = doc.at("model").at("vocab").at("<mask>").get<std::int32_t>();
    const auto masked = tok.encode("cat   <mask> car", 16);
    check(masked == std::vector<std::int32_t>({0, cat_id, mask_id, gcar_id, 2}),
          "lstrip whitespace before <mask>");

    // Regression: 65,536 leading spaces absorbed by lstrip on <mask> need only 3 tokens.
    const std::string long_ws_mask = std::string(65536U, ' ') + "<mask>";
    const auto long_ws_ids = tok.encode(long_ws_mask, 3);
    check(long_ws_ids == std::vector<std::int32_t>({0, mask_id, 2}),
          "lstrip long whitespace before <mask> fits 3-token budget");

    // Budget exceeded throws cleanly.
    expect_throws([&] { tok.encode("cat car", 3); }, "exceeds max_tokens", "max_sequence_length");

    // Malformed UTF-8 throws cleanly.
    const std::string bad_utf8("\xC3\x28", 2);
    expect_throws([&] { tok.encode(bad_utf8, 16); }, "malformed UTF-8", "UTF-8");

    const auto a_id = doc.at("model").at("vocab").at("a").get<std::int32_t>();
    const auto s_id = doc.at("model").at("vocab").at("s").get<std::int32_t>();
    const auto k_id = doc.at("model").at("vocab").at("k").get<std::int32_t>();
    const auto gt_id = doc.at("model").at("vocab").at(">").get<std::int32_t>();

    // Leftmost-longest literal added token wins BEFORE lstrip expands whitespace.
    auto competing_doc = doc;
    const auto space_m_id = static_cast<std::int32_t>(competing_doc["model"]["vocab"].size());
    competing_doc["model"]["vocab"][" <m"] = space_m_id;
    competing_doc["added_tokens"].push_back({{"id", space_m_id},
                                             {"special", true},
                                             {"content", " <m"},
                                             {"single_word", false},
                                             {"lstrip", false},
                                             {"rstrip", false},
                                             {"normalized", true}});
    const trtmc::bridgetower::Tokenizer competing_tok(competing_doc.dump());
    const auto competing_ids = competing_tok.encode(" <mask>", 16);
    check(competing_ids == std::vector<std::int32_t>({0, space_m_id, a_id, s_id, k_id, gt_id, 2}),
          "leftmost literal added token ' <m' must win over lstrip '<mask>' and keep 'ask>'");

    // Non-normalized added tokens are extracted before normalized ones (even when shorter).
    auto norm_doc = doc;
    const auto non_norm_id = static_cast<std::int32_t>(norm_doc["model"]["vocab"].size());
    norm_doc["model"]["vocab"]["<m"] = non_norm_id;
    norm_doc["added_tokens"].push_back({{"id", non_norm_id},
                                        {"special", true},
                                        {"content", "<m"},
                                        {"single_word", false},
                                        {"lstrip", false},
                                        {"rstrip", false},
                                        {"normalized", false}});
    const trtmc::bridgetower::Tokenizer norm_tok(norm_doc.dump());
    const auto norm_ids = norm_tok.encode("<mask>", 16);
    check(norm_ids == std::vector<std::int32_t>({0, non_norm_id, a_id, s_id, k_id, gt_id, 2}),
          "non-normalized added token '<m' must win over normalized '<mask>' and keep 'ask>'");

    // Whitespace-only added tokens are rejected at load time.
    auto ws_doc = doc;
    const auto ws_tok_id = static_cast<std::int32_t>(ws_doc["model"]["vocab"].size());
    ws_doc["model"]["vocab"][" "] = ws_tok_id;
    ws_doc["added_tokens"].push_back({{"id", ws_tok_id},
                                      {"special", true},
                                      {"content", " "},
                                      {"single_word", false},
                                      {"lstrip", true},
                                      {"rstrip", false},
                                      {"normalized", true}});
    expect_throws([&] { (void)trtmc::bridgetower::Tokenizer{ws_doc.dump()}; },
                  "whitespace-only added token", "whitespace-only");

    // rstrip on an earlier added token must not consume leading space of a later literal token.
    auto rstrip_doc = doc;
    const auto tok_a_id = static_cast<std::int32_t>(rstrip_doc["model"]["vocab"].size());
    const auto tok_b_id = tok_a_id + 1;
    rstrip_doc["model"]["vocab"]["<a>"] = tok_a_id;
    rstrip_doc["model"]["vocab"][" <b>"] = tok_b_id;
    rstrip_doc["added_tokens"].push_back({{"id", tok_a_id},
                                          {"special", true},
                                          {"content", "<a>"},
                                          {"single_word", false},
                                          {"lstrip", false},
                                          {"rstrip", true},
                                          {"normalized", true}});
    rstrip_doc["added_tokens"].push_back({{"id", tok_b_id},
                                          {"special", true},
                                          {"content", " <b>"},
                                          {"single_word", false},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", true}});
    const trtmc::bridgetower::Tokenizer rstrip_tok(rstrip_doc.dump());
    check(rstrip_tok.encode("<a> <b>", 16) == std::vector<std::int32_t>({0, tok_a_id, tok_b_id, 2}),
          "rstrip must not consume space owned by subsequent literal added token ' <b>'");

    // Duplicate JSON key on an otherwise-valid tokenizer document throws duplicate-key error.
    const std::string valid_dump = doc.dump();
    check(!valid_dump.empty() && valid_dump[0] == '{', "valid dump starts with {");
    const std::string dup_dump = "{\"version\":\"1.0\"," + valid_dump.substr(1);
    expect_throws([&] { (void)trtmc::bridgetower::Tokenizer{dup_dump}; }, "duplicate JSON key",
                  "duplicate JSON key");

    // Mixed string/pair merges on an otherwise-valid tokenizer document throws mixed-format error.
    auto bad_merges = doc;
    bad_merges["model"]["merges"][0] = nlohmann::json::array({utf8_from_cp(288U), "c"});
    expect_throws([&] { trtmc::bridgetower::Tokenizer(bad_merges.dump()); }, "mixed merges",
                  "mixes");

    // RoBERTa position IDs: non-pad tokens increment from pad_id + 1; pad stays pad_id.
    const auto pos = trtmc::bridgetower::make_position_ids({0, 10, 1, 20, 2}, 1);
    check(pos == std::vector<std::int32_t>({2, 3, 1, 4, 5}), "RoBERTa position_ids");
}

void test_image_preprocess_rgb8_rounding_contract() {
    // Decoded RGB8 contract: nearest-byte rounding preserves every decoded k/255.0F byte level
    // and maps off-grid 0.5F to byte 128 (matching the 128/255.0F RGB8 control, not 127/255.0F).
    trtmc::bridgetower::PreprocessConfig cfg;
    cfg.shortest_edge = 16;
    cfg.crop_size = 16;
    cfg.size_divisor = 1;
    cfg.rescale_factor = 1.0F / 255.0F;
    cfg.image_mean = {0.0F, 0.0F, 0.0F};
    cfg.image_std = {1.0F, 1.0F, 1.0F};

    // 1. All 256 decoded RGB8 levels k/255.0F round-trip exactly without truncation loss.
    std::vector<float> ramp(16U * 16U * 3U, 0.0F);
    for (std::size_t k = 0; k < 256U; ++k) {
        const float v = static_cast<float>(k) / 255.0F;
        ramp[k * 3U + 0U] = v;
        ramp[k * 3U + 1U] = v;
        ramp[k * 3U + 2U] = v;
    }
    const auto ramp_out = trtmc::bridgetower::preprocess_image(ramp.data(), 16, 16, cfg);
    for (std::size_t k = 0; k < 256U; ++k) {
        const float expected = static_cast<float>(k) / 255.0F;
        check(std::abs(ramp_out[k] - expected) <= 1e-6F,
              "RGB8 level round-trip mismatch at k=" + std::to_string(k));
    }

    // 2. Off-grid 0.5F matches decoded RGB8 128/255.0F control, and 0.7F (slightly below 0.7,
    //    so 0.7F * 255 in double = 178.499997) rounds to its true nearest byte 178, not 179.
    const std::vector<float> half_img(16U * 16U * 3U, 0.5F);
    const std::vector<float> ctrl_128(16U * 16U * 3U, 128.0F / 255.0F);
    const std::vector<float> ctrl_127(16U * 16U * 3U, 127.0F / 255.0F);
    const auto out_half = trtmc::bridgetower::preprocess_image(half_img.data(), 16, 16, cfg);
    const auto out_128 = trtmc::bridgetower::preprocess_image(ctrl_128.data(), 16, 16, cfg);
    const auto out_127 = trtmc::bridgetower::preprocess_image(ctrl_127.data(), 16, 16, cfg);
    check(std::abs(out_half[0] - out_128[0]) <= 1e-6F, "0.5F must match 128/255 RGB8 control");
    check(std::abs(out_half[0] - out_127[0]) > 1e-3F, "0.5F must differ from 127/255 truncation");

    const std::vector<float> img_07(16U * 16U * 3U, 0.7F);
    const std::vector<float> ctrl_178(16U * 16U * 3U, 178.0F / 255.0F);
    const auto out_07 = trtmc::bridgetower::preprocess_image(img_07.data(), 16, 16, cfg);
    const auto out_178 = trtmc::bridgetower::preprocess_image(ctrl_178.data(), 16, 16, cfg);
    check(std::abs(out_07[0] - out_178[0]) <= 1e-6F, "0.7F must round to nearest byte 178");
}

void test_l2_normalize_precision() {
    // Regression test: naive float32 squaring overflows at 1e20 (1e40 > FLT_MAX) and underflows
    // at 1e-30 (1e-60 == 0 in float32). Scaled FP64 normalization handles both accurately.
    const std::vector<float> huge = {3.0e20F, 4.0e20F};
    const auto norm_huge = trtmc::bridgetower::l2_normalize_fp64(huge.data(), huge.size());
    check(std::abs(norm_huge[0] - 0.6F) <= 1e-6F && std::abs(norm_huge[1] - 0.8F) <= 1e-6F,
          "l2_normalize huge values");

    const std::vector<float> tiny = {3.0e-30F, 4.0e-30F};
    const auto norm_tiny = trtmc::bridgetower::l2_normalize_fp64(tiny.data(), tiny.size());
    check(std::abs(norm_tiny[0] - 0.6F) <= 1e-6F && std::abs(norm_tiny[1] - 0.8F) <= 1e-6F,
          "l2_normalize tiny values");

    const std::vector<float> zero = {0.0F, 0.0F};
    expect_throws([&] { trtmc::bridgetower::l2_normalize_fp64(zero.data(), zero.size()); },
                  "zero norm rejected");
    const std::vector<float> nonfinite = {1.0F, std::numeric_limits<float>::quiet_NaN()};
    expect_throws(
        [&] { trtmc::bridgetower::l2_normalize_fp64(nonfinite.data(), nonfinite.size()); },
        "NaN embedding rejected");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " PILLOW_BICUBIC_GOLDEN_JSON\n";
        return 2;
    }
    try {
        test_image_preprocess_golden(argv[1]);
        test_image_preprocess_rgb8_rounding_contract();
        test_tokenizer_and_position_ids();
        test_l2_normalize_precision();
        std::cout << "test_bridgetower_runtime PASSED\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

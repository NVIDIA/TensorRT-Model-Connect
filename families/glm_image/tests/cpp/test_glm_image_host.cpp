/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/glm_image/runtime/ar_sampling.h"
#include "families/glm_image/runtime/glyph_tokenizer.h"
#include "families/glm_image/runtime/runtime_config.h"
#include "families/glm_image/runtime/scheduler.h"
#include "families/glm_image/runtime/tokenizer.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::glm_image;
using nlohmann::json;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++g_failures;
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& msg) {
    try {
        fn();
        std::cerr << "FAIL (expected throw): " << msg << '\n';
        ++g_failures;
    } catch (const std::exception&) {
    }
}

std::string make_byte_level_char(int b) {
    static const std::vector<std::string> table = [] {
        bool direct[256]{};
        for (int i = 33; i <= 126; ++i)
            direct[i] = true;
        for (int i = 161; i <= 172; ++i)
            direct[i] = true;
        for (int i = 174; i <= 255; ++i)
            direct[i] = true;
        std::vector<std::string> out(256);
        std::uint32_t extra = 0;
        for (int i = 0; i < 256; ++i) {
            const std::uint32_t cp = direct[i] ? static_cast<std::uint32_t>(i) : (256u + extra++);
            std::string s;
            if (cp < 0x80u) {
                s.push_back(static_cast<char>(cp));
            } else {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
            out[static_cast<std::size_t>(i)] = s;
        }
        return out;
    }();
    return table[static_cast<std::size_t>(b)];
}

json make_base_tokenizer_json(bool ignore_merges) {
    json vocab = json::object();
    for (int b = 0; b < 256; ++b)
        vocab[make_byte_level_char(b)] = b;
    // Extra merged tokens: "ab"=256, "bc"=257, "abc"=258, " a"=259
    vocab["ab"] = 256;
    vocab["bc"] = 257;
    vocab["abc"] = 258;
    vocab[make_byte_level_char(' ') + "a"] = 259;

    const std::string pattern =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    return json{
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers", json::array({
                                {{"type", "Split"},
                                 {"pattern", {{"Regex", pattern}}},
                                 {"behavior", "Isolated"},
                                 {"invert", false}},
                                {{"type", "ByteLevel"},
                                 {"add_prefix_space", false},
                                 {"trim_offsets", true},
                                 {"use_regex", false}},
                            })}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", ignore_merges},
          {"vocab", vocab},
          {"merges", json::array({"#version: 0.2", "b c", "a b", "a bc"})}}},
        {"added_tokens", json::array({
                             {{"id", 260},
                              {"content", "<sop>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", 261},
                              {"content", "<eop>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", 262},
                              {"content", "<|dit_token_16384|>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                         })},
    };
}

void test_tokenizer() {
    // ignore_merges=true takes whole vocabulary piece directly.
    const std::string j_ig = make_base_tokenizer_json(true).dump();
    GlmBpeTokenizer tok_ig(j_ig.data(), j_ig.size(), 300);
    check(tok_ig.encode("abc", 32) == std::vector<std::int32_t>{258},
          "ignore_merges=true selects whole word abc");
    check(tok_ig.encode(" a", 32) == std::vector<std::int32_t>{259},
          "ignore_merges=true selects whole piece ' a'");

    // ignore_merges=false follows merge ranks: (b,c)->257 then (a,bc)->258.
    const std::string j_no = make_base_tokenizer_json(false).dump();
    GlmBpeTokenizer tok_no(j_no.data(), j_no.size(), 300);
    check(tok_no.encode("abc", 32) == std::vector<std::int32_t>{258},
          "priority queue merges (b,c) then (a,bc) -> 258");
    // " a" has no merge rule, so with ignore_merges=false it stays two byte tokens.
    check(tok_no.encode(" a", 32) == std::vector<std::int32_t>{' ', 'a'},
          "ignore_merges=false does not bypass merges for ' a'");

    // Added tokens stay outside base BPE.
    const auto with_added = tok_ig.encode("abc<sop>16 16<eop><|dit_token_16384|>", 64);
    check(with_added.size() == 9 && with_added[0] == 258 && with_added[1] == 260 &&
              with_added[7] == 261 && with_added[8] == 262,
          "added tokens stay out of base BPE");

    // Pre-tokenizer splits: contractions (case-insensitive + Unicode long-s), apostrophe-led word,
    // 3-digit number chunks, trailing spaces, malformed UTF-8.
    const auto pieces1 = GlmBpeTokenizer::pre_tokenize("Don't IT'S WE'RE 'hello 12345");
    check(pieces1 == std::vector<std::string>{"Don", "'t", " IT", "'S", " WE", "'RE", " '", "hello",
                                              " ", "123", "45"},
          "pre-tokenizer handles contractions, apostrophe-led letter runs, and 3-digit chunks");
    check(GlmBpeTokenizer::pre_tokenize("'hello") == std::vector<std::string>{"'hello"},
          "leading apostrophe stays attached to letter run at start of string");

    // Unicode simple-fold: '\u017F' (Latin small letter long s) in contraction '\u017F'
    const auto pieces_longs = GlmBpeTokenizer::pre_tokenize("a'\xC5\xBF");
    check(pieces_longs == std::vector<std::string>{"a", "'\xC5\xBF"},
          "pre-tokenizer handles Unicode simple-fold contraction with U+017F");

    // Malformed UTF-8 bytes survive without crashing or losing bytes.
    const std::string bad_utf8 = std::string("a") + "\xFF\xFE" + "b";
    const auto bad_ids = tok_ig.encode(bad_utf8, 32);
    check(bad_ids.size() == 4 && bad_ids[0] == 'a' && bad_ids[1] == 0xFF && bad_ids[2] == 0xFE &&
              bad_ids[3] == 'b',
          "malformed UTF-8 passes through ByteLevel cleanly");

    // Token budget enforcement.
    check_throws([&] { (void)tok_ig.encode("a b c d e", 2); },
                 "encode rejects prompt exceeding max_tokens");

    // Contract rejections: non-1.0 version, mixed merges, missing byte token, non-contiguous IDs.
    {
        auto bad = make_base_tokenizer_json(true);
        bad["version"] = "2.0";
        const auto s = bad.dump();
        check_throws([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); }, "reject version != 1.0");
    }
    {
        auto bad = make_base_tokenizer_json(true);
        bad["model"]["merges"] = json::array({"a b", json::array({"b", "c"})});
        const auto s = bad.dump();
        check_throws([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); },
                     "reject mixed string/pair merges");
    }
    {
        auto bad = make_base_tokenizer_json(true);
        bad["model"]["vocab"].erase("a");
        const auto s = bad.dump();
        check_throws([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); },
                     "reject missing ByteLevel byte token");
    }
    {
        auto bad = make_base_tokenizer_json(true);
        bad["added_tokens"][0]["id"] = 290;
        const auto s = bad.dump();
        check_throws([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); },
                     "reject non-contiguous combined IDs");
    }
}

void test_glyph_and_t5_buckets() {
    check(extract_glyph_texts("A blue cat") == std::vector<std::string>{""},
          "no quotes yields empty glyph string");
    check(extract_glyph_texts("Sign 'HELLO' and \"WORLD\" and \xE2\x80\x9C"
                              "HI\xE2\x80\x9D and "
                              "\xE3\x80\x8C\xE4\xBD\xA0\xE5\xA5\xBD\xE3\x80\x8D") ==
              std::vector<std::string>{"HELLO", "HI", "WORLD", "\xE4\xBD\xA0\xE5\xA5\xBD"},
          "extracts all four quote families in upstream order");

    // ByT5 byte offset + 3 and EOS=1, plus special token <extra_id_0>=259 and extended >124.
    const auto ids = encode_byt5_string("A<extra_id_0>", 32, 384);
    check(ids == std::vector<std::int32_t>{65 + 3, 259, 1},
          "ByT5 encodes bytes+3, special tokens, and EOS=1");
    const auto ext_ids = encode_byt5_string("<extra_id_125>", 32, 385);
    check(ext_ids == std::vector<std::int32_t>{384, 1},
          "ByT5 handles extra_id tokens beyond 124 up to vocab_size");
    // Terminal </s> must not produce a duplicate EOS (matches ByT5._add_eos_if_not_present).
    const auto single_eos = encode_byt5_string("A</s>", 32, 384);
    check(single_eos == std::vector<std::int32_t>{65 + 3, 1},
          "ByT5 preserves single terminal EOS when string ends with </s>");

    // Odd count (1 glyph span) -> no leading pad; even count (2 spans) -> leading pad 0.
    const auto one_span = encode_glyph_prompt("A sign saying 'HI'", 32, 384, 0);
    check(one_span.size() == 1 && one_span[0] == std::vector<std::int32_t>{'H' + 3, 'I' + 3, 1},
          "odd glyph span count adds no leading pad");
    const auto two_spans = encode_glyph_prompt("Signs 'A' and 'B'", 32, 384, 0);
    check(two_spans.size() == 2 && two_spans[0] == std::vector<std::int32_t>{0, 'A' + 3, 1} &&
              two_spans[1] == std::vector<std::int32_t>{0, 'B' + 3, 1},
          "even glyph span count prepends pad_token_id=0");

    // T5 relative position buckets (bidirectional, 32 buckets, max_distance 128).
    const auto b = compute_t5_relative_buckets(4, 32, 128);
    check(b.size() == 16 && b[0] == 0 && b[1] == 17 && b[2] == 18 && b[4] == 1 && b[12] == 3,
          "T5 relative position buckets match bidirectional Mesh-TensorFlow formula");
}

void test_scheduler_and_ar_sampling() {
    SchedulerRuntimeConfig sc;
    sc.num_train_timesteps = 1000;
    sc.base_image_seq_len = 256;
    sc.max_image_seq_len = 4096;
    sc.base_shift = 0.25;
    sc.max_shift = 0.75;

    const auto sched = build_flow_match_schedule(20, 1024, sc);
    check(sched.timesteps.size() == 20 && sched.sigmas.size() == 21,
          "schedule sizes match num_steps and num_steps + 1");
    check(sched.timesteps[0] == 1000.0F && sched.timesteps[1] == 950.0F &&
              std::abs(sched.sigmas[0] - 1.0F) < 1e-6F && sched.sigmas.back() == 0.0F,
          "schedule boundary values match diffusers linear time shift");
    // FMA contraction regression guard: step 56 of 63 must truncate to 112 (matching NumPy), not
    // 111, even when compiled with -mfma -ffp-contract=fast.
    const auto sched63 = build_flow_match_schedule(63, 4096, sc);
    check(sched63.timesteps[56] == 112.0F,
          "schedule step 56 of 63 truncates to 112 matching NumPy under FMA");
    check_throws([&] { (void)build_flow_match_schedule(1000, 1024, sc); },
                 "reject num_steps >= num_train_timesteps (duplicate truncated timesteps)");

    // Top-k == 0 allows sampling across full vocabulary (including token index 3).
    std::vector<float> logits = {1.0F, 1.0F, 1.0F, 1.0F};
    SplitMix64 rng(12345);
    bool saw_last = false;
    for (int i = 0; i < 64; ++i) {
        const auto tok = sample_ar_token(logits.data(), 4, true, 1.0, 1.0, 0, rng);
        if (tok == 3)
            saw_last = true;
    }
    check(saw_last, "top_k=0 samples across full vocabulary");

    // Tiny positive temperature on tied maximum logits must sample across ties (no NaN -> argmax).
    bool saw_tie_other = false;
    for (int i = 0; i < 64; ++i) {
        if (sample_ar_token(logits.data(), 4, true, 1e-320, 1.0, 0, rng) != 0)
            saw_tie_other = true;
    }
    check(saw_tie_other, "tiny positive temperature samples across tied max logits without NaN");

    // Top-k retains all candidates tied at the kth-largest cutoff (matching HF TopKLogitsWarper).
    std::vector<float> tie_logits = {2.0F, 1.0F, 1.0F, 1.0F};
    bool saw_tied_cutoff = false;
    for (int i = 0; i < 128; ++i) {
        if (sample_ar_token(tie_logits.data(), 4, true, 1.0, 1.0, 2, rng) == 3)
            saw_tied_cutoff = true;
    }
    check(saw_tied_cutoff, "top_k retains candidates tied at the kth-largest logit");

    // top_k=1 with tied maximum logits samples across all tied maxima.
    bool saw_k1_tie = false;
    for (int i = 0; i < 64; ++i) {
        if (sample_ar_token(logits.data(), 4, true, 1.0, 1.0, 1, rng) != 0)
            saw_k1_tie = true;
    }
    check(saw_k1_tie, "top_k=1 with do_sample=true retains tied maximum logits");

    // Greedy selects argmax.
    std::vector<float> g_logits = {-1.0F, 2.5F, 0.3F, 1.1F};
    check(sample_ar_token(g_logits.data(), 4, false, 0.9, 0.75, 4, rng) == 1,
          "do_sample=false selects argmax");

    // Rejects NaN logits.
    std::vector<float> nan_logits = {0.0F, std::numeric_limits<float>::quiet_NaN(), 1.0F};
    check_throws([&] { (void)sample_ar_token(nan_logits.data(), 3, false, 0.9, 0.75, 0, rng); },
                 "reject NaN AR logits");

    // 2x nearest upsampling.
    const auto up = upsample_prior_tokens_2x({10, 20, 30, 40}, 2, 2);
    check(up == std::vector<std::int32_t>{10, 10, 20, 20, 10, 10, 20, 20, 30, 30, 40, 40, 30, 30,
                                          40, 40},
          "2x nearest upsampling matches torch.nn.functional.interpolate(scale_factor=2, nearest)");
}

void test_runtime_config_validation() {
    json valid = {
        {"format", 1},
        {"tensor_parallel_size", 1},
        {"precision", "bf16"},
        {"image_height", 512},
        {"image_width", 512},
        {"image_channels", 3},
        {"latent_channels", 16},
        {"latent_height", 64},
        {"latent_width", 64},
        {"patch_size", 2},
        {"vae_scale_factor", 8},
        {"token_h", 16},
        {"token_w", 16},
        {"prev_token_h", 16},
        {"prev_token_w", 16},
        {"max_ar_seq_len", 1024},
        {"max_glyph_seq_len", 512},
        {"ar",
         {{"vocab_size", 168064},
          {"vision_vocab_size", 16512},
          {"codebook_size", 16384},
          {"hidden_size", 4096},
          {"num_layers", 40},
          {"num_key_value_heads", 2},
          {"head_dim", 128},
          {"rotary_dim", 64},
          {"rope_theta", 10000.0},
          {"mrope_section", json::array({8, 12, 12})},
          {"embed_dtype", "bf16"},
          {"bos_token", "<|dit_token_16384|>"},
          {"eos_token", "<|dit_token_16385|>"},
          {"grid_bos_token", "<sop>"},
          {"grid_eos_token", "<eop>"},
          {"bos_token_id", 16384},
          {"eos_token_id", 16385},
          {"grid_bos_token_id", 167845},
          {"grid_eos_token_id", 167846},
          {"default_do_sample", true},
          {"default_temperature", 0.9},
          {"default_top_p", 0.75},
          {"default_top_k", 16512}}},
        {"byt5",
         {{"vocab_size", 384},
          {"d_model", 1472},
          {"pad_token_id", 0},
          {"eos_token_id", 1},
          {"relative_attention_num_buckets", 32},
          {"relative_attention_max_distance", 128}}},
        {"scheduler",
         {{"num_train_timesteps", 1000},
          {"base_image_seq_len", 256},
          {"max_image_seq_len", 4096},
          {"base_shift", 0.25},
          {"max_shift", 0.75},
          {"default_num_steps", 50},
          {"default_cfg_scale", 1.5}}},
    };
    const auto cfg = parse_runtime_config(valid.dump());
    check(cfg.image_seq_len() == 1024 && cfg.ar_max_new_tokens() == 513,
          "valid runtime.json parses cleanly");
    check(format_ar_t2i_prompt("hello", cfg) ==
              "hello<sop>16 16<eop><sop>16 16<eop><|dit_token_16384|>",
          "format_ar_t2i_prompt matches GlmImageProcessor");

    // Reject float where integer expected (384.5 must not silently truncate).
    auto bad_float = valid;
    bad_float["byt5"]["vocab_size"] = 384.5;
    check_throws([&] { (void)parse_runtime_config(bad_float.dump()); },
                 "reject float for integer field");

    // Reject inconsistent geometry.
    auto bad_geom = valid;
    bad_geom["token_h"] = 15;
    check_throws([&] { (void)parse_runtime_config(bad_geom.dump()); },
                 "reject inconsistent token_h");

    // Reject subnormal rope_theta that narrows to 0 in float32.
    auto bad_theta = valid;
    bad_theta["ar"]["rope_theta"] = 1e-50;
    check_throws([&] { (void)parse_runtime_config(bad_theta.dump()); },
                 "reject rope_theta underflowing to float32 zero");

    // Repeated BPE merge pair: last rank wins matching Hugging Face tokenizers.
    // Rules (a,b), (b,c), (a,b) give (a,b) rank 2 > (b,c) rank 1, so "abc" -> [a, bc].
    {
        json j_dup_merge = make_base_tokenizer_json(false);
        j_dup_merge["model"]["vocab"]["ab"] = 256;
        j_dup_merge["model"]["vocab"]["bc"] = 257;
        j_dup_merge["model"]["merges"] = json::array({"a b", "b c", "a b"});
        const auto s = j_dup_merge.dump();
        GlmBpeTokenizer tok_rep(s.data(), s.size(), 264);
        check(tok_rep.encode("abc", 16) == std::vector<std::int32_t>{'a', 257},
              "repeated BPE pair uses last rank matching Hugging Face tokenizers");
    }

    // Nested opening curly quotes scan in linear time and emit only the innermost span.
    // 150,000 opening quotes before one closing quote takes < 50 ms in O(N) vs many seconds in
    // O(N^2).
    {
        std::string nested;
        nested.reserve(150000u * 3u + 8u);
        for (int i = 0; i < 150000; ++i)
            nested += "\xE2\x80\x9C";
        nested += "INNER\xE2\x80\x9D";
        const auto t0 = std::chrono::steady_clock::now();
        const auto spans = extract_glyph_texts(nested);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        check(spans == std::vector<std::string>{"INNER"},
              "nested opening curly quotes extract innermost span");
        check(elapsed_ms < 500,
              "nested opening curly quotes complete within linear-time budget (< 500 ms)");
    }

    // Reject duplicate JSON keys using otherwise-valid fixtures with identical duplicate values.
    {
        const std::string valid_str = valid.dump();
        const auto valid_cfg = parse_runtime_config(valid_str);
        check(valid_cfg.image_height == 512, "non-duplicate control runtime.json parses");
        // Insert duplicate identical key inside the valid object.
        const std::string dup_rt = "{\"format\":1," + valid_str.substr(1);
        bool saw_dup_rt = false;
        try {
            (void)parse_runtime_config(dup_rt);
        } catch (const std::exception& e) {
            saw_dup_rt = std::string(e.what()).find("duplicate") != std::string::npos;
        }
        check(saw_dup_rt, "reject duplicate JSON key in otherwise-valid runtime.json");

        const std::string valid_tok = make_base_tokenizer_json(true).dump();
        (void)GlmBpeTokenizer(valid_tok.data(), valid_tok.size(), 264);
        const std::string dup_tok = "{\"version\":\"1.0\"," + valid_tok.substr(1);
        bool saw_dup_tok = false;
        try {
            (void)GlmBpeTokenizer(dup_tok.data(), dup_tok.size(), 264);
        } catch (const std::exception& e) {
            saw_dup_tok = std::string(e.what()).find("duplicate") != std::string::npos;
        }
        check(saw_dup_tok, "reject duplicate JSON key in otherwise-valid tokenizer.json");
    }

    // Reject max_ar_seq_len that leaves fewer than 5 tokens for the fixed prompt suffix.
    {
        auto tight = valid;
        tight["max_ar_seq_len"] = 514;
        check_throws([&] { (void)parse_runtime_config(tight.dump()); },
                     "reject max_ar_seq_len too small for AR prompt suffix");
    }

    // SplitMix64::next_open_unit() must stay strictly in (0, 1) even when next_u64() returns
    // 0xFFFFFFFFFFFFFFFF (all upper 53 bits set; old 53-bit scaling rounded this draw to 1.0).
    {
        constexpr std::uint64_t kAllOnesSeed = 0x31628AF67B2131ABULL;
        SplitMix64 check_u64(kAllOnesSeed);
        check(check_u64.next_u64() == 0xFFFFFFFFFFFFFFFFULL,
              "inverse SplitMix64 seed produces all-ones draw");
        SplitMix64 max_rng(kAllOnesSeed);
        const double max_u = max_rng.next_open_unit();
        check(max_u > 0.0 && max_u < 1.0,
              "SplitMix64::next_open_unit stays strictly below 1.0 on all-ones 64-bit output");
    }

    // Verify 3D M-RoPE decode positions for 512x512 (preview 16x16, target 16x16, EOS).
    const auto pos = build_ar_decode_positions(10, cfg);
    check(pos.size() == 513 && pos[0] == std::array<std::int32_t, 3>{10, 10, 10} &&
              pos[255] == std::array<std::int32_t, 3>{10, 25, 25} &&
              pos[256] == std::array<std::int32_t, 3>{26, 26, 26} &&
              pos[511] == std::array<std::int32_t, 3>{26, 41, 41} &&
              pos[512] == std::array<std::int32_t, 3>{42, 42, 42},
          "3D M-RoPE decode positions match GlmImageModel.get_rope_index");
}

} // namespace

int main() {
    test_tokenizer();
    test_glyph_and_t5_buckets();
    test_scheduler_and_ar_sampling();
    test_runtime_config_validation();
    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "glm_image_host: all checks passed\n";
    return 0;
}

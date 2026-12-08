/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogview4/runtime/runtime_config.h"
#include "families/cogview4/runtime/scheduler.h"
#include "families/cogview4/runtime/tokenizer.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::cogview4;
using nlohmann::json;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++g_failures;
    }
}

template <typename Fn>
void check_throws_matching(Fn&& fn, const std::string& substr, const std::string& msg) {
    try {
        fn();
        std::cerr << "FAIL (expected throw): " << msg << '\n';
        ++g_failures;
    } catch (const std::exception& err) {
        if (std::string(err.what()).find(substr) == std::string::npos) {
            std::cerr << "FAIL (wrong message '" << err.what() << "', expected '" << substr
                      << "'): " << msg << '\n';
            ++g_failures;
        }
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& msg) {
    check_throws_matching(std::forward<Fn>(fn), "", msg);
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
    vocab["ab"] = 256;
    vocab["bc"] = 257;
    vocab["abc"] = 258;
    vocab[make_byte_level_char(' ') + "a"] = 259;

    const std::string pattern =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    return json{
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"truncation", nullptr},
        {"padding", nullptr},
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
        {"post_processor",
         {{"type", "Sequence"},
          {"processors",
           json::array({
               {{"type", "ByteLevel"},
                {"add_prefix_space", true},
                {"trim_offsets", false},
                {"use_regex", true}},
               {{"type", "TemplateProcessing"},
                {"single", json::array({
                               {{"SpecialToken", {{"id", "[gMASK]"}, {"type_id", 0}}}},
                               {{"SpecialToken", {{"id", "<sop>"}, {"type_id", 0}}}},
                               {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
                           })},
                {"special_tokens",
                 {{"[gMASK]",
                   {{"id", "[gMASK]"},
                    {"ids", json::array({261})},
                    {"tokens", json::array({"[gMASK]"})}}},
                  {"<sop>",
                   {{"id", "<sop>"},
                    {"ids", json::array({262})},
                    {"tokens", json::array({"<sop>"})}}}}}},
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
                              {"content", "<|endoftext|>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", 261},
                              {"content", "[gMASK]"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", 262},
                              {"content", "<sop>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                         })},
    };
}

void test_tokenizer() {
    const std::string j_ig = make_base_tokenizer_json(true).dump();
    GlmBpeTokenizer tok_ig(j_ig.data(), j_ig.size(), 300);
    check(tok_ig.prefix_token_ids() == std::vector<std::int32_t>{261, 262},
          "TemplateProcessing extracts [gMASK] <sop> prefix");
    check(tok_ig.suffix_token_ids().empty(), "TemplateProcessing suffix empty");
    check(tok_ig.encode_raw_truncated("abc", 32) == std::vector<std::int32_t>{258},
          "ignore_merges=true selects whole word abc");
    check(tok_ig.encode_raw_truncated(" a", 32) == std::vector<std::int32_t>{259},
          "ignore_merges=true selects whole piece ' a'");

    // Empty prompt -> [gMASK]=261, <sop>=262 (len 2) -> left-padded with 14 pad tokens (260) to 16.
    const auto empty_padded = tok_ig.encode_prompt_padded("", 1024, 260, 16);
    check(empty_padded.size() == 16 && empty_padded[0] == 260 && empty_padded[13] == 260 &&
              empty_padded[14] == 261 && empty_padded[15] == 262,
          "empty prompt left-pads 14 pad tokens before [gMASK] <sop>");

    // Truncation at max_sequence_length=4 keeps 2 prefix tokens + first 2 body tokens, then
    // left-pads to 16.
    const auto trunc_padded = tok_ig.encode_prompt_padded("xyz", 4, 260, 16);
    check(trunc_padded.size() == 16 && trunc_padded[11] == 260 && trunc_padded[12] == 261 &&
              trunc_padded[13] == 262 && trunc_padded[14] == 'x' && trunc_padded[15] == 'y',
          "truncation subtracts prefix tokens and left-pads to 16");

    // Exact 16-token prompt (2 prefix tokens + 14 unmerged byte tokens) adds 0 left-pad tokens.
    const auto exact16 = tok_ig.encode_prompt_padded("efghijklmnopqr", 16, 260, 16);
    check(exact16.size() == 16 && exact16[0] == 261 && exact16[1] == 262,
          "exact 16-token sequence adds zero left-pad tokens");

    // Non-16-aligned max_sequence_length=18 on >18-token input truncates to 18 then left-pads
    // to 32.
    const auto pad32 = tok_ig.encode_prompt_padded("efghijklmnopqrstuvwxyz", 18, 260, 16);
    check(pad32.size() == 32 && pad32[13] == 260 && pad32[14] == 261 && pad32[15] == 262,
          "18 truncated tokens left-pad by 14 to 32");

    // ignore_merges=false follows merge ranks: (b,c)->257 then (a,bc)->258.
    const std::string j_no = make_base_tokenizer_json(false).dump();
    GlmBpeTokenizer tok_no(j_no.data(), j_no.size(), 300);
    check(tok_no.encode_raw_truncated("abc", 32) == std::vector<std::int32_t>{258},
          "priority queue merges (b,c) then (a,bc) -> 258");
    check(tok_no.encode_raw_truncated(" a", 32) == std::vector<std::int32_t>{' ', 'a'},
          "ignore_merges=false does not bypass merges for ' a'");

    // Added tokens stay outside base BPE.
    const auto with_added = tok_ig.encode_raw_truncated("abc<sop>[gMASK]<|endoftext|>", 64);
    check(with_added == std::vector<std::int32_t>{258, 262, 261, 260},
          "added tokens stay out of base BPE");

    // Pre-tokenizer splits: contractions, Unicode long-s, 3-digit chunks, malformed UTF-8.
    const auto pieces1 = GlmBpeTokenizer::pre_tokenize("Don't IT'S WE'RE 'hello 12345");
    check(pieces1 == std::vector<std::string>{"Don", "'t", " IT", "'S", " WE", "'RE", " '", "hello",
                                              " ", "123", "45"},
          "pre-tokenizer handles contractions, apostrophe-led letter runs, and 3-digit chunks");
    // Trailing letters after U+017F verify contraction branch splits "'ſ" from "bc" instead of
    // absorbing "'ſbc" as a single [^\r\n\p{L}\p{N}]?\p{L}+ run.
    check(GlmBpeTokenizer::pre_tokenize("a'\xC5\xBF"
                                        "bc") == std::vector<std::string>{"a", "'\xC5\xBF", "bc"},
          "pre-tokenizer handles Unicode simple-fold contraction with U+017F before letters");

    const std::string bad_utf8 = std::string("a") + "\xFF\xFE" + "b";
    check(tok_ig.encode_raw_truncated(bad_utf8, 32) ==
              std::vector<std::int32_t>{'a', 0xFF, 0xFE, 'b'},
          "malformed UTF-8 passes through ByteLevel cleanly");

    // Multi-megabyte prompt without added tokens streams bounded windows without scanning the tail.
    {
        std::string huge_prompt;
        huge_prompt.reserve(8u * 1024u * 1024u + 64u);
        for (std::size_t k = 0; k < 2000000u; ++k)
            huge_prompt.append("abc ");
        huge_prompt.append("<sop>");
        std::size_t furthest_scanned = 0;
        const auto head_ids = tok_ig.encode_raw_truncated(huge_prompt, 5, &furthest_scanned);
        check(head_ids == std::vector<std::int32_t>{258, ' ', 258, ' ', 258},
              "bounded streaming matcher truncates multi-MiB prompt cleanly");
        check(furthest_scanned > 0 && furthest_scanned <= 3u * 1024u * 1024u + 64u &&
                  furthest_scanned < huge_prompt.size() / 2u,
              "encode_raw_truncated bounds scan offset strictly below full multi-MiB prompt");
    }

    // Whitespace run crossing added-token boundary: added token starting with '\n' beyond 3 MiB
    // does not contaminate earlier newline piece under max_tokens=1.
    {
        auto nl_tok_json = make_base_tokenizer_json(true);
        nl_tok_json["added_tokens"].push_back({
            {"id", tok_ig.total_vocab_size()},
            {"content", "\n<sop>"},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
            {"normalized", false},
            {"special", true},
        });
        const auto nl_str = nl_tok_json.dump();
        GlmBpeTokenizer nl_tok(nl_str.data(), nl_str.size(), 300);
        const std::string cross_ws = "\n" + std::string(3u * 1024u * 1024u + 128u, ' ') + "\n<sop>";
        check_throws_matching([&] { (void)nl_tok.encode_raw_truncated(cross_ws, 1); },
                              "piece exceeds size limit",
                              "unresolved >2 MiB whitespace run is rejected safely");
        const std::string bounded_ws = "\n" + std::string(1536u * 1024u, ' ') + "\n<sop>";
        const auto bounded_ids = nl_tok.encode_raw_truncated(bounded_ws, 1);
        check(bounded_ids.size() == 1 && bounded_ids[0] == nl_tok.encode_raw_truncated("\n", 1)[0],
              "1.5 MiB whitespace run before '\\n<sop>' emits leading newline cleanly");
    }

    // Leading newline followed by >1 MiB spaces + letter with max_tokens=1 emits newline cleanly,
    // whereas an oversized whitespace piece itself is still rejected.
    {
        const std::string nl_then_spaces = "\n" + std::string((1u << 20) + 32u, ' ') + "a";
        const auto nl_ids = tok_ig.encode_raw_truncated(nl_then_spaces, 1);
        check(nl_ids.size() == 1 && nl_ids[0] == tok_ig.encode_raw_truncated("\n", 1)[0],
              "newline before >1 MiB spaces emits newline token under max_tokens=1");

        const std::string huge_spaces((1u << 20) + 32u, ' ');
        check_throws_matching([&] { (void)tok_ig.encode_raw_truncated(huge_spaces, 1); },
                              "piece exceeds size limit",
                              "oversized whitespace piece itself is rejected");
    }

    // Reject raw NUL byte and non-standard NaN / overflowing 1e309 literals on a valid fixture,
    // while accepting a finite float control on the same fixture.
    {
        std::string with_nul = j_ig;
        with_nul.push_back('\0');
        check_throws_matching([&] { GlmBpeTokenizer t(with_nul.data(), with_nul.size(), 300); },
                              "NUL", "reject raw NUL byte in tokenizer.json");
    }
    {
        std::string valid_base = make_base_tokenizer_json(true).dump();
        check(!valid_base.empty() && valid_base.back() == '}', "valid_base ends with brace");
        valid_base.pop_back();
        const std::string finite_ctrl = valid_base + R"(,"extra":1.5})";
        GlmBpeTokenizer ok_tok(finite_ctrl.data(), finite_ctrl.size(), 300);
        check(ok_tok.total_vocab_size() == tok_ig.total_vocab_size(),
              "finite float field in valid tokenizer.json loads");

        const std::string nan_json = valid_base + R"(,"extra":NaN})";
        check_throws_matching([&] { GlmBpeTokenizer t(nan_json.data(), nan_json.size(), 300); },
                              "not valid JSON", "reject NaN literal in valid tokenizer.json");

        const std::string ovf_json = valid_base + R"(,"extra":1e309})";
        check_throws_matching([&] { GlmBpeTokenizer t(ovf_json.data(), ovf_json.size(), 300); },
                              "not valid JSON",
                              "reject overflowing 1e309 float literal in valid tokenizer.json");
    }

    // Reject repeated TemplateProcessing SpecialToken items expanding prefix beyond 64 IDs.
    {
        auto huge_tpl = make_base_tokenizer_json(true);
        json single_arr = json::array();
        for (int r = 0; r < 65; ++r)
            single_arr.push_back({{"SpecialToken", {{"id", "[gMASK]"}, {"type_id", 0}}}});
        single_arr.push_back({{"Sequence", {{"id", "A"}, {"type_id", 0}}}});
        huge_tpl["post_processor"]["processors"][1]["single"] = single_arr;
        const auto s = huge_tpl.dump();
        check_throws_matching([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); }, "64-token",
                              "reject TemplateProcessing prefix exceeding 64 IDs before append");
    }
    {
        auto ok_tid = make_base_tokenizer_json(true);
        ok_tid["post_processor"]["processors"][1]["single"][0]["SpecialToken"]["type_id"] = 65535;
        const auto ok_s = ok_tid.dump();
        GlmBpeTokenizer t_ok(ok_s.data(), ok_s.size(), 300);
        check(t_ok.prefix_token_ids().size() == 2, "TemplateProcessing accepts type_id=65535");

        auto bad_tid = make_base_tokenizer_json(true);
        bad_tid["post_processor"]["processors"][1]["single"][0]["SpecialToken"]["type_id"] = 65536;
        const auto bad_s = bad_tid.dump();
        check_throws_matching([&] { GlmBpeTokenizer t(bad_s.data(), bad_s.size(), 300); },
                              "type_id", "TemplateProcessing rejects type_id=65536");
    }

    // Reject TemplateProcessing item holding multiple operations.
    {
        auto bad = make_base_tokenizer_json(true);
        bad["post_processor"]["processors"][1]["single"][0] = {
            {"SpecialToken", {{"id", "[gMASK]"}, {"type_id", 0}}},
            {"Sequence", {{"id", "A"}, {"type_id", 0}}},
        };
        const auto s = bad.dump();
        check_throws_matching([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); }, "one operation",
                              "reject multi-operation TemplateProcessing item");
    }

    // Reject duplicate JSON keys, mixed merges, missing byte token (keeping IDs contiguous!),
    // non-contiguous IDs.
    {
        const std::string dup = R"({"version":"1.0","version":"1.0"})";
        check_throws_matching([&] { GlmBpeTokenizer t(dup.data(), dup.size(), 300); },
                              "duplicate JSON key", "reject duplicate JSON key");
    }
    {
        auto bad = make_base_tokenizer_json(true);
        bad["model"]["merges"] = json::array({"a b", json::array({"b", "c"})});
        const auto s = bad.dump();
        check_throws_matching([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); }, "mix",
                              "reject mixed string/pair merges");
    }
    {
        auto bad = make_base_tokenizer_json(true);
        const auto old_id = bad["model"]["vocab"]["z"];
        bad["model"]["vocab"].erase("z");
        bad["model"]["vocab"]["zz"] = old_id;
        const auto s = bad.dump();
        check_throws_matching([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); },
                              "ByteLevel byte token",
                              "reject missing ByteLevel byte token with contiguous IDs");
    }
    {
        auto bad = make_base_tokenizer_json(true);
        bad["added_tokens"][0]["id"] = 290;
        const auto s = bad.dump();
        check_throws_matching([&] { GlmBpeTokenizer t(s.data(), s.size(), 300); }, "contiguous",
                              "reject non-contiguous combined IDs");
    }
}

void test_scheduler() {
    SchedulerRuntimeConfig sc;
    sc.num_train_timesteps = 1000;
    sc.base_image_seq_len = 256;
    sc.max_image_seq_len = 4096;
    sc.base_shift = 0.25;
    sc.max_shift = 0.75;

    // num_steps == 1: timestep [1000.0], sigmas [1.0, 0.0].
    const auto sched1 = build_flow_match_schedule(1, 1024, sc);
    check(sched1.timesteps == std::vector<float>{1000.0F} && sched1.sigmas.size() == 2 &&
              std::abs(sched1.sigmas[0] - 1.0F) < 1e-6F && sched1.sigmas[1] == 0.0F,
          "num_steps=1 schedule matches CogView4Pipeline");

    // 512x512 (image_seq_len=1024), 25 steps: timestep 750 matches Diffusers 0.42.1 float32
    // rounding.
    const auto sched25 = build_flow_match_schedule(25, 1024, sc);
    check(sched25.timesteps[6] == 750.0F && sched25.sigmas[6] == 0.8399999141693115F,
          "num_steps=25 timestep 750 matches Diffusers 0.42.1 float32 sigma bit-for-bit");

    // num_steps == 50 at 1024x1024 (image_seq_len=4096, mu=3.25): endpoints 1000.0 .. 1.0.
    const auto sched50 = build_flow_match_schedule(50, 4096, sc);
    check(sched50.timesteps.size() == 50 && sched50.sigmas.size() == 51 &&
              sched50.timesteps.front() == 1000.0F && sched50.timesteps[1] == 979.0F &&
              sched50.timesteps.back() == 1.0F && std::abs(sched50.sigmas[0] - 1.0F) < 1e-6F &&
              std::abs(sched50.sigmas[49] - 0.003242704F) < 1e-6F && sched50.sigmas.back() == 0.0F,
          "num_steps=50 schedule matches diffusers==0.42.1 CogView4Pipeline");

    // FMA contraction & directed-rounding guard: step 56 of 64 must truncate to 112 even under
    // FE_DOWNWARD.
    {
        const int saved_rm = std::fegetround();
        (void)std::fesetround(FE_DOWNWARD);
        const auto sched64 = build_flow_match_schedule(64, 4096, sc);
        (void)std::fesetround(saved_rm);
        check(sched64.timesteps[56] == 112.0F && sched64.timesteps[63] == 1.0F,
              "schedule step 56 of 64 truncates to 112 under FE_DOWNWARD and FMA");
    }

    // num_steps == 1000 valid; 1001 rejected.
    const auto sched1000 = build_flow_match_schedule(1000, 1024, sc);
    check(sched1000.timesteps.size() == 1000 && sched1000.timesteps.front() == 1000.0F &&
              sched1000.timesteps.back() == 1.0F,
          "num_steps=1000 produces strictly decreasing 1000..1");
    check_throws([&] { (void)build_flow_match_schedule(1001, 1024, sc); },
                 "reject num_steps > num_train_timesteps");
    {
        auto flat_sc = sc;
        flat_sc.base_shift = 1.0;
        flat_sc.max_shift = 1.0e20;
        check_throws_matching([&] { (void)build_flow_match_schedule(10, 1024, flat_sc); }, "sigmas",
                              "reject non-strictly-decreasing float32 sigmas");
    }

    // Euler step and Box-Muller latents.
    auto lat = sample_initial_latents(42, 17);
    check(lat.size() == 17, "sample_initial_latents supports odd counts");
    for (float v : lat)
        check(std::isfinite(v), "initial latent is finite");

    std::vector<float> x = {1.0F, -2.0F};
    std::vector<float> vel = {0.5F, -1.0F};
    apply_euler_step(x, vel, 1.0F, 0.5F);
    check(std::abs(x[0] - 0.75F) < 1e-6F && std::abs(x[1] - (-1.5F)) < 1e-6F,
          "apply_euler_step updates latents cleanly");

    // BF16 Euler step rounds dt * velocity to BF16 BEFORE adding to sample, then rounds to BF16:
    // sample = 1.0, dt = -0.5, velocity = 0.0157470703125 (BF16 0x3C81):
    //   unrounded product: 1.0 + (-0.00787353515625) = 0.99212646484375 -> BF16 RNE 0.9921875
    //   (0x3F7E) BF16 product first: round_bf16(-0.00787353515625) = -0.00787353515625; wait: use
    //   dt = -0.33333334F, vel = 0.0235595703125F (BF16 0x3CC1 = 193 * 2^-13):
    //     exact f32 dt * vel = -0.007853190414607525F; 1.0F + prod = 0.9921468F -> BF16 0.9921875F
    //     (0x3F7E) BF16 round_bf16(dt * vel) = -0.00787353515625F (-129 * 2^-14); Use cancellation
    //     near 0: sample = 0.00787353515625F (BF16 0x3C01), dt = -0.33333334F, vel =
    //     0.0235595703125F (BF16 0x3CC1):
    //       round_bf16(dt * vel) = -0.00787353515625F -> sample + delta_bf16 == 0.0F exact!
    //       without intermediate BF16 product rounding: 0.00787353515625F - 0.0078531904146F
    //       = 2.03447e-5F != 0.0F!
    {
        std::vector<float> s_cancel = {0.00787353515625F};
        std::vector<float> v_cancel = {0.0235595703125F};
        apply_euler_step(s_cancel, v_cancel, 1.0F, 1.0F - 0.33333334F, trtmc::DType::kBFloat16);
        check(s_cancel[0] == 0.0F,
              "apply_euler_step rounds dt * velocity to BF16 before adding to sample");
    }

    // CFG guidance in BF16 mode rounds each operation to BF16 matching CogView4Pipeline.
    {
        std::vector<float> cond = {2.015625F}; // BF16 exact
        std::vector<float> uncond = {1.0F};    // BF16 exact
        // diff = 1.015625 (BF16 exact); gs = 3.3 -> 3.3 * 1.015625 = 3.3515625 -> BF16 3.34375;
        // 1.0 + 3.34375 = 4.34375 (whereas unrounded 1.0 + 3.3515625 = 4.3515625 -> BF16 4.34375;
        // pick gs = 1.005: 1.005 * 1.015625 = 1.0207031 -> BF16 1.0234375; 1.0 + 1.0234375
        // = 2.0234375 -> BF16 2.03125, whereas unrounded 1.0 + 1.0207031 = 2.0207031 ->
        // BF16 2.015625!).
        apply_cfg_guidance(cond, uncond, 1.005, trtmc::DType::kBFloat16);
        check(cond[0] == 2.03125F,
              "apply_cfg_guidance matches PyTorch BF16 per-op rounding (2.03125 vs 2.015625)");

        // Intermediate subtraction overflow (2e38 - (-2e38) = 4e38 > FP32/BF16 max) falls back to
        // double when final guided value (-2e38 + 0.1 * 4e38 = -1.6e38) fits BF16.
        std::vector<float> hi_c = {round_to_bf16_rne(2.0e38F)};
        std::vector<float> lo_u = {round_to_bf16_rne(-2.0e38F)};
        apply_cfg_guidance(hi_c, lo_u, 0.1, trtmc::DType::kBFloat16);
        check(std::isfinite(hi_c[0]) && hi_c[0] < -1.5e38F && hi_c[0] > -1.7e38F,
              "apply_cfg_guidance recovers finite guided value when intermediate subtraction "
              "overflows");
    }

    std::vector<float> bad_vel = {std::numeric_limits<float>::quiet_NaN(), 0.0F};
    check_throws([&] { apply_euler_step(x, bad_vel, 1.0F, 0.5F); },
                 "apply_euler_step rejects NaN velocity");

    // Finite FP32 value above BF16 max (3.3895314e38) is rejected for BF16 denoiser.
    check(!is_bf16_representable(3.4028e38F), "3.4028e38F overflows BF16");
    check(is_bf16_representable(3.38e38F), "3.38e38F fits BF16");
    std::vector<float> huge_x = {3.4028e38F, 0.0F};
    std::vector<float> zero_vel = {0.0F, 0.0F};
    check_throws([&] { apply_euler_step(huge_x, zero_vel, 1.0F, 0.5F); },
                 "apply_euler_step rejects latent overflowing BF16");
}

void test_runtime_config() {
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
        {"max_sequence_length", 256},
        {"max_padded_seq_len", 256},
        {"prompt_pad_multiple", 16},
        {"text_encoder",
         {{"vocab_size", 151552},
          {"hidden_size", 4096},
          {"embed_dtype", "bf16"},
          {"pad_token_id", 151329},
          {"prefix_token_ids", json::array({151331, 151333})},
          {"suffix_token_ids", json::array()}}},
        {"scheduler",
         {{"num_train_timesteps", 1000},
          {"base_image_seq_len", 256},
          {"max_image_seq_len", 4096},
          {"base_shift", 0.25},
          {"max_shift", 0.75},
          {"default_num_steps", 50},
          {"default_cfg_scale", 5.0}}},
    };
    const auto cfg = parse_runtime_config(valid.dump());
    check(cfg.image_seq_len() == 1024 && cfg.latent_count() == 65536u,
          "parse_runtime_config computes geometry");

    // Reject float for integer field.
    {
        auto bad = valid;
        bad["image_height"] = 512.5;
        check_throws([&] { (void)parse_runtime_config(bad.dump()); },
                     "reject float for integer field");
    }
    // Reject raw NUL byte in runtime.json.
    {
        std::string s = valid.dump();
        s.push_back('\0');
        check_throws([&] { (void)parse_runtime_config(s); }, "reject raw NUL in runtime.json");
    }
    // Reject inconsistent max_padded_seq_len.
    {
        auto bad = valid;
        bad["max_sequence_length"] = 250;
        bad["max_padded_seq_len"] = 250;
        check_throws([&] { (void)parse_runtime_config(bad.dump()); },
                     "reject unaligned max_padded_seq_len");
    }
    // Reject subnormal float32 base_shift and default schedules that collapse float32 sigmas.
    {
        auto bad = valid;
        bad["scheduler"]["base_shift"] = 1e-50;
        check_throws([&] { (void)parse_runtime_config(bad.dump()); },
                     "reject subnormal float32 base_shift");
    }
    {
        auto bad = valid;
        bad["scheduler"]["base_shift"] = 1.0;
        bad["scheduler"]["max_shift"] = 1.0e20;
        check_throws_matching(
            [&] { (void)parse_runtime_config(bad.dump()); }, "default schedule",
            "reject runtime.json whose default schedule collapses float32 sigmas");
    }
}

} // namespace

int main() {
    test_tokenizer();
    test_scheduler();
    test_runtime_config();
    if (g_failures != 0) {
        std::cerr << g_failures << " CogView4 host test(s) failed\n";
        return 1;
    }
    std::cout << "All CogView4 host tests passed\n";
    return 0;
}

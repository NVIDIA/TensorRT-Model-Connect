/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Host-side CPU tests and parity CLI for CogVideoX.
//
// Usage:
//   test_cogvideo_host
//   test_cogvideo_host --tokenize <tokenizer.json> <cases.jsonl>
//   test_cogvideo_host --scheduler <num_steps>
//   test_cogvideo_host --normal <seed> <count>
//   test_cogvideo_host --temb <timestep> <inner_dim>
#include "families/cogvideo/runtime/runtime_config.h"
#include "families/cogvideo/runtime/scheduler.h"
#include "families/cogvideo/runtime/t5_tokenizer.h"
#include "families/cogvideo/runtime/torch_random.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using nlohmann::json;
using namespace trtmc::cogvideo;

void expect(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error("FAIL: " + message);
}

template <typename Fn>
void expect_throws(Fn&& fn, const std::string& message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "expected exception: " + message);
}

std::string sample_tokenizer_json() {
    json tok = {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers", json::array({{{"type", "WhitespaceSplit"}},
                                         {{"type", "Metaspace"},
                                          {"replacement", "\xe2\x96\x81"},
                                          {"prepend_scheme", "always"},
                                          {"split", true}}})}}},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single", json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
                                  {{"SpecialToken", {{"id", "</s>"}, {"type_id", 0}}}}})},
          {"special_tokens",
           {{"</s>",
             {{"id", "</s>"}, {"ids", json::array({1})}, {"tokens", json::array({"</s>"})}}}}}}},
        {"model",
         {{"type", "Unigram"},
          {"byte_fallback", false},
          {"unk_id", 2},
          {"vocab", json::array({{"<pad>", 0.0},
                                 {"</s>", 0.0},
                                 {"<unk>", 0.0},
                                 {"\xe2\x96\x81hello", -1.0},
                                 {"\xe2\x96\x81world", -1.0},
                                 {"\xe2\x96\x81", -2.0},
                                 {"h", -3.0},
                                 {"i", -3.0},
                                 {"<extra_id_0>", 0.0}})}}},
        {"added_tokens", json::array({{{"id", 0},
                                       {"content", "<pad>"},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"single_word", false}},
                                      {{"id", 1},
                                       {"content", "</s>"},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"single_word", false}},
                                      {{"id", 2},
                                       {"content", "<unk>"},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"single_word", false}},
                                      {{"id", 8},
                                       {"content", "<extra_id_0>"},
                                       {"lstrip", true},
                                       {"rstrip", true},
                                       {"normalized", false},
                                       {"single_word", false}}})}};
    return tok.dump();
}

void test_tokenizer_builtin() {
    const auto text = sample_tokenizer_json();
    const T5Tokenizer tok(text.data(), text.size(), 16);

    // Basic words + EOS
    expect(tok.encode("hello world") == std::vector<std::int32_t>({3, 4, 1}), "basic words");
    // Empty prompt -> EOS only, padded with 0
    expect(tok.encode_padded("", 4) == std::vector<std::int32_t>({1, 0, 0, 0}), "empty padded");
    // Truncation keeps EOS at last position
    expect(tok.encode_padded("hello world hi", 3) == std::vector<std::int32_t>({3, 4, 1}),
           "truncation keeps EOS");
    // Added token with lstrip/rstrip consumes surrounding spaces
    expect(tok.encode("hello   <extra_id_0>   world") == std::vector<std::int32_t>({3, 8, 4, 1}),
           "added token lstrip/rstrip");
    expect(tok.encode("hello<extra_id_0>world") == std::vector<std::int32_t>({3, 8, 4, 1}),
           "added token embedded");
    expect(tok.encode("  <extra_id_0>  ") == std::vector<std::int32_t>({8, 1}),
           "added token surrounded by spaces");
    // Unknown fusion: two consecutive unknown characters collapse to one <unk>
    expect(tok.encode("zz") == std::vector<std::int32_t>({5, 2, 1}), "fused unknown run");
    // Malformed UTF-8 rejected
    expect_throws([&] { (void)tok.encode("\xC3\x28"); }, "invalid UTF-8 continuation");
    expect_throws([&] { (void)tok.encode("\xE0\x80\xAF"); }, "overlong UTF-8");
    expect_throws([&] { (void)tok.encode("\xED\xA0\x80"); }, "UTF-16 surrogate");

    // Reject bad tokenizer configs
    auto bad = json::parse(text);
    bad["normalizer"] = {{"type", "NFC"}};
    const auto bad_norm = bad.dump();
    expect_throws([&] { T5Tokenizer(bad_norm.data(), bad_norm.size()); }, "non-null normalizer");

    auto bad_id = json::parse(text);
    bad_id["model"]["unk_id"] = 999;
    const auto bad_id_s = bad_id.dump();
    expect_throws([&] { T5Tokenizer(bad_id_s.data(), bad_id_s.size()); }, "out-of-range unk_id");

    auto bad_added = json::parse(text);
    bad_added["added_tokens"][3]["id"] = 100;
    const auto bad_added_s = bad_added.dump();
    expect_throws([&] { T5Tokenizer(bad_added_s.data(), bad_added_s.size(), 16); },
                  "added token exceeding vocab_limit");

    auto bad_trunc = json::parse(text);
    bad_trunc["model"]["unk_id"] = 2.5;
    const auto bad_trunc_s = bad_trunc.dump();
    expect_throws([&] { T5Tokenizer(bad_trunc_s.data(), bad_trunc_s.size()); },
                  "float unk_id rejected");

    // Duplicate added token ID rejected
    auto bad_dup_id = json::parse(text);
    bad_dup_id["added_tokens"].push_back({{"id", 9},
                                          {"content", "<extra_id_1>"},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", false},
                                          {"single_word", false}});
    bad_dup_id["added_tokens"].push_back({{"id", 9},
                                          {"content", "<extra_id_2>"},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", false},
                                          {"single_word", false}});
    const auto bad_dup_id_s = bad_dup_id.dump();
    expect_throws([&] { T5Tokenizer(bad_dup_id_s.data(), bad_dup_id_s.size(), 16); },
                  "duplicate added token id rejected");

    // Non-contiguous added token ID above vocab size rejected
    auto bad_gap = json::parse(text);
    bad_gap["added_tokens"].push_back({{"id", 11},
                                       {"content", "<extra_id_1>"},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"single_word", false}});
    const auto bad_gap_s = bad_gap.dump();
    expect_throws([&] { T5Tokenizer(bad_gap_s.data(), bad_gap_s.size(), 16); },
                  "non-contiguous added token id rejected");

    // Mismatched post_processor special_tokens id rejected
    auto bad_post = json::parse(text);
    bad_post["post_processor"]["special_tokens"]["</s>"]["ids"] = json::array({2});
    const auto bad_post_s = bad_post.dump();
    expect_throws([&] { T5Tokenizer(bad_post_s.data(), bad_post_s.size(), 16); },
                  "mismatched post_processor special_tokens id rejected");

    // Null version rejected (matches tokenizers Tokenizer.from_str)
    auto bad_null_ver = json::parse(text);
    bad_null_ver["version"] = nullptr;
    const auto bad_null_ver_s = bad_null_ver.dump();
    expect_throws([&] { T5Tokenizer(bad_null_ver_s.data(), bad_null_ver_s.size(), 16); },
                  "null version rejected");

    // Duplicate JSON key in tokenizer rejected
    std::string dup_tok = text;
    const auto ver_pos = dup_tok.find("\"version\":\"1.0\"");
    expect(ver_pos != std::string::npos, "found version in sample tokenizer");
    dup_tok.replace(ver_pos, 15, "\"version\":\"2.0\",\"version\":\"1.0\"");
    expect_throws([&] { T5Tokenizer(dup_tok.data(), dup_tok.size(), 16); },
                  "duplicate key in tokenizer JSON rejected");

    // Bounded work on a large whitespace prompt truncated to small length
    std::string big_ws;
    big_ws.reserve(65536 + 64);
    for (int i = 0; i < 10000; ++i)
        big_ws += "hello ";
    const auto big_ws_ids = tok.encode_padded(big_ws, 8);
    expect(big_ws_ids == std::vector<std::int32_t>({3, 3, 3, 3, 3, 3, 3, 1}),
           "bounded-work truncation on large whitespace prompt");

    // Prompt exceeding 1 MiB without whitespace rejected immediately before Viterbi allocation
    const std::string huge_no_ws(1024 * 1024 + 16, 'h');
    expect_throws([&] { (void)tok.encode_padded(huge_no_ws, 8); },
                  ">1 MiB no-whitespace prompt rejected");

    // rstrip=true must preserve a following literal added token starting with whitespace
    auto rstrip_tok_json = json::parse(text);
    rstrip_tok_json["added_tokens"].push_back({{"id", 9},
                                               {"content", "A"},
                                               {"lstrip", false},
                                               {"rstrip", true},
                                               {"normalized", false},
                                               {"single_word", false}});
    rstrip_tok_json["added_tokens"].push_back({{"id", 10},
                                               {"content", " B"},
                                               {"lstrip", false},
                                               {"rstrip", false},
                                               {"normalized", false},
                                               {"single_word", false}});
    const auto rstrip_s = rstrip_tok_json.dump();
    T5Tokenizer rstrip_tok(rstrip_s.data(), rstrip_s.size(), 16);
    expect(rstrip_tok.encode("A B") == std::vector<std::int32_t>({9, 10, 1}),
           "rstrip preserves next literal added token starting with whitespace");
}

void test_rounding_and_scheduler() {
    // IEEE-754 round-to-nearest-even for FP16 and BF16
    expect(round_to_fp16(1.0F) == 1.0F, "fp16 1.0");
    expect(round_to_fp16(0.0F) == 0.0F, "fp16 0.0");
    expect(round_to_fp16(65504.0F) == 65504.0F, "fp16 max finite");
    expect(std::isinf(round_to_fp16(70000.0F)), "fp16 overflow to inf");
    expect(round_to_bf16(1.0F) == 1.0F, "bf16 1.0");
    // Halfway tie-to-even in BF16: 1.0 + 2^-8 is halfway between 1.0 (even) and 1.0 + 2^-7
    expect(round_to_bf16(1.0F + std::ldexp(1.0F, -8)) == 1.0F, "bf16 tie-to-even down");
    expect(round_to_bf16(1.0F + std::ldexp(3.0F, -8)) == 1.0F + std::ldexp(2.0F, -7),
           "bf16 tie-to-even up");

    CogVideoXDDIMScheduler sched(1000, 0.00085, 0.012, 3.0);
    expect(sched.alphas_cumprod().size() == 1000, "alphas_cumprod size");
    expect(sched.alphas_cumprod().back() == 0.0, "zero terminal SNR");
    expect(sched.alphas_cumprod().front() > 0.99 && sched.alphas_cumprod().front() < 1.0,
           "initial alpha_cumprod");

    // Trailing timesteps for 50 steps: 999, 979, ..., 19
    const auto ts50 = sched.trailing_timesteps(50);
    expect(ts50.size() == 50, "50 trailing timesteps");
    expect(ts50.front() == 999 && ts50.back() == 19, "50 trailing bounds");
    for (std::size_t i = 1; i < ts50.size(); ++i)
        expect(ts50[i] < ts50[i - 1], "strictly decreasing");

    // Exact NumPy arange tie-break check: num_steps=48, index 3 is 936 (not 937)
    const auto ts48 = sched.trailing_timesteps(48);
    expect(ts48.size() == 48 && ts48[3] == 936, "48-step NumPy arange rounding at index 3");

    // Fixed-length exception vs Diffusers v0.39.0 at 998 steps: 998 valid timesteps, no -1
    const auto ts998 = sched.trailing_timesteps(998);
    expect(ts998.size() == 998 && ts998.front() == 999 && ts998.back() >= 0,
           "998-step fixed-length schedule stays in [0, 999]");

    // Timestep rounding must not depend on host rounding mode (checked at tie-sensitive 48 steps
    // too)
    const int saved_mode = std::fegetround();
    std::fesetround(FE_UPWARD);
    const auto ts_up = sched.trailing_timesteps(37);
    const auto ts48_up = sched.trailing_timesteps(48);
    std::fesetround(FE_DOWNWARD);
    const auto ts_down = sched.trailing_timesteps(37);
    const auto ts48_down = sched.trailing_timesteps(48);
    std::fesetround(saved_mode);
    expect(ts_up == ts_down, "37-step timesteps independent of fesetround");
    expect(ts48_up == ts48 && ts48_down == ts48, "48-step timesteps independent of fesetround");

    // Step v_prediction keeps finite values across all steps
    std::vector<float> sample(32, 0.25F);
    std::vector<float> pred(32, -0.1F);
    sched.step_v_prediction(pred.data(), 999, 50, sample.data(), sample.size(), Precision::kFp32);
    for (float v : sample)
        expect(std::isfinite(v), "finite step output");

    // Reject invalid step counts
    expect_throws([&] { (void)sched.trailing_timesteps(0); }, "0 steps");
    expect_throws([&] { (void)sched.trailing_timesteps(1001); }, ">1000 steps");

    // Timestep embedding sanity
    const auto te = timestep_embedding(999, 64);
    expect(te.size() == 64, "temb size");
    for (float v : te)
        expect(std::isfinite(v) && v >= -1.0001F && v <= 1.0001F, "temb bounded");
}

void test_runtime_config() {
    json valid = {
        {"precision", "fp16"},
        {"height", 480},
        {"width", 720},
        {"num_frames", 49},
        {"text_length", 226},
        {"text_vocab_size", 32128},
        {"text_embed_dim", 4096},
        {"inner_dim", 1920},
        {"latent_channels", 16},
        {"latent_frames", 13},
        {"latent_height", 60},
        {"latent_width", 90},
        {"vae_scale_factor_spatial", 8},
        {"vae_scale_factor_temporal", 4},
        {"vae_scaling_factor", 1.15258426},
        {"vae_init_latent_frames", 3},
        {"vae_init_output_frames", 9},
        {"vae_step_chunk_count", 5},
        {"vae_step_output_frames", 8},
        {"vae_cache_specs",
         json::array({{{"name", "cache_00"}, {"shape", json::array({1, 16, 2, 60, 90})}}})},
        {"num_train_timesteps", 1000},
        {"beta_start", 0.00085},
        {"beta_end", 0.012},
        {"snr_shift_scale", 3.0},
        {"default_num_inference_steps", 50},
        {"default_guidance_scale", 6.0},
        {"default_fps", 8.0},
    };
    const auto cfg = parse_runtime_config(valid.dump());
    expect(cfg.precision == Precision::kFp16 && cfg.num_frames == 49 && cfg.latent_frames == 13,
           "valid runtime config parsed");

    // Reject float truncation into integer field
    auto bad_float = valid;
    bad_float["height"] = 480.5;
    expect_throws([&] { (void)parse_runtime_config(bad_float.dump()); }, "float height rejected");

    // Reject boolean in integer field
    auto bad_bool = valid;
    bad_bool["num_frames"] = true;
    expect_throws([&] { (void)parse_runtime_config(bad_bool.dump()); }, "bool num_frames rejected");

    // Reject mismatched chunk frame sum
    auto bad_chunks = valid;
    bad_chunks["vae_step_chunk_count"] = 4;
    expect_throws([&] { (void)parse_runtime_config(bad_chunks.dump()); }, "chunk mismatch");

    // Reject duplicate cache names
    auto bad_dup = valid;
    bad_dup["vae_cache_specs"].push_back(valid["vae_cache_specs"][0]);
    expect_throws([&] { (void)parse_runtime_config(bad_dup.dump()); }, "duplicate cache name");

    // Reject latent_numel < 16 (TorchCpuGenerator requires >= 16 elements)
    auto bad_small = valid;
    bad_small["height"] = 16;
    bad_small["width"] = 16;
    bad_small["latent_height"] = 2;
    bad_small["latent_width"] = 2;
    bad_small["num_frames"] = 1;
    bad_small["latent_frames"] = 1;
    bad_small["latent_channels"] = 1;
    bad_small["vae_init_latent_frames"] = 1;
    bad_small["vae_init_output_frames"] = 1;
    bad_small["vae_step_chunk_count"] = 0;
    bad_small["vae_step_output_frames"] = 0;
    expect_throws([&] { (void)parse_runtime_config(bad_small.dump()); },
                  "latent_numel < 16 rejected");

    // Reject tiny vae_scaling_factor whose float32 reciprocal overflows to infinity
    auto bad_inv_scale = valid;
    bad_inv_scale["vae_scaling_factor"] = 1e-39;
    expect_throws([&] { (void)parse_runtime_config(bad_inv_scale.dump()); },
                  "non-finite float32 1/vae_scaling_factor rejected");

    // Reject tiny default_fps that would overflow frame timestamps to infinity
    auto bad_fps = valid;
    bad_fps["default_fps"] = 1e-309;
    expect_throws([&] { (void)parse_runtime_config(bad_fps.dump()); }, "tiny default_fps rejected");

    // Reject duplicate JSON key in runtime.json
    std::string dup_cfg = valid.dump();
    const auto h_pos = dup_cfg.find("\"height\":480");
    expect(h_pos != std::string::npos, "found height in sample runtime config");
    dup_cfg.replace(h_pos, 12, "\"height\":16,\"height\":480");
    expect_throws([&] { (void)parse_runtime_config(dup_cfg); },
                  "duplicate key in runtime.json rejected");
}

void test_random_builtin() {
    TorchCpuGenerator g1(42);
    TorchCpuGenerator g2(42);
    std::vector<float> a(37), b(37);
    g1.normal(a.data(), a.size());
    g2.normal(b.data(), b.size());
    expect(a == b, "deterministic RNG");
    for (float v : a)
        expect(std::isfinite(v), "finite normal draw");
    expect_throws([&] { g1.normal(a.data(), 8); }, "count < 16 rejected");
}

void run_tokenize_parity(const std::string& tok_path, const std::string& cases_path) {
    std::ifstream tf(tok_path, std::ios::binary);
    if (!tf)
        throw std::runtime_error("cannot open tokenizer JSON: " + tok_path);
    const std::string tok_str((std::istreambuf_iterator<char>(tf)), {});
    const T5Tokenizer tok(tok_str.data(), tok_str.size());

    std::ifstream cf(cases_path);
    if (!cf)
        throw std::runtime_error("cannot open cases JSONL: " + cases_path);
    std::string line;
    std::size_t checked = 0;
    while (std::getline(cf, line)) {
        if (line.empty())
            continue;
        const auto item = json::parse(line);
        const auto prompt = item.at("prompt").get<std::string>();
        const auto length = item.at("length").get<std::size_t>();
        const auto expected = item.at("ids").get<std::vector<std::int32_t>>();
        const auto actual = tok.encode_padded(prompt, length);
        if (actual != expected) {
            std::ostringstream msg;
            msg << "tokenizer parity mismatch on case " << checked << " prompt=" << prompt;
            for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
                if (actual[i] != expected[i]) {
                    msg << " first diff at " << i << ": actual=" << actual[i]
                        << " expected=" << expected[i];
                    break;
                }
            }
            throw std::runtime_error(msg.str());
        }
        ++checked;
    }
    expect(checked > 0, "at least one tokenizer parity case checked");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            test_tokenizer_builtin();
            test_rounding_and_scheduler();
            test_runtime_config();
            test_random_builtin();
            std::cout << "cogvideo host tests passed\n";
            return 0;
        }
        const std::string mode(argv[1]);
        if (mode == "--tokenize" && argc == 4) {
            run_tokenize_parity(argv[2], argv[3]);
            return 0;
        }
        if (mode == "--scheduler" && (argc == 3 || argc == 7)) {
            const int steps = std::stoi(argv[2]);
            const int num_train = argc == 7 ? std::stoi(argv[3]) : 1000;
            const double beta_start = argc == 7 ? std::stod(argv[4]) : 0.00085;
            const double beta_end = argc == 7 ? std::stod(argv[5]) : 0.012;
            const double snr_shift = argc == 7 ? std::stod(argv[6]) : 3.0;
            CogVideoXDDIMScheduler sched(num_train, beta_start, beta_end, snr_shift);
            const auto ts = sched.trailing_timesteps(steps);
            const auto& alphas = sched.alphas_cumprod();
            const std::size_t preview = std::min<std::size_t>(5, alphas.size());
            json out = {
                {"timesteps", ts},
                {"alphas_cumprod", alphas},
                {"alphas_cumprod_head",
                 std::vector<double>(alphas.begin(), alphas.begin() + preview)},
                {"alphas_cumprod_tail", std::vector<double>(alphas.end() - preview, alphas.end())},
            };
            std::cout << std::setprecision(17) << out.dump() << "\n";
            return 0;
        }
        if (mode == "--normal" && argc == 4) {
            const auto seed = static_cast<std::uint32_t>(std::stoul(argv[2]));
            const auto count = static_cast<std::size_t>(std::stoull(argv[3]));
            std::vector<float> vals(count);
            TorchCpuGenerator gen(seed);
            gen.normal(vals.data(), count);
            std::cout << json(vals).dump() << "\n";
            return 0;
        }
        if (mode == "--temb" && argc == 4) {
            const int t = std::stoi(argv[2]);
            const int dim = std::stoi(argv[3]);
            std::cout << json(timestep_embedding(t, dim)).dump() << "\n";
            return 0;
        }
        std::cerr << "Usage: " << argv[0]
                  << " [--tokenize TOK CASES | --scheduler STEPS | --normal SEED COUNT | --temb T "
                     "DIM]\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}

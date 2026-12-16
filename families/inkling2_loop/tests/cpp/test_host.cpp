/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/inkling2_loop/runtime/bf16.h"
#include "families/inkling2_loop/runtime/chat_encoder.h"
#include "families/inkling2_loop/runtime/experts.h"
#include "families/inkling2_loop/runtime/json_util.h"
#include "families/inkling2_loop/runtime/native_decoder.h"
#include "families/inkling2_loop/runtime/native_visual.h"
#include "families/inkling2_loop/runtime/sampler.h"
#include "families/inkling2_loop/runtime/tokenizer.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unicode/unistr.h>
#include <vector>

using namespace trtmc::inkling2_loop;

namespace {

void check(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(std::string("test_inkling2_loop_host failed: ") + msg);
}

template <typename Fn>
void check_throws_invalid(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, msg);
}

nlohmann::json make_added_token(std::int32_t id, const std::string& content, bool special) {
    return {
        {"id", id},        {"content", content},  {"single_word", false}, {"lstrip", false},
        {"rstrip", false}, {"normalized", false}, {"special", special},
    };
}

nlohmann::json build_minimal_tokenizer_doc() {
    nlohmann::json vocab = nlohmann::json::object();
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const int cp = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) ? b : extra++;
        icu::UnicodeString u(static_cast<UChar32>(cp));
        std::string utf8;
        u.toUTF8String(utf8);
        vocab[utf8] = b;
    }
    vocab["he"] = 256;
    vocab["ll"] = 257;
    vocab["llo"] = 258;
    vocab["hello"] = 259;

    return {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {
             {"type", "Sequence"},
             {"pretokenizers",
              {
                  {
                      {"type", "Split"},
                      {"pattern",
                       {{"Regex",
                         R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
                      {"behavior", "Isolated"},
                      {"invert", false},
                  },
                  {
                      {"type", "ByteLevel"},
                      {"add_prefix_space", false},
                      {"trim_offsets", true},
                      {"use_regex", false},
                  },
              }},
         }},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model",
         {
             {"type", "BPE"},
             {"dropout", nullptr},
             {"unk_token", nullptr},
             {"byte_fallback", false},
             {"fuse_unk", false},
             {"continuing_subword_prefix", nullptr},
             {"end_of_word_suffix", nullptr},
             {"ignore_merges", true},
             {"vocab", vocab},
             {"merges", {"h e", "l l", "ll o", "he llo"}},
         }},
        {"added_tokens",
         {
             make_added_token(260, "<|message_user|>", true),
             make_added_token(261, "<|message_model|>", true),
             make_added_token(262, "<|message_system|>", true),
             make_added_token(263, "<|message_tool|>", true),
             make_added_token(264, "<|content_text|>", true),
             make_added_token(265, "<|content_image|>", true),
             make_added_token(266, "<|content_thinking|>", true),
             make_added_token(267, "<|content_model_end_sampling|>", true),
             make_added_token(268, "<|end_message|>", true),
             make_added_token(269, "<|image_token|>", true),
         }},
    };
}

void test_tokenizer_and_chat() {
    const auto base_doc = build_minimal_tokenizer_doc();
    Tokenizer tok(base_doc.dump(), 270);
    const auto ids = tok.encode_ordinary("hello");
    check(ids.size() == 1 && ids[0] == 259, "BPE ignore_merges direct lookup");
    check(tok.decode(ids, true) == "hello", "ByteLevel round-trip decode");
    check(tok.decode({260, 259, 268}, true) == "hello", "skip_special_tokens=true");
    check(tok.decode({260, 259, 268}, false) == "<|message_user|>hello<|end_message|>",
          "skip_special_tokens=false");

    // Unicode maximal-subpart lossy UTF-8 replacement: truncated 3-byte E2 82 -> single U+FFFD.
    check(tok.decode({0xE2, 0x82}, true) == "\xEF\xBF\xBD",
          "truncated 3-byte UTF-8 emits single U+FFFD");
    check(tok.decode({0xF0, 0x9F, 0x98}, true) == "\xEF\xBF\xBD",
          "truncated 4-byte UTF-8 emits single U+FFFD");

    // Bounded encode_ordinary stops at max_tokens.
    check_throws_invalid([&]() { (void)tok.encode_ordinary("hello world again", 1); },
                         "encode_ordinary enforces max_tokens");

    // Actual BPE merge application (ignore_merges = false) and whole-token ByteLevel fallback.
    {
        auto bpe_doc = base_doc;
        bpe_doc["model"]["ignore_merges"] = false;
        bpe_doc["model"]["vocab"]["a\xE2\x98\x83"] = 260; // mixed mapped 'a' + unmapped U+2603
        for (auto& item : bpe_doc["added_tokens"])
            item["id"] = item["id"].get<std::int32_t>() + 1;
        Tokenizer bpe_tok(bpe_doc.dump(), 271);
        const auto merged = bpe_tok.encode_ordinary("hello");
        check(merged.size() == 1 && merged[0] == 259, "BPE merge chain h+e, l+l, ll+o, he+llo");
        check(bpe_tok.decode({260}, true) == "a\xE2\x98\x83",
              "ByteLevel whole-token fallback preserves mixed token verbatim");
        const auto with_spec =
            bpe_tok.encode_with_special("<|message_user|>hello \xC3\xA9<|end_message|>", 16);
        // Expected: <|message_user|>(261), hello(259), ' '(32), 0xC3(195), 0xA9(169),
        // <|end_message|>(269).
        check(with_spec.size() == 6 && with_spec[0] == 261 && with_spec[1] == 259 &&
                  with_spec[2] == 32 && with_spec[3] == 195 && with_spec[4] == 169 &&
                  with_spec[5] == 269,
              "encode_with_special matches literal added tokens around ordinary Unicode BPE text");
        check(bpe_tok.decode(with_spec, true) == "hello \xC3\xA9",
              "encode_with_special round-trips ordinary Unicode text with special tokens stripped");
        // Pre-BPE byte bound rejects oversized single piece before building BPE nodes.
        const std::string long_word(128, 'a');
        check_throws_invalid([&]() { (void)bpe_tok.encode_ordinary(long_word, 4); },
                             "pre-BPE byte bound rejects oversized piece");
    }

    // Reject base-vocab gap filled by an added token, and duplicate BPE merge pairs.
    {
        auto gap_doc = base_doc;
        gap_doc["model"]["vocab"]["a\xE2\x98\x83"] = 270;
        check_throws_invalid([&]() { (void)Tokenizer(gap_doc.dump(), 271); },
                             "reject base vocab gap filled by added tokens");
    }
    {
        auto dup_merge = base_doc;
        dup_merge["model"]["merges"] = nlohmann::json::array({"h e", "l l", "h e"});
        check_throws_invalid([&]() { (void)Tokenizer(dup_merge.dump(), 270); },
                             "reject duplicate BPE merge pair separated by competing rule");
    }

    // Validate special token IDs against tokenizer: accept exact match, reject swapped roles.
    {
        const SpecialTokenIds good{260, 261, 262, 263, 264, 265, 266, 267, 268, 269};
        validate_special_token_ids(tok, good);
        SpecialTokenIds swapped = good;
        std::swap(swapped.message_user, swapped.message_model);
        check_throws_invalid([&]() { validate_special_token_ids(tok, swapped); },
                             "reject swapped role token IDs against tokenizer.json");
        SpecialTokenIds bad_img = good;
        bad_img.image_token = good.message_user;
        check_throws_invalid([&]() { validate_special_token_ids(tok, bad_img); },
                             "reject image_token colliding with chat control token");
        auto non_spec = base_doc;
        non_spec["added_tokens"][0]["special"] = false;
        Tokenizer non_spec_tok(non_spec.dump(), 270);
        check_throws_invalid([&]() { validate_special_token_ids(non_spec_tok, good); },
                             "reject non-special chat control token");
    }

    // Reject vocabulary holes, mixed merge formats, and unknown merge tokens.
    check_throws_invalid([&]() { (void)Tokenizer(base_doc.dump(), 271); },
                         "reject vocabulary holes");
    {
        auto bad_mix = base_doc;
        bad_mix["model"]["merges"] =
            nlohmann::json::array({"h e", nlohmann::json::array({"l", "l"})});
        check_throws_invalid([&]() { (void)Tokenizer(bad_mix.dump(), 270); },
                             "reject mixed BPE merge formats");
    }
    {
        auto bad_ref = base_doc;
        bad_ref["model"]["merges"].push_back("he x");
        check_throws_invalid([&]() { (void)Tokenizer(bad_ref.dump(), 270); },
                             "reject merge referencing unknown token");
    }

    // Strict JSON parser rejects embedded NUL bytes with trailing data.
    const std::string with_nul("{\"a\":1}\0trailing", 16);
    check_throws_invalid([&]() { (void)parse_json_strict(with_nul); },
                         "reject embedded NUL byte with trailing data in JSON");

    SpecialTokenIds st{260, 261, 262, 263, 264, 265, 266, 267, 268, 269};
    check(normalize_reasoning_effort(false, std::nullopt) == "0", "enable_thinking=false -> 0");
    check(normalize_reasoning_effort(true, std::nullopt) == "0.9", "enable_thinking=true -> 0.9");
    check(normalize_reasoning_effort(std::nullopt, "low") == "0.2", "reasoning_effort=low -> 0.2");
    check(normalize_reasoning_effort(std::nullopt, "max") == "0.99",
          "reasoning_effort=max -> 0.99");

    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(ChatPart{ChatPartKind::Image, {}, 3});
    user.parts.push_back(ChatPart{ChatPartKind::Text, "hello", 0});
    const auto encoded = encode_chat_messages(tok, st, {user}, "0", 128);
    // System effort message first, then image part (3 image tokens), then text part.
    check(encoded.front() == st.message_system, "system effort emitted before user");
    check(encoded.back() == st.end_message, "ends with end_message");
    int img_count = 0;
    for (int id : encoded) {
        if (id == st.image_token)
            ++img_count;
    }
    check(img_count == 3, "exact image token count");
}

void test_visual_preprocessing() {
    VisualConfig cfg{};
    cfg.max_tokens = 16;
    cfg.patch_size = 2;
    cfg.spatial_merge_size = 2;
    cfg.tile_height = 4;
    cfg.tile_width = 4;
    cfg.pad_value = -1.0F;
    cfg.rescale_factor = 1.0F / 255.0F;
    cfg.image_mean = {0.5F, 0.5F, 0.5F};
    cfg.image_std = {0.5F, 0.5F, 0.5F};
    cfg.posemb_grid_size = 4;
    cfg.head_dim = 8;
    cfg.rope_theta = 100.0F;
    cfg.text_hidden_size = 64;

    check(compute_image_token_count(3, 2, cfg) == 1, "compute_image_token_count 3x2 -> 1");
    {
        auto bad = cfg;
        bad.image_std[0] = 1.0e-38F;
        bad.image_mean[0] = 1.0e30F;
        check_throws_invalid([&]() { validate_visual_config(bad); },
                             "reject overflowing FP32 visual normalization");
    }
    {
        auto bad = cfg;
        bad.rescale_factor = 1.0e-38F;
        bad.image_mean[0] = 1.0F;
        check_throws_invalid([&]() { validate_visual_config(bad); },
                             "reject collapsed FP32 visual normalization");
    }

    // 3x2 RGB image -> padded to 1x1 tile (4x4), 4 patches (2x2), 1 visual token.
    std::vector<std::uint8_t> rgb(3 * 2 * 3, 255);
    const auto prep = prepare_image_inputs(rgb.data(), 3, 2, cfg);
    check(prep.grid_rows == 1 && prep.grid_cols == 1, "1x1 tile grid");
    check(prep.num_tokens == 1 && prep.num_patches == 4, "1 token, 4 patches");

    // In-bounds pixel 255 -> (255/255 - 0.5)/0.5 = +1.0 -> bf16 0x3F80.
    check(prep.patches_bf16[0] == float_to_bf16(1.0F), "in-bounds pixel normalization");
    // Out-of-bounds pixel (row 2, col 0 -> mr=1, mc=0 -> patch index 2, pixel 0) uses pad=-1.0.
    const float expected_pad = (-1.0F / 255.0F - 0.5F) / 0.5F;
    const std::size_t patch_feat = 3U * 2U * 2U;
    check(prep.patches_bf16[2U * patch_feat] == float_to_bf16(expected_pad),
          "out-of-bounds pad=-1.0 normalization");

    // FMA-contraction sensitivity regression: distinguish contracted FMA from separate IEEE FP32
    // rounding using an independently rounded oracle across every sample in the sweep.
    {
        auto fma_cfg = cfg;
        fma_cfg.image_mean = {1.0F, 0.456F, 0.406F};
        fma_cfg.image_std = {1.0F, 0.224F, 0.225F};
        std::vector<std::uint8_t> sweep(4 * 4 * 3, 0);
        for (int p = 0; p < 16; ++p) {
            sweep[static_cast<std::size_t>(p) * 3U + 0U] =
                p == 0 ? 255U : static_cast<std::uint8_t>((p * 17) & 0xFF);
            sweep[static_cast<std::size_t>(p) * 3U + 1U] =
                static_cast<std::uint8_t>((p * 31 + 5) & 0xFF);
            sweep[static_cast<std::size_t>(p) * 3U + 2U] =
                static_cast<std::uint8_t>((p * 53 + 11) & 0xFF);
        }
        const auto fma_prep = prepare_image_inputs(sweep.data(), 4, 4, fma_cfg);
        auto uncontracted_norm = [](std::uint8_t byte_val, float rf, float mean, float stdv) {
            volatile float raw = static_cast<float>(byte_val);
            volatile float scaled = raw * rf;
            volatile float shifted = scaled - mean;
            volatile float normed = shifted / stdv;
            return float_to_bf16(normed);
        };
        const float rf = static_cast<float>(1.0 / 255.0);
        // Pixel (row=0, col=0) channel 0 is 255: separate FP32 rounding yields 255*rf == 1.0 ->
        // 1.0 - 1.0 == 0.0, whereas contracted FMA yields a non-zero residual.
        check(fma_prep.patches_bf16[0] == 0x0000U,
              "pixel 255 with mean=1.0 produces exact zero without FMA contraction");
        for (int pr = 0; pr < 2; ++pr) {
            for (int pc = 0; pc < 2; ++pc) {
                const std::size_t patch_idx =
                    static_cast<std::size_t>(pr) * 2U + static_cast<std::size_t>(pc);
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int y = pr * 2 + dy;
                        const int x = pc * 2 + dx;
                        const std::size_t src =
                            (static_cast<std::size_t>(y) * 4U + static_cast<std::size_t>(x)) * 3U;
                        const std::size_t dst =
                            patch_idx * 12U +
                            (static_cast<std::size_t>(dy) * 2U + static_cast<std::size_t>(dx)) * 3U;
                        for (int c = 0; c < 3; ++c) {
                            const std::uint16_t want =
                                uncontracted_norm(sweep[src + static_cast<std::size_t>(c)], rf,
                                                  fma_cfg.image_mean[static_cast<std::size_t>(c)],
                                                  fma_cfg.image_std[static_cast<std::size_t>(c)]);
                            check(fma_prep.patches_bf16[dst + static_cast<std::size_t>(c)] == want,
                                  "FMA-sensitive pixel normalization matches uncontracted oracle");
                        }
                    }
                }
            }
        }
    }

    // Bilinear weights sum to 1.0 for every patch.
    for (std::size_t p = 0; p < 4U; ++p) {
        const float sum = prep.interp_weights[4U * p + 0U] + prep.interp_weights[4U * p + 1U] +
                          prep.interp_weights[4U * p + 2U] + prep.interp_weights[4U * p + 3U];
        check(std::fabs(sum - 1.0F) < 1.0e-5F, "bilinear weights sum to 1");
    }

    // CLS token at index 0 has cos=1, sin=0; patch (row=0, col=1) -> 1-indexed (h=1, w=2).
    for (int d = 0; d < 8; ++d) {
        check(prep.cos[static_cast<std::size_t>(d)] == 1.0F, "CLS cos == 1");
        check(prep.sin[static_cast<std::size_t>(d)] == 0.0F, "CLS sin == 0");
    }
    // Patch index 1 is (mr=0, mc=1) -> pos_w = 2, pos_h = 1; first half is width, second half
    // height.
    const std::size_t p1_off = 2U * 8U; // index 1 + 1 = 2
    check(std::fabs(prep.cos[p1_off] - std::cos(2.0F)) < 1.0e-5F, "axial RoPE width first");
    check(std::fabs(prep.cos[p1_off + 4U] - std::cos(1.0F)) < 1.0e-5F, "axial RoPE height second");
}

void test_sampler() {
    Sampler greedy(SamplingParams{0.0, 0, 1.0, 7});
    const float logits[4] = {-1.0F, 3.5F, 2.0F, 0.0F};
    check(greedy.next(logits, 4) == 1, "greedy argmax");

    // top_k == 0 disables top-k truncation (equivalent to full vocabulary) and can pick non-argmax.
    const float flat_logits[4] = {0.0F, 0.1F, 0.0F, 0.0F};
    Sampler full_zero(SamplingParams{1.0, 0, 1.0, 42});
    Sampler full_explicit(SamplingParams{1.0, 4, 1.0, 42});
    bool saw_non_argmax = false;
    for (int step = 0; step < 32; ++step) {
        const auto a = full_zero.next(flat_logits, 4);
        const auto b = full_explicit.next(flat_logits, 4);
        check(a == b, "top_k=0 matches explicit full-vocabulary sampling");
        if (a != 1)
            saw_non_argmax = true;
    }
    check(saw_non_argmax, "positive temperature top_k=0 selects non-argmax token");

    bool threw = false;
    try {
        (void)Sampler(SamplingParams{0.0, 0, 0.0, -1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "reject top_p == 0");
}

void test_bounded_expert_cache() {
    BoundedExpertCache cache(10U);
    int loads = 0;
    auto loader = [&](char tag) {
        return [&, tag]() {
            ++loads;
            return std::vector<char>(4U, tag);
        };
    };
    check(cache.get_or_load(1U, loader('a'))[0] == 'a', "load key 1");
    check(cache.get_or_load(2U, loader('b'))[0] == 'b', "load key 2");
    check(cache.bytes() == 8U && cache.size() == 2U, "two entries fit cap");
    // Touch key 1 so key 2 becomes LRU victim.
    check(cache.get_or_load(1U, loader('x'))[0] == 'a', "cache hit key 1");
    check(loads == 2, "key 1 served from cache");
    check(cache.get_or_load(3U, loader('c'))[0] == 'c', "load key 3 evicts key 2");
    check(cache.bytes() == 8U && cache.contains(1U) && !cache.contains(2U) && cache.contains(3U),
          "LRU eviction keeps key 1 and key 3 within cap");
}

class FakeTrtModule final : public trtmc::ITrtModule {
  public:
    struct Spec {
        bool is_input{true};
        trtmc::DType dtype{trtmc::DType::kFloat32};
        std::vector<std::int64_t> shape;
        std::vector<std::int64_t> pmin;
        std::vector<std::int64_t> pmax;
    };
    std::map<std::string, Spec> specs;
    bool healthy{true};
    int forward_calls{0};

    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        ++forward_calls;
        throw std::runtime_error("unexpected forward in FakeTrtModule");
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override {
        throw std::runtime_error("unexpected forward_device");
    }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override {
        std::vector<trtmc::TensorInfo> out;
        for (const auto& [name, s] : specs) {
            if (s.is_input)
                out.push_back(trtmc::TensorInfo{name, s.shape, s.dtype});
        }
        return out;
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        std::vector<trtmc::TensorInfo> out;
        for (const auto& [name, s] : specs) {
            if (!s.is_input)
                out.push_back(trtmc::TensorInfo{name, s.shape, s.dtype});
        }
        return out;
    }
    bool has_input(const std::string& name) const override {
        const auto it = specs.find(name);
        return it != specs.end() && it->second.is_input;
    }
    bool has_output(const std::string& name) const override {
        const auto it = specs.find(name);
        return it != specs.end() && !it->second.is_input;
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return specs.at(name).dtype;
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        return specs.at(name).shape;
    }
    std::vector<std::int64_t> input_profile_shape(const std::string& name, std::int32_t prof,
                                                  trtmc::ProfileShapeSelector sel) const override {
        const auto& s = specs.at(name);
        if (prof == 1)
            return s.pmin;
        return sel == trtmc::ProfileShapeSelector::kMin ? s.pmin : s.pmax;
    }
    std::int32_t optimization_profile_count() const override { return 2; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string& name) const override {
        return static_cast<std::int32_t>(specs.at(name).shape.size());
    }
    bool input_is_dynamic(const std::string& name) const override {
        const auto& s = specs.at(name);
        for (const auto d : s.shape) {
            if (d < 0)
                return true;
        }
        return !s.pmin.empty() && s.pmin != s.pmax;
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return healthy; }
    void keep_alive(std::shared_ptr<void>) override {}
};

void test_tokenizer_hardening_and_trie() {
    // Reject unsupported BPE options mirrored from builder.
    for (const auto& [field, bad_val] : std::vector<std::pair<std::string, nlohmann::json>>{
             {"dropout", 0.1},
             {"unk_token", "<unk>"},
             {"byte_fallback", true},
             {"fuse_unk", true},
             {"continuing_subword_prefix", "##"},
             {"end_of_word_suffix", "</w>"},
         }) {
        auto doc = build_minimal_tokenizer_doc();
        doc["model"][field] = bad_val;
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 270); },
                             "reject unsupported BPE model option");
    }

    // Reject duplicate added_token ID or content and conflicting base-vocab content.
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["added_tokens"].push_back(make_added_token(270, "<|message_user|>", true));
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 271); },
                             "reject duplicate added_token literal");
    }
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["added_tokens"].push_back(make_added_token(270, "hello", false));
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 271); },
                             "reject added_token conflicting with base vocab content");
    }
    // Reject swapped fresh added_tokens IDs (HF assigns fresh IDs sequentially in array order).
    {
        auto doc = build_minimal_tokenizer_doc();
        std::swap(doc["added_tokens"][0], doc["added_tokens"][1]);
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 270); },
                             "reject swapped fresh added_tokens IDs");
    }
    // Reject missing mandatory ByteLevel and AddedToken fields required by HF Tokenizer.from_str.
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["pre_tokenizer"]["pretokenizers"][1].erase("trim_offsets");
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 270); },
                             "reject ByteLevel pre_tokenizer missing trim_offsets");
    }
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["decoder"].erase("trim_offsets");
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 270); },
                             "reject ByteLevel decoder missing trim_offsets");
    }
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["post_processor"] = {{"type", "ByteLevel"}, {"add_prefix_space", true}};
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 270); },
                             "reject ByteLevel post_processor missing trim_offsets");
    }
    for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
        auto doc = build_minimal_tokenizer_doc();
        doc["added_tokens"][0].erase(flag);
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 270); },
                             "reject added_token missing mandatory flag");
    }
    // Accept legacy string BPE merge table with #version header while rejecting mixed formats.
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["model"]["ignore_merges"] = false;
        doc["model"]["merges"] = {"#version: 0.2", "h e", "l l", "ll o", "he llo"};
        const Tokenizer tok(doc.dump(), 270);
        check(tok.encode_ordinary("hello") == std::vector<std::int32_t>{259},
              "skip #version header in legacy string BPE merges");
    }
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["model"]["merges"] =
            nlohmann::json::array({"#version: 0.2", nlohmann::json::array({"h", "e"})});
        check_throws_invalid([&] { (void)Tokenizer(doc.dump(), 270); },
                             "reject mixed #version string header with array merge pair");
    }
    // Allow added_token annotating its existing base vocab ID.
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["added_tokens"].push_back(make_added_token(259, "hello", false));
        Tokenizer tok(doc.dump(), 270);
        const auto ids = tok.encode_with_special("hello", 8);
        check(ids == std::vector<std::int32_t>{259}, "base vocab annotation in added_tokens ok");
    }

    // Leftmost-longest Trie matching with overlapping added-token prefixes + incremental budget
    // cap.
    {
        auto doc = build_minimal_tokenizer_doc();
        doc["added_tokens"].push_back(make_added_token(270, "<|message_user|>x", true));
        Tokenizer tok(doc.dump(), 271);
        const auto ids = tok.encode_with_special("<|message_user|>x<|message_user|>", 8);
        check(ids == std::vector<std::int32_t>({270, 260}),
              "Trie prefers longest match at leftmost position");
        std::string huge = "<|message_user|><|message_user|>" + std::string(10000, 'a');
        check_throws_invalid([&] { (void)tok.encode_with_special(huge, 4); },
                             "single-pass matcher enforces remaining token budget");
    }
}

void test_float32_rgb_and_visual_bounds_and_bindings() {
    VisualConfig cfg{};
    cfg.max_tokens = 16;
    cfg.num_heads = 4;
    cfg.patch_size = 2;
    cfg.spatial_merge_size = 2;
    cfg.tile_height = 4;
    cfg.tile_width = 4;
    cfg.posemb_grid_size = 4;
    cfg.head_dim = 8;
    cfg.text_hidden_size = 16;

    // Parity between Float32 [0, 1] and UInt8 [0, 255].
    std::vector<std::uint8_t> u8(3 * 3 * 3);
    std::vector<float> f32(3 * 3 * 3);
    for (std::size_t i = 0; i < u8.size(); ++i) {
        u8[i] = static_cast<std::uint8_t>((i * 29U) % 256U);
        f32[i] = static_cast<float>(u8[i]) / 255.0F;
    }
    const auto p_u8 = prepare_image_inputs(u8.data(), 3, 3, cfg);
    const auto p_f32 = prepare_image_inputs_f32(f32.data(), 3, 3, cfg);
    check(p_u8.patches_bf16 == p_f32.patches_bf16,
          "float32 [0,1] RGB preprocessing matches uint8 preprocessing");

    // Reject NaN, Inf, negative, and >1 float32 pixels.
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(), -0.01F, 1.01F}) {
        auto bad_f32 = f32;
        bad_f32[0] = bad;
        check_throws_invalid([&] { (void)prepare_image_inputs_f32(bad_f32.data(), 3, 3, cfg); },
                             "reject out-of-range or non-finite float32 RGB pixel");
    }

    // Reject visual max_tokens that overflows attention score limit for large merge_size/heads.
    VisualConfig huge_cfg = cfg;
    huge_cfg.num_heads = 16;
    huge_cfg.spatial_merge_size = 4;
    huge_cfg.tile_height = 8;
    huge_cfg.tile_width = 8;
    huge_cfg.max_tokens = 1024;
    check_throws_invalid([&] { validate_visual_config(huge_cfg); },
                         "reject visual max_tokens overflowing attention score budget");

    // Reject fixed 1-row output binding when max_tokens > 1 / chunk > 1.
    auto make_visual_mod = [&](std::vector<std::int64_t> feat_shape) {
        auto m = std::make_unique<FakeTrtModule>();
        const std::int64_t pf = 3 * cfg.patch_size * cfg.patch_size;
        const std::int64_t mu = cfg.spatial_merge_size * cfg.spatial_merge_size;
        const std::int64_t mp = cfg.max_tokens * mu;
        m->specs["patches"] = {true, trtmc::DType::kBFloat16, {-1, pf}, {mu, pf}, {mp, pf}};
        m->specs["interp_indices"] = {true, trtmc::DType::kInt32, {-1, 4}, {mu, 4}, {mp, 4}};
        m->specs["interp_weights"] = {true, trtmc::DType::kFloat32, {-1, 4}, {mu, 4}, {mp, 4}};
        m->specs["cos"] = {true,
                           trtmc::DType::kFloat32,
                           {-1, cfg.head_dim},
                           {mu + 1, cfg.head_dim},
                           {mp + 1, cfg.head_dim}};
        m->specs["sin"] = {true,
                           trtmc::DType::kFloat32,
                           {-1, cfg.head_dim},
                           {mu + 1, cfg.head_dim},
                           {mp + 1, cfg.head_dim}};
        m->specs["features"] = {false, trtmc::DType::kBFloat16, std::move(feat_shape), {}, {}};
        return m;
    };
    {
        NativeVisualEncoder ok_enc(make_visual_mod({-1, cfg.text_hidden_size}),
                                   make_visual_mod({-1, cfg.text_hidden_size}), cfg);
        check(ok_enc.config().max_tokens == cfg.max_tokens, "dynamic visual output accepted");
    }
    {
        // Real TrtModuleImpl exposes concrete kOPT input shapes and kMAX output shapes per profile.
        auto m_var = make_visual_mod({cfg.max_tokens, cfg.text_hidden_size});
        m_var->specs["patches"].shape[0] = 4;
        m_var->specs["interp_indices"].shape[0] = 4;
        m_var->specs["interp_weights"].shape[0] = 4;
        m_var->specs["cos"].shape[0] = 5;
        m_var->specs["sin"].shape[0] = 5;
        auto m_min = make_visual_mod({1, cfg.text_hidden_size});
        NativeVisualEncoder ok_trt_enc(std::move(m_var), std::move(m_min), cfg);
        check(ok_trt_enc.config().max_tokens == cfg.max_tokens,
              "concrete variable+1-tile visual binding shapes accepted");
    }
    check_throws_invalid(
        [&] {
            (void)NativeVisualEncoder(make_visual_mod({1, cfg.text_hidden_size}),
                                      make_visual_mod({1, cfg.text_hidden_size}), cfg);
        },
        "reject fixed 1-row visual output when max_tokens > 1");
    check_throws_invalid(
        [&] {
            (void)NativeVisualEncoder(make_visual_mod({cfg.max_tokens, cfg.text_hidden_size}),
                                      make_visual_mod({cfg.max_tokens, cfg.text_hidden_size}), cfg);
        },
        "reject fixed max_tokens-row visual output when 1-tile profile requires 1 row");

    FakeTrtModule dec_mod;
    dec_mod.specs["token_ids"] = {true, trtmc::DType::kInt32, {8}, {1}, {16}};
    validate_decoder_binding_shape(dec_mod, "token_ids", true, trtmc::DType::kInt32, {-1});
    dec_mod.specs["static_tok"] = {true, trtmc::DType::kInt32, {8}, {8}, {8}};
    check_throws_invalid(
        [&] {
            validate_decoder_binding_shape(dec_mod, "static_tok", true, trtmc::DType::kInt32, {-1});
        },
        "reject static decoder input when dynamic axis is required");
    dec_mod.specs["hidden_states_1"] = {false, trtmc::DType::kBFloat16, {1, 64}, {}, {}};
    dec_mod.specs["hidden_states_2"] = {false, trtmc::DType::kBFloat16, {2, 64}, {}, {}};
    dec_mod.specs["hidden_states_16"] = {false, trtmc::DType::kBFloat16, {16, 64}, {}, {}};
    check_throws_invalid(
        [&] {
            validate_decoder_binding_shape(dec_mod, "hidden_states_1", false,
                                           trtmc::DType::kBFloat16, {-16, 64});
        },
        "reject fixed 1-row decoder output on chunk=16 prefill profile");
    check_throws_invalid(
        [&] {
            validate_decoder_binding_shape(dec_mod, "hidden_states_2", false,
                                           trtmc::DType::kBFloat16, {-16, 64});
        },
        "reject fixed 2-row decoder output on chunk=16 prefill profile");
    check_throws_invalid(
        [&] {
            validate_decoder_binding_shape(dec_mod, "hidden_states_2", false,
                                           trtmc::DType::kBFloat16, {-1, 64});
        },
        "reject fixed 2-row decoder output on decode profile");
    validate_decoder_binding_shape(dec_mod, "hidden_states_16", false, trtmc::DType::kBFloat16,
                                   {-16, 64});
    validate_decoder_binding_shape(dec_mod, "hidden_states_1", false, trtmc::DType::kBFloat16,
                                   {-1, 64});

    // Reject request if sibling decode module alone became unusable on the shared stream.
    FakeTrtModule pre_ok;
    FakeTrtModule dec_bad;
    validate_profile_pair_ready(pre_ok, dec_bad, "embed");
    dec_bad.healthy = false;
    bool pair_threw = false;
    try {
        validate_profile_pair_ready(pre_ok, dec_bad, "embed");
    } catch (const std::runtime_error&) {
        pair_threw = true;
    }
    check(pair_threw, "reject dual-profile pair when decode module alone is unusable");
}

void test_mxfp8_nan_rejection_and_sliding_window_native() {
    // Reject E4M3 NaN weight bytes (0x7F and 0xFF) in MXFP8 records at load.
    const ExpertGeometry geom{32, 32, 2, 1, ExpertFormat::kMxfp8};
    const std::size_t w13_q = 64U * 32U;
    const std::size_t w13_s = 64U * 1U;
    const std::size_t w2_q = 32U * 32U;
    const std::size_t w2_s = 32U * 1U;
    std::vector<char> rec(4U + w13_q + w13_s + w2_q + w2_s, 0);
    rec[0] = 'I';
    rec[1] = '2';
    rec[2] = 'M';
    rec[3] = '8';
    std::vector<std::uint16_t> toks(32U, 0U);
    std::vector<std::int32_t> sel{0};
    trtmc::Tensor t_tok{toks.data(), {1, 32}, trtmc::DType::kBFloat16};
    trtmc::Tensor t_sel{sel.data(), {1, 1}, trtmc::DType::kInt32};
    FakeTrtModule dummy_mod;
    for (const auto& [offset, bad_byte] : std::vector<std::pair<std::size_t, std::uint8_t>>{
             {4U, 0x7FU}, {4U, 0xFFU}, {4U + w13_q + w13_s, 0x7FU}, {4U + w13_q + w13_s, 0xFFU}}) {
        auto bad_rec = rec;
        bad_rec[offset] = static_cast<char>(bad_byte);
        bool threw_nan = false;
        try {
            (void)run_experts(dummy_mod, geom, t_tok, t_sel,
                              [&](std::int32_t) -> const std::vector<char>& { return bad_rec; });
        } catch (const std::runtime_error& e) {
            threw_nan = std::string(e.what()).find("NaN") != std::string::npos;
        }
        check(threw_nan && dummy_mod.forward_calls == 0,
              "reject MXFP8 E4M3 NaN weight byte before invoking engine forward");
    }

    // Reject MXFP8 combined decoded weight overflow (4.0 * 2^127 = 2^129) before forward.
    for (const auto& [w_off, s_off] : std::vector<std::pair<std::size_t, std::size_t>>{
             {4U, 4U + w13_q}, {4U + w13_q + w13_s, 4U + w13_q + w13_s + w2_q}}) {
        auto ovf_rec = rec;
        ovf_rec[w_off] = static_cast<char>(0x48U); // FP8 E4M3 4.0
        ovf_rec[s_off] = static_cast<char>(254U);  // E8M0 2^(254-127) = 2^127
        bool threw_ovf = false;
        try {
            (void)run_experts(dummy_mod, geom, t_tok, t_sel,
                              [&](std::int32_t) -> const std::vector<char>& { return ovf_rec; });
        } catch (const std::runtime_error& e) {
            threw_ovf = std::string(e.what()).find("overflow") != std::string::npos;
        }
        check(threw_ovf && dummy_mod.forward_calls == 0,
              "reject MXFP8 combined decoded overflow before invoking engine forward");
    }

    // Reject NVFP4 combined decoded weight overflow (6.0 * 1.0 * 1e38) before forward.
    const ExpertGeometry nv4_geom{32, 32, 2, 1, ExpertFormat::kNvfp4};
    const std::size_t n_w13_q = 64U * 16U;
    const std::size_t n_w13_s = 64U * 2U;
    const std::size_t n_w2_q = 32U * 16U;
    const std::size_t n_w2_s = 32U * 2U;
    std::vector<char> nv4_rec(4U + n_w13_q + n_w13_s + 4U + n_w2_q + n_w2_s + 4U, 0);
    nv4_rec[0] = 'I';
    nv4_rec[1] = '2';
    nv4_rec[2] = 'N';
    nv4_rec[3] = '4';
    const float huge_factor = 1.0e38F;
    for (const auto& [q_off, s_off, f_off] :
         std::vector<std::tuple<std::size_t, std::size_t, std::size_t>>{
             {4U, 4U + n_w13_q, 4U + n_w13_q + n_w13_s},
             {4U + n_w13_q + n_w13_s + 4U, 4U + n_w13_q + n_w13_s + 4U + n_w2_q,
              4U + n_w13_q + n_w13_s + 4U + n_w2_q + n_w2_s}}) {
        auto bad_nv4 = nv4_rec;
        bad_nv4[q_off] = static_cast<char>(0x07U); // E2M1 +6.0 in low nibble
        bad_nv4[s_off] = static_cast<char>(0x38U); // FP8 E4M3 1.0
        std::memcpy(bad_nv4.data() + f_off, &huge_factor, sizeof(huge_factor));
        bool threw_ovf = false;
        try {
            (void)run_experts(dummy_mod, nv4_geom, t_tok, t_sel,
                              [&](std::int32_t) -> const std::vector<char>& { return bad_nv4; });
        } catch (const std::runtime_error& e) {
            threw_ovf = std::string(e.what()).find("overflow") != std::string::npos;
        }
        check(threw_ovf && dummy_mod.forward_calls == 0,
              "reject NVFP4 combined decoded overflow before invoking engine forward");

        // Boundary case: exact product 3.0 * 1.0 * 0x1.54aaaap126 == 0x1.feffffp127 rounds up to
        // 0x1.ffp127 (BF16 inf) in round-to-nearest-even FP32; must be rejected under both
        // FE_TONEAREST and FE_TOWARDZERO host rounding modes.
        auto boundary_nv4 = nv4_rec;
        const float boundary_factor = 0x1.54aaaap126F;
        boundary_nv4[q_off] = static_cast<char>(0x05U); // E2M1 +3.0 in low nibble
        boundary_nv4[s_off] = static_cast<char>(0x38U); // FP8 E4M3 1.0
        std::memcpy(boundary_nv4.data() + f_off, &boundary_factor, sizeof(boundary_factor));
        const int saved_rm = std::fegetround();
        struct RmGuard {
            int saved;
            ~RmGuard() { std::fesetround(saved); }
        } rm_guard{saved_rm};
        for (const int mode : {FE_TONEAREST, FE_TOWARDZERO}) {
            std::fesetround(mode);
            bool threw_boundary = false;
            try {
                (void)run_experts(
                    dummy_mod, nv4_geom, t_tok, t_sel,
                    [&](std::int32_t) -> const std::vector<char>& { return boundary_nv4; });
            } catch (const std::runtime_error& e) {
                threw_boundary = std::string(e.what()).find("overflow") != std::string::npos;
            }
            check(threw_boundary && dummy_mod.forward_calls == 0,
                  "reject NVFP4 FP32 rounding-to-BF16-infinity boundary under all rounding modes");
        }
        std::fesetround(saved_rm);
    }

    // Exercise production sliding-window mask construction and KV cache trimming across prefill +
    // decode.
    constexpr std::int32_t kWin = 4;
    constexpr std::int32_t kMaxPast = kWin - 1;
    std::vector<std::uint16_t> key_cache;
    std::vector<std::uint16_t> val_cache;
    std::int32_t cur_len = 0;

    // Prefill 5 tokens (pos 0..4) with dummy past slot -> compare every cell against independent
    // oracle (covering dummy slot, future keys in early rows, and window cutoff).
    const auto pre_spec =
        build_attention_mask_and_distance(0, cur_len, {0, 1, 2, 3, 4}, true, kWin);
    check(pre_spec.mask.size() == 5U * 6U && pre_spec.rel_dist.size() == 5U * 6U,
          "prefill mask/distance matrix dimensions");
    for (std::int32_t qi = 0; qi < 5; ++qi) {
        for (std::int32_t ki = 0; ki < 6; ++ki) {
            const std::size_t idx =
                static_cast<std::size_t>(qi) * 6U + static_cast<std::size_t>(ki);
            const bool is_dummy = (ki == 0);
            const std::int32_t kpos = ki - 1;
            const std::int32_t dist = qi - kpos;
            const bool visible = !is_dummy && dist >= 0 && dist < kWin;
            const bool got_visible = (pre_spec.mask[idx] == 0.0F);
            check(got_visible == visible, "exact causal+sliding prefill mask cell matches oracle");
            if (!visible)
                check(pre_spec.mask[idx] < -1.0e20F,
                      "masked prefill cell uses large negative bias");
            const std::int32_t exp_rel = is_dummy ? -1 : dist;
            check(pre_spec.rel_dist[idx] == exp_rel, "exact prefill relative distance cell");
        }
    }

    const std::vector<std::uint16_t> pre_k{10, 11, 12, 13, 14};
    const std::vector<std::uint16_t> pre_v{110, 111, 112, 113, 114};
    append_and_trim_kv_cache(key_cache, val_cache, cur_len, true, 1, 1, kMaxPast, pre_k.data(),
                             pre_v.data(), 5);
    check(cur_len == 3 && key_cache == std::vector<std::uint16_t>({12, 13, 14}) &&
              val_cache == std::vector<std::uint16_t>({112, 113, 114}),
          "sliding prefill trims both key and value caches to last window-1 tokens");

    // Decode step at pos=5: past holds pos 2,3,4 (dist 3,2,1), current pos=5 (dist 0).
    const auto dec5 = build_attention_mask_and_distance(5, cur_len, {5}, true, kWin);
    check(dec5.mask == std::vector<float>({0.0F, 0.0F, 0.0F, 0.0F}) &&
              dec5.rel_dist == std::vector<std::int32_t>({3, 2, 1, 0}),
          "sliding decode pos=5 attends to dist 3,2,1,0");
    const std::uint16_t k5 = 15;
    const std::uint16_t v5 = 115;
    append_and_trim_kv_cache(key_cache, val_cache, cur_len, true, 1, 1, kMaxPast, &k5, &v5, 1);
    check(cur_len == 3 && key_cache == std::vector<std::uint16_t>({13, 14, 15}) &&
              val_cache == std::vector<std::uint16_t>({113, 114, 115}),
          "sliding decode pos=5 evicts pos=2 from both key and value caches");

    // Decode step at pos=6: past holds pos 3,4,5 (dist 3,2,1), current pos=6 (dist 0).
    const auto dec6 = build_attention_mask_and_distance(6, cur_len, {6}, true, kWin);
    check(dec6.rel_dist == std::vector<std::int32_t>({3, 2, 1, 0}),
          "sliding decode pos=6 distances match trimmed cache");
}

void test_review_round1_regressions() {
    // 1. Assistant reasoning history encodes with content_thinking; non-assistant reasoning fails.
    const Tokenizer tok(build_minimal_tokenizer_doc().dump(), 270);
    const SpecialTokenIds ids{260, 261, 262, 263, 264, 265, 266, 267, 268, 269};
    ChatMessage u0{ChatRole::User, {ChatPart{ChatPartKind::Text, "hi", 0}}};
    ChatMessage a0{
        ChatRole::Assistant,
        {ChatPart{ChatPartKind::Reasoning, "think", 0}, ChatPart{ChatPartKind::Text, "ans", 0}},
    };
    ChatMessage u1{ChatRole::User, {ChatPart{ChatPartKind::Text, "next", 0}}};
    const auto hist = encode_chat_messages(tok, ids, {u0, a0, u1}, "0.9", 512U);
    auto has_pair = [&](std::int32_t a, std::int32_t b) {
        for (std::size_t i = 0; i + 1 < hist.size(); ++i) {
            if (hist[i] == a && hist[i + 1] == b)
                return true;
        }
        return false;
    };
    check(has_pair(ids.message_model, ids.content_thinking),
          "assistant reasoning part emits message_model + content_thinking");
    check(has_pair(ids.message_model, ids.content_text),
          "assistant text part emits message_model + content_text");
    ChatMessage bad_u{ChatRole::User, {ChatPart{ChatPartKind::Reasoning, "nope", 0}}};
    check_throws_invalid([&] { (void)encode_chat_messages(tok, ids, {bad_u}, "0.9", 512U); },
                         "reject reasoning part on non-assistant message");

    // 2. resolve_reasoning_effort rejects reasoning options when use_chat_template=false.
    check(resolve_reasoning_effort(false, std::nullopt, std::nullopt) == "0.9",
          "no reasoning options allowed with use_chat_template=false");
    check(resolve_reasoning_effort(true, false, std::nullopt) == "0",
          "enable_thinking allowed with use_chat_template=true");
    check(resolve_reasoning_effort(true, std::nullopt, "medium") == "0.7",
          "reasoning_effort allowed with use_chat_template=true");
    check_throws_invalid([&] { (void)resolve_reasoning_effort(false, false, std::nullopt); },
                         "reject enable_thinking when use_chat_template=false");
    check_throws_invalid([&] { (void)resolve_reasoning_effort(false, std::nullopt, "low"); },
                         "reject reasoning_effort when use_chat_template=false");

    // 3. require_finite_float rejects out-of-FP32-range doubles even under FE_TOWARDZERO.
    const int saved_round = std::fegetround();
    struct RoundGuard {
        int saved;
        ~RoundGuard() { std::fesetround(saved); }
    } guard{saved_round};
    std::fesetround(FE_TOWARDZERO);
    const nlohmann::json ovf_obj = {{"val", 1.0e100}, {"neg", -1.0e100}};
    check_throws_invalid([&] { (void)require_finite_float(ovf_obj, "val"); },
                         "reject +1e100 overflow under FE_TOWARDZERO");
    check_throws_invalid([&] { (void)require_finite_float(ovf_obj, "neg"); },
                         "reject -1e100 overflow under FE_TOWARDZERO");
    std::fesetround(saved_round);

    // 4. validate_visual_config rejects BF16 normalization overflow and BF16 range collapse.
    VisualConfig bf16_ovf;
    bf16_ovf.rescale_factor = 0x1.01p120F; // 255 * rescale_factor is finite in FP32, inf in BF16.
    bf16_ovf.image_mean = {0.0F, 0.0F, 0.0F};
    bf16_ovf.image_std = {1.0F, 1.0F, 1.0F};
    check_throws_invalid([&] { validate_visual_config(bf16_ovf); },
                         "reject visual normalization overflowing BF16");

    VisualConfig bf16_collapse;
    bf16_collapse.rescale_factor = 1.0F / 255.0F;
    bf16_collapse.image_mean = {1024.0F, 1024.0F, 1024.0F};
    bf16_collapse.image_std = {1.0F, 1.0F, 1.0F};
    check_throws_invalid([&] { validate_visual_config(bf16_collapse); },
                         "reject visual normalization collapsing pixel range in BF16");

    // 5. Chat text matches non-special added tokens while keeping special control tokens literal.
    auto ns_doc = build_minimal_tokenizer_doc();
    ns_doc["added_tokens"].push_back(make_added_token(270, "<custom>", false));
    const Tokenizer ns_tok(ns_doc.dump(), 271);
    const auto chat_ids = ns_tok.encode_chat_text("a<custom><|message_system|>b", 64U);
    check(std::find(chat_ids.begin(), chat_ids.end(), 270) != chat_ids.end(),
          "encode_chat_text matches non-special added token");
    check(std::find(chat_ids.begin(), chat_ids.end(), ids.message_system) == chat_ids.end(),
          "encode_chat_text does not match special control token");
    ChatMessage ns_msg{ChatRole::User,
                       {ChatPart{ChatPartKind::Text, "<custom><|end_message|>", 0}}};
    const auto ns_prompt = encode_chat_messages(ns_tok, ids, {ns_msg}, "0", 128U);
    check(std::find(ns_prompt.begin(), ns_prompt.end(), 270) != ns_prompt.end(),
          "encode_chat_messages preserves non-special added token in user text");
    const auto end_count = std::count(ns_prompt.begin(), ns_prompt.end(), ids.end_message);
    check(end_count == 2,
          "encode_chat_messages emits end_message only for real framing, not user text");

    // 6. Native tokenizer mirrors builder post_processor check (ByteLevel ok, TemplateProcessing
    // rejected).
    auto ok_post_doc = build_minimal_tokenizer_doc();
    ok_post_doc["post_processor"] = {{"type", "ByteLevel"},
                                     {"add_prefix_space", true},
                                     {"trim_offsets", false},
                                     {"use_regex", true}};
    const Tokenizer ok_post_tok(ok_post_doc.dump(), 270);
    check(ok_post_tok.vocab_size() == 270, "accept ByteLevel post_processor");
    auto bad_post_doc = build_minimal_tokenizer_doc();
    bad_post_doc["post_processor"] = {{"type", "TemplateProcessing"},
                                      {"single", nlohmann::json::array()}};
    check_throws_invalid([&] { (void)Tokenizer(bad_post_doc.dump(), 270); },
                         "reject unsupported TemplateProcessing post_processor");

    // 7. Reject malformed ByteLevel decoder flags (e.g. string "false").
    auto bad_dec_doc = build_minimal_tokenizer_doc();
    bad_dec_doc["decoder"] = {{"type", "ByteLevel"},
                              {"add_prefix_space", true},
                              {"trim_offsets", true},
                              {"use_regex", "false"}};
    check_throws_invalid([&] { (void)Tokenizer(bad_dec_doc.dump(), 270); },
                         "reject non-boolean ByteLevel decoder flag");

    // 8. Chat payload rejects reserved special token IDs even if they overlap base vocab.
    auto overlap_doc = build_minimal_tokenizer_doc();
    overlap_doc["added_tokens"].push_back(make_added_token(65, "A", true));
    const Tokenizer overlap_tok(overlap_doc.dump(), 270);
    check_throws_invalid([&] { (void)overlap_tok.encode_chat_text("A", 16U); },
                         "reject chat text producing base-vocab overlapping special token ID");

    // 9. Single-pass streaming Aho-Corasick leftmost-longest matching on long repeated-prefix
    //    near-miss (including short token 'a' repeatedly emitted inside 'a...ax') and overlapping
    //    prefix/suffix tokens.
    auto ac_doc = build_minimal_tokenizer_doc();
    const std::string long_pat = std::string(1024U, 'a') + "x";
    ac_doc["added_tokens"].push_back(make_added_token(270, long_pat, false));
    ac_doc["added_tokens"].push_back(make_added_token(271, "bc", false));
    ac_doc["added_tokens"].push_back(make_added_token(272, "abcd", false));
    ac_doc["added_tokens"].push_back(make_added_token(273, "ab", false));
    ac_doc["added_tokens"].push_back(make_added_token(274, "abx", false));
    ac_doc["added_tokens"].push_back(make_added_token(275, "bcy", false));
    ac_doc["added_tokens"].push_back(make_added_token(276, "cy", false));
    const Tokenizer ac_tok(ac_doc.dump(), 277);
    const std::string repeated_miss(32768U, 'a');
    check_throws_invalid([&] { (void)ac_tok.encode_with_special(repeated_miss, 8U); },
                         "repeated-prefix miss enforces max_tokens in linear time");
    check(ac_tok.encode_with_special(long_pat, 1U) == std::vector<std::int32_t>({270}),
          "encode_with_special encodes long added token within 1-token budget");
    check(ac_tok.encode_chat_text(long_pat, 1U) == std::vector<std::int32_t>({270}),
          "encode_chat_text encodes long non-special added token within 1-token budget");
    check(ac_tok.encode_with_special("abcd", 16U) == std::vector<std::int32_t>({272}),
          "Aho-Corasick preserves leftmost-longest match for overlapping abcd/bc");
    check(ac_tok.encode_with_special("abcy", 16U) == std::vector<std::int32_t>({273, 276}),
          "streaming lookahead re-buckets deferred dict_link match 'cy' after emitting 'ab'");

    // Short added token 'a' + long near-miss 'a^1024 + x': 20000 'a's emitted in linear time.
    auto short_long_doc = build_minimal_tokenizer_doc();
    short_long_doc["added_tokens"].push_back(make_added_token(97, "a", false));
    short_long_doc["added_tokens"].push_back(make_added_token(270, long_pat, false));
    const Tokenizer short_long_tok(short_long_doc.dump(), 271);
    const std::string many_a(20000U, 'a');
    const auto many_a_ids = short_long_tok.encode_with_special(many_a, 20000U);
    check(many_a_ids.size() == 20000U && std::all_of(many_a_ids.begin(), many_a_ids.end(),
                                                     [](std::int32_t v) { return v == 97; }),
          "streaming matcher emits 20000 short 'a' matches inside long near-miss in linear time");
    const auto many_a_hit =
        short_long_tok.encode_with_special(std::string(5U, 'a') + long_pat, 16U);
    check(many_a_hit == std::vector<std::int32_t>({97, 97, 97, 97, 97, 270}),
          "streaming matcher transitions cleanly from short 'a' matches to long 'a...ax' hit");

    // Dense suffix chain a, aa, ..., a^512 + near-miss a^513 + x: binary lifting avoids O(N * L)
    // dict_link walking after each emission of a^512.
    auto chain_doc = build_minimal_tokenizer_doc();
    chain_doc["added_tokens"].push_back(make_added_token(97, "a", false));
    std::int32_t next_chain_id = 270;
    for (std::size_t len = 2U; len <= 512U; ++len)
        chain_doc["added_tokens"].push_back(
            make_added_token(next_chain_id++, std::string(len, 'a'), false));
    chain_doc["added_tokens"].push_back(
        make_added_token(next_chain_id++, std::string(513U, 'a') + "x", false));
    const Tokenizer chain_tok(chain_doc.dump(), next_chain_id);
    const std::int32_t id_a512 = 270 + 510;
    const std::int32_t id_a32 = 270 + 30;
    const auto chain_ids = chain_tok.encode_with_special(std::string(20000U, 'a'), 64U);
    std::vector<std::int32_t> expected_chain(39U, id_a512);
    expected_chain.push_back(id_a32);
    check(chain_ids == expected_chain,
          "dense suffix chain a..a^512 emits exact leftmost-longest matches via binary lifting");

    // 10. Retained special token containing a ByteLevel-mapped symbol (U+0120 'Ġ' -> space)
    //     decodes identically to Hugging Face ByteLevel decoder when skip_special_tokens=false.
    auto sp_bl_doc = build_minimal_tokenizer_doc();
    sp_bl_doc["added_tokens"].push_back(make_added_token(270,
                                                         "\xC4\xA0"
                                                         "A",
                                                         true));
    const Tokenizer sp_bl_tok(sp_bl_doc.dump(), 271);
    check(sp_bl_tok.decode({270}, false) == " A",
          "retained special token applies ByteLevel decoding matching Hugging Face");
    check(sp_bl_tok.decode({270}, true).empty(), "skip_special_tokens=true still omits token");
}

} // namespace

int main() {
    test_tokenizer_and_chat();
    test_tokenizer_hardening_and_trie();
    test_visual_preprocessing();
    test_float32_rgb_and_visual_bounds_and_bindings();
    test_mxfp8_nan_rejection_and_sliding_window_native();
    test_review_round1_regressions();
    test_sampler();
    test_bounded_expert_cache();
    std::cout << "test_inkling2_loop_host OK\n";
    return 0;
}

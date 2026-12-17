/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/pipeline.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using trtmc::DeviceTensorMap;
using trtmc::DType;
using trtmc::ITrtModule;
using trtmc::ProfileShapeSelector;
using trtmc::Tensor;
using trtmc::TensorInfo;
using trtmc::TensorMap;

class StubModule final : public ITrtModule {
  public:
    using ForwardFn = std::function<TensorMap(const TensorMap&, std::vector<std::vector<float>>&)>;
    explicit StubModule(ForwardFn fn) : fn_(std::move(fn)) {}

    TensorMap forward(const TensorMap& inputs) override {
        storage_.clear();
        return fn_(inputs, storage_);
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    ForwardFn fn_;
    std::vector<std::vector<float>> storage_;
};

std::string make_tiny_tokenizer_json() {
    nlohmann::json vocab = nlohmann::json::array({
        nlohmann::json::array({"<unk>", 0.0}),
        nlohmann::json::array({"<s>", 0.0}),
        nlohmann::json::array({"a", -1.0}),
    });
    nlohmann::json tok = {
        {"added_tokens",
         {
             {{"id", 3}, {"content", "<whisper>"}},
             {{"id", 4}, {"content", "</whisper>"}},
         }},
        {"model", {{"type", "Unigram"}, {"unk_id", 0}, {"byte_fallback", false}, {"vocab", vocab}}},
    };
    return tok.dump();
}

} // namespace

int main() {
    using namespace trtmc::irodori_tts;

    RuntimeConfig cfg;
    cfg.max_text_len = 8;
    cfg.max_voice_len = 4;
    cfg.max_style_len = 8;
    cfg.max_caption_len = 8;
    cfg.max_ctx_len = 20;
    cfg.max_latent_frames = 40;
    cfg.min_latent_frames = 4;
    cfg.max_cfg_batch = 5;
    cfg.latent_dim = 4;
    cfg.model_dim = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.head_dim = 4;
    cfg.text_dim = 4;
    cfg.caption_dim = 4;
    cfg.duration_hidden_dim = 4;
    cfg.norm_eps = 1e-5F;
    cfg.sample_rate = 48000;
    cfg.hop_length = 1920;
    cfg.vocab_size = 5;
    cfg.base_vocab_size = 3;
    cfg.bos_token_id = 1;
    cfg.pad_token_id = 0;
    cfg.unk_token_id = 0;
    cfg.text_add_bos = true;
    cfg.scope_open_ids = {3};
    cfg.scope_close_ids = {4};

    std::int64_t last_decoded_frames = 0;
    bool emit_large_cfg_diff = false;
    bool emit_flat_tail = false;

    Engines engines;
    engines.text_encoder = std::make_unique<StubModule>(
        [&](const TensorMap& in, std::vector<std::vector<float>>& s) -> TensorMap {
            const auto seq = in.at("input_ids").shape[1];
            s.emplace_back(static_cast<std::size_t>(seq * cfg.text_dim), 0.1F);
            return {{"text_states", {s.back().data(), {1, seq, cfg.text_dim}, DType::kFloat32}}};
        });
    engines.caption_encoder = std::make_unique<StubModule>(
        [&](const TensorMap& in, std::vector<std::vector<float>>& s) -> TensorMap {
            const auto seq = in.at("input_ids").shape[1];
            s.emplace_back(static_cast<std::size_t>(seq * cfg.caption_dim), 0.1F);
            s.emplace_back(static_cast<std::size_t>(seq * cfg.caption_dim), 0.2F);
            return {{"voice_states", {s[0].data(), {1, seq, cfg.caption_dim}, DType::kFloat32}},
                    {"style_states", {s[1].data(), {1, seq, cfg.caption_dim}, DType::kFloat32}}};
        });
    engines.duration_predictor = std::make_unique<StubModule>(
        [&](const TensorMap& in, std::vector<std::vector<float>>& s) -> TensorMap {
            const auto seq = in.at("text_states").shape[1];
            s.emplace_back(static_cast<std::size_t>(seq * cfg.duration_hidden_dim), 0.1F);
            s.emplace_back(static_cast<std::size_t>(seq), 1.0F);
            s.emplace_back(static_cast<std::size_t>(seq), 0.0F);
            return {{"hidden", {s[0].data(), {1, seq, cfg.duration_hidden_dim}, DType::kFloat32}},
                    {"token_logits", {s[1].data(), {1, seq}, DType::kFloat32}},
                    {"scope_alpha", {s[2].data(), {1, seq}, DType::kFloat32}}};
        });
    engines.context_proj = std::make_unique<StubModule>(
        [&](const TensorMap& in, std::vector<std::vector<float>>& s) -> TensorMap {
            const auto tl = in.at("text_states").shape[1];
            const auto vl = in.at("voice_states").shape[1];
            const auto sl = in.at("style_states").shape[1];
            auto mk = [&](std::int64_t len) {
                s.emplace_back(
                    static_cast<std::size_t>(cfg.num_layers * cfg.num_heads * len * cfg.head_dim),
                    0.0F);
                return Tensor{s.back().data(),
                              {cfg.num_layers, cfg.num_heads, len, cfg.head_dim},
                              DType::kFloat32};
            };
            return {{"text_k", mk(tl)},  {"text_v", mk(tl)},  {"voice_k", mk(vl)},
                    {"voice_v", mk(vl)}, {"style_k", mk(sl)}, {"style_v", mk(sl)}};
        });
    engines.dit = std::make_unique<StubModule>(
        [&](const TensorMap& in, std::vector<std::vector<float>>& s) -> TensorMap {
            const auto B = in.at("x_t").shape[0];
            const auto T = in.at("x_t").shape[1];
            const auto elems = static_cast<std::size_t>(T * cfg.latent_dim);
            s.emplace_back(static_cast<std::size_t>(B) * elems, 0.0F);
            if (emit_large_cfg_diff && B >= 2) {
                std::fill(s.back().begin(), s.back().begin() + static_cast<std::ptrdiff_t>(elems),
                          10.0F);
            } else if (emit_flat_tail) {
                // Drive frames 4..T-1 to exact zero in a 1-step Euler update (t=0.999, dt=-0.999).
                const auto* x_in = static_cast<const float*>(in.at("x_t").data);
                const float inv_t = 1.0F / static_cast<const float*>(in.at("t").data)[0];
                for (std::int64_t b = 0; b < B; ++b) {
                    for (std::int64_t f = 4; f < T; ++f) {
                        for (std::int64_t d = 0; d < cfg.latent_dim; ++d) {
                            const std::size_t off =
                                static_cast<std::size_t>(b) * elems +
                                static_cast<std::size_t>(f * cfg.latent_dim + d);
                            s.back()[off] = x_in[off] * inv_t;
                        }
                    }
                }
            }
            return {{"velocity", {s.back().data(), {B, T, cfg.latent_dim}, DType::kFloat32}}};
        });
    engines.dacvae_decoder = std::make_unique<StubModule>(
        [&](const TensorMap& in, std::vector<std::vector<float>>& s) -> TensorMap {
            last_decoded_frames = in.at("latents").shape[2];
            const auto samples = last_decoded_frames * cfg.hop_length;
            s.emplace_back(static_cast<std::size_t>(samples), 0.25F);
            return {{"pcm", {s.back().data(), {1, 1, samples}, DType::kFloat32}}};
        });

    Assets assets;
    assets.config = cfg;
    assets.bracket_codes.assign(static_cast<std::size_t>(cfg.vocab_size), 0);
    assets.unit_head.norm_weight.assign(static_cast<std::size_t>(cfg.duration_hidden_dim), 1.0F);
    assets.unit_head.proj_weight.assign(static_cast<std::size_t>(cfg.duration_hidden_dim), 0.0F);
    assets.tokenizer = UnigramTokenizer(make_tiny_tokenizer_json());

    Pipeline pipeline(std::move(engines), std::move(assets));

    // 1. Fractional manual seconds WITH DEFAULT trim_tail=true and a flat latent tail must
    // preserve the full requested duration (1.01 s -> 48480 samples -> ceil 26 frames).
    {
        emit_flat_tail = true;
        const trtmc::internal::ConfigEntry entries[] = {
            {"num_steps", std::int64_t{1}},
            {"seconds", 1.01},
        };
        const auto res = pipeline.run({"a", {}}, entries);
        emit_flat_tail = false;
        if (last_decoded_frames != 26 || res.samples.size() != 48480) {
            std::cerr << "Unexpected manual duration with flat tail: frames=" << last_decoded_frames
                      << " samples=" << res.samples.size() << '\n';
            return 1;
        }
    }

    // 1a. Explicit language parameter is rejected because language follows input text.
    {
        bool lang_rejected = false;
        try {
            const trtmc::internal::ConfigEntry entries[] = {
                {"num_steps", std::int64_t{1}},
                {"seconds", 0.5},
            };
            (void)pipeline.run({"a", "ja"}, entries);
        } catch (const std::invalid_argument&) {
            lang_rejected = true;
        }
        if (!lang_rejected) {
            std::cerr << "Expected rejection when explicit request.language is set\n";
            return 1;
        }
    }

    // 1b. Separate voice/style caption limits: max_voice_len=4 rejects 5-token voice_caption,
    // while max_style_len=8 accepts a 6-token style_caption.
    {
        bool voice_rejected = false;
        try {
            const trtmc::internal::ConfigEntry entries[] = {
                {"num_steps", std::int64_t{1}},
                {"seconds", 0.5},
                {"voice_caption", std::string_view("aaaa")},
            };
            // "Voice: aaaa" -> [<s>, <unk>("Voice: "), a, a, a, a] = 6 tokens > max_voice_len(4).
            (void)pipeline.run({"a", {}}, entries);
        } catch (const std::invalid_argument&) {
            voice_rejected = true;
        }
        if (!voice_rejected) {
            std::cerr << "Expected rejection for voice_caption exceeding max_voice_len\n";
            return 1;
        }
        const trtmc::internal::ConfigEntry ok_style[] = {
            {"num_steps", std::int64_t{1}},
            {"seconds", 0.5},
            {"style_caption", std::string_view("aaaa")},
        };
        const auto res = pipeline.run({"a", {}}, ok_style);
        if (res.samples.size() != 24000) {
            std::cerr << "Expected 6-token style_caption to pass within max_style_len=8\n";
            return 1;
        }
    }

    // 2. Huge manual seconds (including seconds * duration_scale > DBL_MAX) clamps safely without
    // raising floating-point overflow or invalid exceptions.
    {
        // Confirm FE_OVERFLOW tracking is active so the clean-flag assertion below is non-vacuous.
        std::feclearexcept(FE_ALL_EXCEPT);
        volatile double probe_a = 1e308;
        volatile double probe_b = 10.0;
        volatile double probe_prod = probe_a * probe_b;
        (void)probe_prod;
        if ((std::fetestexcept(FE_OVERFLOW) & FE_OVERFLOW) == 0) {
            std::cerr << "Expected FE_OVERFLOW probe to detect double multiplication overflow\n";
            return 1;
        }
        for (const double scale : {1e-307, 1.0, 10.0}) {
            const trtmc::internal::ConfigEntry entries[] = {
                {"num_steps", std::int64_t{1}},
                {"seconds", 1e308},
                {"duration_scale", scale},
                {"trim_tail", false},
            };
            std::feclearexcept(FE_OVERFLOW | FE_INVALID);
            const auto res = pipeline.run({"a", {}}, entries);
            const int fp_flags = std::fetestexcept(FE_OVERFLOW | FE_INVALID);
            if (fp_flags != 0) {
                std::cerr << "Huge manual seconds (scale=" << scale
                          << ") raised floating-point exception flags: " << fp_flags << '\n';
                return 1;
            }
            if (last_decoded_frames != cfg.max_latent_frames ||
                res.samples.size() !=
                    static_cast<std::size_t>(cfg.max_latent_frames * cfg.hop_length)) {
                std::cerr << "Huge manual seconds (scale=" << scale
                          << ") did not clamp to max_latent_frames\n";
                return 1;
            }
        }
        // Tiny duration_scale on normal manual and auto-predicted durations must not overflow.
        for (const double secs : {1.0, 0.0}) {
            const trtmc::internal::ConfigEntry entries[] = {
                {"num_steps", std::int64_t{1}},
                {"seconds", secs},
                {"duration_scale", 1e-307},
                {"trim_tail", false},
            };
            std::feclearexcept(FE_OVERFLOW | FE_INVALID);
            const auto res = pipeline.run({"a", {}}, entries);
            const int fp_flags = std::fetestexcept(FE_OVERFLOW | FE_INVALID);
            if (fp_flags != 0) {
                std::cerr << "Tiny duration_scale (seconds=" << secs
                          << ") raised floating-point exception flags: " << fp_flags << '\n';
                return 1;
            }
            if (last_decoded_frames != cfg.min_latent_frames ||
                res.samples.size() !=
                    static_cast<std::size_t>(cfg.min_latent_frames * cfg.hop_length)) {
                std::cerr << "Tiny duration_scale (seconds=" << secs
                          << ") did not clamp to min_latent_frames\n";
                return 1;
            }
        }
    }

    // 3. Oversized raw text is rejected before normalization/Viterbi even when normalization
    // would strip decorative characters down to a prompt within the token budget.
    {
        bool raw_byte_rejected = false;
        try {
            std::string huge = "a";
            // Each U+25BC '▼' is 3 UTF-8 bytes and stripped during normalization.
            while (huge.size() <= static_cast<std::size_t>(cfg.max_text_len) * 64)
                huge += "\xE2\x96\xBC";
            (void)pipeline.run({huge, {}}, {});
        } catch (const std::invalid_argument&) {
            raw_byte_rejected = true;
        }
        if (!raw_byte_rejected) {
            std::cerr << "Expected rejection for oversized raw input text\n";
            return 1;
        }

        // Separate over-token-budget case well within raw-byte limit.
        bool token_budget_rejected = false;
        try {
            const std::string over_tokens(static_cast<std::size_t>(cfg.max_text_len) + 4, 'a');
            (void)pipeline.run({over_tokens, {}}, {});
        } catch (const std::invalid_argument&) {
            token_budget_rejected = true;
        }
        if (!token_budget_rejected) {
            std::cerr << "Expected rejection for prompt exceeding max_text_len token budget\n";
            return 1;
        }
    }

    // 4. Overflowing CFG Euler update throws instead of feeding inf/nan downstream.
    {
        emit_large_cfg_diff = true;
        bool rejected = false;
        try {
            const trtmc::internal::ConfigEntry entries[] = {
                {"num_steps", std::int64_t{1}},
                {"seconds", 0.5},
                {"cfg_scale_text", 1e38},
                {"trim_tail", false},
            };
            (void)pipeline.run({"a", {}}, entries);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected) {
            std::cerr << "Expected non-finite Euler latent rejection\n";
            return 1;
        }
    }

    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/pipeline.h"

#include "families/irodori_tts/runtime/duration.h"
#include "families/irodori_tts/runtime/text_norm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::irodori_tts {
namespace {

using namespace internal;

constexpr float kInitialT = 0.999F;
constexpr float kMaskPenalty = -1e9F;
constexpr double kTwoPi = 6.28318530717958647692;
constexpr std::size_t kMaxRawBytesPerToken = 64;

const ConfigField kFields[] = {
    {"voice_caption", ConfigKind::String, ConfigValue{std::string_view{}},
     "Optional voice description caption"},
    {"style_caption", ConfigKind::String, ConfigValue{std::string_view{}},
     "Optional style description caption"},
    {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Sampling seed in [0, 4294967295]"},
    {"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{40}},
     "Euler RF sampling steps in [1, 200]"},
    {"seconds", ConfigKind::F64, ConfigValue{0.0},
     "Manual target duration in seconds; 0 uses the Duration Predictor"},
    {"duration_scale", ConfigKind::F64, ConfigValue{1.0}, "Positive duration multiplier"},
    {"cfg_scale_text", ConfigKind::F64, ConfigValue{3.0}, "Text CFG scale (>= 0)"},
    {"cfg_scale_voice", ConfigKind::F64, ConfigValue{3.0}, "Voice caption CFG scale (>= 0)"},
    {"cfg_scale_style", ConfigKind::F64, ConfigValue{5.0}, "Style caption CFG scale (>= 0)"},
    {"cfg_scale_tag", ConfigKind::F64, ConfigValue{5.0}, "Annotation tag CFG scale (>= 0)"},
    {"cfg_min_t", ConfigKind::F64, ConfigValue{0.5}, "Lower flow-time bound for text CFG"},
    {"cfg_max_t", ConfigKind::F64, ConfigValue{1.0}, "Upper flow-time bound for CFG"},
    {"cfg_min_t_voice", ConfigKind::F64, ConfigValue{0.7}, "Lower flow-time bound for voice CFG"},
    {"cfg_min_t_style", ConfigKind::F64, ConfigValue{0.7}, "Lower flow-time bound for style CFG"},
    {"cfg_min_t_tag", ConfigKind::F64, ConfigValue{0.7}, "Lower flow-time bound for tag CFG"},
    {"trim_tail", ConfigKind::Bool, ConfigValue{true},
     "Trim trailing silent frames via find_flattening_point"},
};

template <typename T>
Tensor make_tensor(const std::vector<T>& data, std::vector<std::int64_t> shape, DType dtype) {
    return Tensor{const_cast<T*>(data.data()), std::move(shape), dtype};
}

std::vector<float> extract_f32(const TensorMap& tensors, const char* name,
                               const std::vector<std::int64_t>& shape) {
    const auto it = tensors.find(name);
    if (it == tensors.end())
        throw std::runtime_error(std::string("Irodori-TTS missing engine output: ") + name);
    const auto& tensor = it->second;
    if (!tensor.data || tensor.dtype != DType::kFloat32 || tensor.shape != shape)
        throw std::runtime_error(std::string("Irodori-TTS invalid engine output shape: ") + name);
    const auto* first = static_cast<const float*>(tensor.data);
    const auto* last = first + tensor.numel();
    if (!std::all_of(first, last, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error(std::string("Irodori-TTS non-finite engine output: ") + name);
    return {first, last};
}

// SplitMix64 step after Sebastiano Vigna (public domain / CC0; see families/irodori_tts/NOTICE).
std::uint64_t splitmix64_next(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

double uniform01(std::uint64_t& state) {
    // 53-bit double in (0, 1].
    const std::uint64_t bits = splitmix64_next(state) >> 11U;
    return (static_cast<double>(bits) + 0.5) * (1.0 / 9007199254740992.0);
}

std::vector<float> sample_initial_noise(std::uint64_t seed, std::size_t count) {
    std::vector<float> out(count);
    std::uint64_t state = seed;
    std::size_t i = 0;
    while (i < count) {
        const double u1 = uniform01(state);
        const double u2 = uniform01(state);
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = kTwoPi * u2;
        out[i++] = static_cast<float>(r * std::cos(theta));
        if (i < count)
            out[i++] = static_cast<float>(r * std::sin(theta));
    }
    return out;
}

std::vector<float> mean_pool_sequence(const std::vector<float>& states, std::int64_t seq_len,
                                      std::int64_t dim) {
    std::vector<float> mean(static_cast<std::size_t>(dim), 0.0F);
    if (seq_len <= 0)
        return mean;
    const auto d = static_cast<std::size_t>(dim);
    std::vector<double> acc(d, 0.0);
    for (std::int64_t s = 0; s < seq_len; ++s) {
        const float* row = states.data() + static_cast<std::size_t>(s) * d;
        for (std::size_t k = 0; k < d; ++k)
            acc[k] += static_cast<double>(row[k]);
    }
    const double inv = 1.0 / static_cast<double>(seq_len);
    for (std::size_t k = 0; k < d; ++k)
        mean[k] = static_cast<float>(acc[k] * inv);
    return mean;
}

enum class BranchKind {
    kText,
    kVoice,
    kStyle,
    kTag,
};

struct PackedKv {
    std::int64_t batch = 1;
    std::vector<float> ctx_k;     // [L, B, H, S_ctx, D]
    std::vector<float> ctx_v;     // [L, B, H, S_ctx, D]
    std::vector<float> attn_mask; // [B, 1, 1, T + S_ctx]
};

void copy_kv_slice(std::vector<float>& dst, std::int64_t dst_batch, std::int64_t batch_idx,
                   std::int64_t dst_seq, std::int64_t dst_seq_offset, const std::vector<float>& src,
                   std::int64_t src_seq, std::int64_t num_layers, std::int64_t num_heads,
                   std::int64_t head_dim) {
    const auto d = static_cast<std::size_t>(head_dim);
    const auto copy_elems = static_cast<std::size_t>(src_seq) * d;
    for (std::int64_t l = 0; l < num_layers; ++l) {
        for (std::int64_t h = 0; h < num_heads; ++h) {
            const std::size_t src_off = static_cast<std::size_t>((l * num_heads + h) * src_seq) * d;
            const std::size_t dst_off =
                static_cast<std::size_t>(
                    (((l * dst_batch + batch_idx) * num_heads + h) * dst_seq + dst_seq_offset)) *
                d;
            std::memcpy(dst.data() + dst_off, src.data() + src_off, copy_elems * sizeof(float));
        }
    }
}

void fill_packed_kv(PackedKv& packed, const std::vector<BranchKind>& active,
                    std::int64_t num_frames, std::int64_t num_layers, std::int64_t num_heads,
                    std::int64_t head_dim, const std::vector<float>& text_k,
                    const std::vector<float>& text_v, std::int64_t text_len,
                    const std::vector<float>& untagged_k, const std::vector<float>& untagged_v,
                    std::int64_t untagged_len, const std::vector<float>& voice_k,
                    const std::vector<float>& voice_v, std::int64_t voice_len,
                    const std::vector<float>& style_k, const std::vector<float>& style_v,
                    std::int64_t style_len) {
    const std::int64_t B = 1 + static_cast<std::int64_t>(active.size());
    const std::int64_t text_slot = std::max(text_len, untagged_len);
    const std::int64_t voice_off = text_slot;
    const std::int64_t style_off = voice_off + voice_len;
    const std::int64_t S_ctx = style_off + style_len;
    const std::int64_t total_k_len = num_frames + S_ctx;

    packed.batch = B;
    const std::size_t kv_size =
        static_cast<std::size_t>(num_layers * B * num_heads * S_ctx * head_dim);
    packed.ctx_k.assign(kv_size, 0.0F);
    packed.ctx_v.assign(kv_size, 0.0F);
    packed.attn_mask.assign(static_cast<std::size_t>(B * total_k_len), kMaskPenalty);

    auto fill_branch = [&](std::int64_t b, bool keep_text, bool use_untagged, bool keep_voice,
                           bool keep_style) {
        float* mask_row = packed.attn_mask.data() + static_cast<std::size_t>(b * total_k_len);
        std::fill(mask_row, mask_row + num_frames, 0.0F);

        if (use_untagged) {
            copy_kv_slice(packed.ctx_k, B, b, S_ctx, 0, untagged_k, untagged_len, num_layers,
                          num_heads, head_dim);
            copy_kv_slice(packed.ctx_v, B, b, S_ctx, 0, untagged_v, untagged_len, num_layers,
                          num_heads, head_dim);
            if (keep_text)
                std::fill(mask_row + num_frames, mask_row + num_frames + untagged_len, 0.0F);
        } else {
            copy_kv_slice(packed.ctx_k, B, b, S_ctx, 0, text_k, text_len, num_layers, num_heads,
                          head_dim);
            copy_kv_slice(packed.ctx_v, B, b, S_ctx, 0, text_v, text_len, num_layers, num_heads,
                          head_dim);
            if (keep_text)
                std::fill(mask_row + num_frames, mask_row + num_frames + text_len, 0.0F);
        }

        if (voice_len > 0) {
            copy_kv_slice(packed.ctx_k, B, b, S_ctx, voice_off, voice_k, voice_len, num_layers,
                          num_heads, head_dim);
            copy_kv_slice(packed.ctx_v, B, b, S_ctx, voice_off, voice_v, voice_len, num_layers,
                          num_heads, head_dim);
            if (keep_voice)
                std::fill(mask_row + num_frames + voice_off,
                          mask_row + num_frames + voice_off + voice_len, 0.0F);
        }

        if (style_len > 0) {
            copy_kv_slice(packed.ctx_k, B, b, S_ctx, style_off, style_k, style_len, num_layers,
                          num_heads, head_dim);
            copy_kv_slice(packed.ctx_v, B, b, S_ctx, style_off, style_v, style_len, num_layers,
                          num_heads, head_dim);
            if (keep_style)
                std::fill(mask_row + num_frames + style_off,
                          mask_row + num_frames + style_off + style_len, 0.0F);
        }
    };

    fill_branch(0, true, false, voice_len > 0, style_len > 0);
    for (std::size_t idx = 0; idx < active.size(); ++idx) {
        const auto b = static_cast<std::int64_t>(idx) + 1;
        switch (active[idx]) {
        case BranchKind::kText:
            fill_branch(b, false, false, voice_len > 0, style_len > 0);
            break;
        case BranchKind::kVoice:
            fill_branch(b, true, false, false, style_len > 0);
            break;
        case BranchKind::kStyle:
            fill_branch(b, true, false, voice_len > 0, false);
            break;
        case BranchKind::kTag:
            fill_branch(b, true, true, voice_len > 0, style_len > 0);
            break;
        }
    }
}

} // namespace

Pipeline::Pipeline(Engines engines, Assets assets)
    : engines_(std::move(engines)), assets_(std::move(assets)) {}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToSpeech>(*this, kFields)};
}

internal::AudioResult Pipeline::run(const internal::TextToSpeechRequest& request,
                                    internal::ConfigView config) {
    validate_config(kFields, config);
    if (request.language)
        throw std::invalid_argument(
            "irodori_tts has no language control; the language follows the text");

    const std::string_view voice_raw =
        *config_get<std::string_view>(config, kFields, "voice_caption");
    const std::string_view style_raw =
        *config_get<std::string_view>(config, kFields, "style_caption");
    const auto seed = *config_get<std::int64_t>(config, kFields, "seed");
    const auto num_steps = *config_get<std::int64_t>(config, kFields, "num_steps");
    const auto seconds = *config_get<double>(config, kFields, "seconds");
    const auto duration_scale = *config_get<double>(config, kFields, "duration_scale");
    const auto cfg_scale_text = *config_get<double>(config, kFields, "cfg_scale_text");
    const auto cfg_scale_voice = *config_get<double>(config, kFields, "cfg_scale_voice");
    const auto cfg_scale_style = *config_get<double>(config, kFields, "cfg_scale_style");
    const auto cfg_scale_tag = *config_get<double>(config, kFields, "cfg_scale_tag");
    const auto cfg_min_t = *config_get<double>(config, kFields, "cfg_min_t");
    const auto cfg_max_t = *config_get<double>(config, kFields, "cfg_max_t");
    const auto cfg_min_t_voice = *config_get<double>(config, kFields, "cfg_min_t_voice");
    const auto cfg_min_t_style = *config_get<double>(config, kFields, "cfg_min_t_style");
    const auto cfg_min_t_tag = *config_get<double>(config, kFields, "cfg_min_t_tag");
    const auto trim_tail = *config_get<bool>(config, kFields, "trim_tail");

    if (seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Irodori-TTS seed must be in [0, 4294967295]");
    if (num_steps < 1 || num_steps > 200)
        throw std::invalid_argument("Irodori-TTS num_steps must be in [1, 200]");
    if (!std::isfinite(seconds) || seconds < 0.0)
        throw std::invalid_argument("Irodori-TTS seconds must be finite and >= 0");
    if (!std::isfinite(duration_scale) || duration_scale <= 0.0 || duration_scale > 10.0)
        throw std::invalid_argument("Irodori-TTS duration_scale must be in (0, 10]");
    for (double v : {cfg_scale_text, cfg_scale_voice, cfg_scale_style, cfg_scale_tag}) {
        if (!std::isfinite(v) || v < 0.0)
            throw std::invalid_argument("Irodori-TTS CFG scales must be finite and >= 0");
    }
    for (double v : {cfg_min_t, cfg_max_t, cfg_min_t_voice, cfg_min_t_style, cfg_min_t_tag}) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Irodori-TTS CFG flow-time bounds must be finite");
    }

    const auto started = std::chrono::steady_clock::now();
    const auto& cfg = assets_.config;

    const std::size_t max_text_bytes =
        static_cast<std::size_t>(cfg.max_text_len) * kMaxRawBytesPerToken;
    const std::size_t max_voice_bytes =
        static_cast<std::size_t>(cfg.max_voice_len) * kMaxRawBytesPerToken;
    const std::size_t max_style_bytes =
        static_cast<std::size_t>(cfg.max_style_len) * kMaxRawBytesPerToken;
    if (request.text.size() > max_text_bytes)
        throw std::invalid_argument("Irodori-TTS input text byte length exceeds safe limit");
    if (voice_raw.size() > max_voice_bytes)
        throw std::invalid_argument("Irodori-TTS voice_caption byte length exceeds safe limit");
    if (style_raw.size() > max_style_bytes)
        throw std::invalid_argument("Irodori-TTS style_caption byte length exceeds safe limit");

    const std::string normalized_text = normalize_text(request.text, true);
    if (trim_whitespace(normalized_text).empty())
        throw std::invalid_argument("Irodori-TTS requires non-empty input text");

    const std::string voice_trimmed = trim_whitespace(voice_raw);
    const std::string style_trimmed = trim_whitespace(style_raw);
    const bool has_voice = !voice_trimmed.empty();
    const bool has_style = !style_trimmed.empty();

    const auto text_budget = static_cast<std::size_t>(cfg.max_text_len);
    const auto voice_budget = static_cast<std::size_t>(cfg.max_voice_len);
    const auto style_budget = static_cast<std::size_t>(cfg.max_style_len);
    const std::vector<std::int32_t> text_ids =
        assets_.tokenizer.encode(normalized_text, cfg.text_add_bos, cfg.bos_token_id, text_budget);
    const auto text_len = static_cast<std::int64_t>(text_ids.size());
    if (text_len < 1 || text_len > cfg.max_text_len)
        throw std::invalid_argument("Irodori-TTS tokenized text length exceeds max_text_len");

    const bool needs_tag_branch =
        (cfg_scale_tag != cfg_scale_text) || (cfg_scale_text > 0.0 && cfg_min_t_tag > cfg_min_t);
    std::vector<std::int32_t> untagged_ids;
    if (needs_tag_branch) {
        if (const auto dropped = tag_dropout_text(normalized_text)) {
            untagged_ids =
                assets_.tokenizer.encode(*dropped, cfg.text_add_bos, cfg.bos_token_id, text_budget);
            const auto untag_len = static_cast<std::int64_t>(untagged_ids.size());
            if (untag_len < 1 || untag_len > cfg.max_text_len)
                throw std::invalid_argument("Irodori-TTS untagged text exceeds max_text_len");
        }
    }
    const auto untagged_len = static_cast<std::int64_t>(untagged_ids.size());

    std::vector<std::int32_t> voice_ids;
    if (has_voice) {
        voice_ids = assets_.tokenizer.encode("Voice: " + voice_trimmed, cfg.text_add_bos,
                                             cfg.bos_token_id, voice_budget);
        if (voice_ids.empty() || static_cast<std::int64_t>(voice_ids.size()) > cfg.max_voice_len)
            throw std::invalid_argument("Irodori-TTS voice_caption exceeds max_voice_len");
    }
    std::vector<std::int32_t> style_ids;
    if (has_style) {
        style_ids = assets_.tokenizer.encode("Style: " + style_trimmed, cfg.text_add_bos,
                                             cfg.bos_token_id, style_budget);
        if (style_ids.empty() || static_cast<std::int64_t>(style_ids.size()) > cfg.max_style_len)
            throw std::invalid_argument("Irodori-TTS style_caption exceeds max_style_len");
    }

    const std::scoped_lock lock(mutex_);

    auto encode_text = [&](const std::vector<std::int32_t>& ids) {
        const auto len = static_cast<std::int64_t>(ids.size());
        std::vector<std::int32_t> mask(static_cast<std::size_t>(len), 1);
        const auto outs = engines_.text_encoder->forward({
            {"input_ids", make_tensor(ids, {1, len}, DType::kInt32)},
            {"attention_mask", make_tensor(mask, {1, len}, DType::kInt32)},
        });
        return extract_f32(outs, "text_states", {1, len, cfg.text_dim});
    };

    const std::vector<float> text_states = encode_text(text_ids);
    const std::vector<float> untagged_states =
        untagged_len > 0 ? encode_text(untagged_ids) : std::vector<float>{};

    std::vector<float> voice_states(static_cast<std::size_t>(cfg.caption_dim), 0.0F);
    std::int64_t voice_len = 0;
    if (has_voice) {
        voice_len = static_cast<std::int64_t>(voice_ids.size());
        std::vector<std::int32_t> mask(static_cast<std::size_t>(voice_len), 1);
        const auto outs = engines_.caption_encoder->forward({
            {"input_ids", make_tensor(voice_ids, {1, voice_len}, DType::kInt32)},
            {"attention_mask", make_tensor(mask, {1, voice_len}, DType::kInt32)},
        });
        voice_states = extract_f32(outs, "voice_states", {1, voice_len, cfg.caption_dim});
    }

    std::vector<float> style_states(static_cast<std::size_t>(cfg.caption_dim), 0.0F);
    std::int64_t style_len = 0;
    if (has_style) {
        style_len = static_cast<std::int64_t>(style_ids.size());
        std::vector<std::int32_t> mask(static_cast<std::size_t>(style_len), 1);
        const auto outs = engines_.caption_encoder->forward({
            {"input_ids", make_tensor(style_ids, {1, style_len}, DType::kInt32)},
            {"attention_mask", make_tensor(mask, {1, style_len}, DType::kInt32)},
        });
        style_states = extract_f32(outs, "style_states", {1, style_len, cfg.caption_dim});
    }

    const double fps = static_cast<double>(cfg.sample_rate) / static_cast<double>(cfg.hop_length);
    const double min_seconds = static_cast<double>(cfg.min_latent_frames) / fps;
    const double max_seconds = static_cast<double>(cfg.max_latent_frames) / fps;
    std::int64_t num_frames = cfg.min_latent_frames;
    std::int64_t manual_target_samples = 0;
    if (seconds > 0.0) {
        const double safe_seconds =
            duration_scale > 1.0 ? std::min(seconds, max_seconds / duration_scale) : seconds;
        const double scaled = std::clamp(safe_seconds * duration_scale, min_seconds, max_seconds);
        const std::int64_t min_samples = cfg.min_latent_frames * cfg.hop_length;
        const std::int64_t max_samples = cfg.max_latent_frames * cfg.hop_length;
        manual_target_samples = std::clamp(
            static_cast<std::int64_t>(std::llround(scaled * static_cast<double>(cfg.sample_rate))),
            min_samples, max_samples);
        num_frames = (manual_target_samples + cfg.hop_length - 1) / cfg.hop_length;
    } else {
        const std::vector<float> voice_vec =
            has_voice ? mean_pool_sequence(voice_states, voice_len, cfg.caption_dim)
                      : std::vector<float>(static_cast<std::size_t>(cfg.caption_dim), 0.0F);
        const std::vector<float> style_vec =
            has_style ? mean_pool_sequence(style_states, style_len, cfg.caption_dim)
                      : std::vector<float>(static_cast<std::size_t>(cfg.caption_dim), 0.0F);
        const auto dp_outs = engines_.duration_predictor->forward({
            {"text_states", make_tensor(text_states, {1, text_len, cfg.text_dim}, DType::kFloat32)},
            {"voice_vec", make_tensor(voice_vec, {1, cfg.caption_dim}, DType::kFloat32)},
            {"style_vec", make_tensor(style_vec, {1, cfg.caption_dim}, DType::kFloat32)},
        });
        const auto hidden = extract_f32(dp_outs, "hidden", {1, text_len, cfg.duration_hidden_dim});
        const auto token_logits = extract_f32(dp_outs, "token_logits", {1, text_len});
        const auto scope_alpha = extract_f32(dp_outs, "scope_alpha", {1, text_len});
        const auto layout = build_duration_token_layout(text_ids, assets_.bracket_codes,
                                                        cfg.scope_open_ids, cfg.scope_close_ids);
        const double predicted =
            sum_duration_frames(hidden, token_logits, scope_alpha, layout, assets_.unit_head,
                                cfg.duration_hidden_dim, cfg.norm_eps);
        if (!std::isfinite(predicted))
            throw std::runtime_error("Irodori-TTS non-finite duration prediction");
        const double max_frames_d = static_cast<double>(cfg.max_latent_frames);
        const double safe_predicted =
            duration_scale > 1.0 ? std::min(predicted, max_frames_d / duration_scale) : predicted;
        const double clamped_frames =
            std::clamp(safe_predicted * duration_scale, static_cast<double>(cfg.min_latent_frames),
                       max_frames_d);
        num_frames = static_cast<std::int64_t>(std::llround(clamped_frames));
    }
    num_frames = std::clamp(num_frames, cfg.min_latent_frames, cfg.max_latent_frames);

    // Precompute per-layer KV caches once per utterance via context_proj.plan.
    const std::int64_t proj_voice_len = has_voice ? voice_len : 1;
    const std::int64_t proj_style_len = has_style ? style_len : 1;
    const auto ctx_outs = engines_.context_proj->forward({
        {"text_states", make_tensor(text_states, {1, text_len, cfg.text_dim}, DType::kFloat32)},
        {"voice_states",
         make_tensor(voice_states, {1, proj_voice_len, cfg.caption_dim}, DType::kFloat32)},
        {"style_states",
         make_tensor(style_states, {1, proj_style_len, cfg.caption_dim}, DType::kFloat32)},
    });
    const auto text_k =
        extract_f32(ctx_outs, "text_k", {cfg.num_layers, cfg.num_heads, text_len, cfg.head_dim});
    const auto text_v =
        extract_f32(ctx_outs, "text_v", {cfg.num_layers, cfg.num_heads, text_len, cfg.head_dim});
    const auto voice_k = has_voice
                             ? extract_f32(ctx_outs, "voice_k",
                                           {cfg.num_layers, cfg.num_heads, voice_len, cfg.head_dim})
                             : std::vector<float>{};
    const auto voice_v = has_voice
                             ? extract_f32(ctx_outs, "voice_v",
                                           {cfg.num_layers, cfg.num_heads, voice_len, cfg.head_dim})
                             : std::vector<float>{};
    const auto style_k = has_style
                             ? extract_f32(ctx_outs, "style_k",
                                           {cfg.num_layers, cfg.num_heads, style_len, cfg.head_dim})
                             : std::vector<float>{};
    const auto style_v = has_style
                             ? extract_f32(ctx_outs, "style_v",
                                           {cfg.num_layers, cfg.num_heads, style_len, cfg.head_dim})
                             : std::vector<float>{};

    std::vector<float> untagged_k;
    std::vector<float> untagged_v;
    if (untagged_len > 0) {
        std::vector<float> dummy_cap(static_cast<std::size_t>(cfg.caption_dim), 0.0F);
        const auto u_outs = engines_.context_proj->forward({
            {"text_states",
             make_tensor(untagged_states, {1, untagged_len, cfg.text_dim}, DType::kFloat32)},
            {"voice_states", make_tensor(dummy_cap, {1, 1, cfg.caption_dim}, DType::kFloat32)},
            {"style_states", make_tensor(dummy_cap, {1, 1, cfg.caption_dim}, DType::kFloat32)},
        });
        untagged_k = extract_f32(u_outs, "text_k",
                                 {cfg.num_layers, cfg.num_heads, untagged_len, cfg.head_dim});
        untagged_v = extract_f32(u_outs, "text_v",
                                 {cfg.num_layers, cfg.num_heads, untagged_len, cfg.head_dim});
    }

    // Build linear RF time schedule from 0.999 down to 0.0 and active CFG sets per step.
    std::vector<float> t_schedule(static_cast<std::size_t>(num_steps) + 1);
    for (std::int64_t i = 0; i <= num_steps; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(num_steps);
        t_schedule[static_cast<std::size_t>(i)] = static_cast<float>((1.0 - u) * kInitialT);
    }

    const double tag_start = std::max(cfg_min_t_tag, cfg_min_t);
    std::vector<double> tag_coefs(static_cast<std::size_t>(num_steps), 0.0);
    if (untagged_len > 0) {
        for (std::int64_t i = 0; i < num_steps; ++i) {
            const double tv = static_cast<double>(t_schedule[static_cast<std::size_t>(i)]);
            const double tag_t = (tag_start <= tv && tv <= cfg_max_t) ? cfg_scale_tag : 0.0;
            const double text_t = (cfg_min_t <= tv && tv <= cfg_max_t) ? cfg_scale_text : 0.0;
            tag_coefs[static_cast<std::size_t>(i)] = tag_t - text_t;
        }
    }

    std::vector<std::vector<BranchKind>> active_per_step(static_cast<std::size_t>(num_steps));
    const std::int64_t S_ctx = std::max(text_len, untagged_len) + voice_len + style_len;
    if (S_ctx > cfg.max_ctx_len)
        throw std::invalid_argument("Irodori-TTS combined context length exceeds max_ctx_len");

    std::int64_t peak_batch = 1;
    for (std::int64_t i = 0; i < num_steps; ++i) {
        const double tv = static_cast<double>(t_schedule[static_cast<std::size_t>(i)]);
        auto& active = active_per_step[static_cast<std::size_t>(i)];
        if (cfg_scale_text > 0.0 && cfg_min_t <= tv && tv <= cfg_max_t)
            active.push_back(BranchKind::kText);
        if (has_voice && cfg_scale_voice > 0.0 && cfg_min_t_voice <= tv && tv <= cfg_max_t)
            active.push_back(BranchKind::kVoice);
        if (has_style && cfg_scale_style > 0.0 && cfg_min_t_style <= tv && tv <= cfg_max_t)
            active.push_back(BranchKind::kStyle);
        if (untagged_len > 0 && tag_coefs[static_cast<std::size_t>(i)] != 0.0)
            active.push_back(BranchKind::kTag);
        const std::int64_t step_batch = 1 + static_cast<std::int64_t>(active.size());
        if (step_batch > cfg.max_cfg_batch)
            throw std::runtime_error("Irodori-TTS active CFG batch exceeds engine max_cfg_batch");
        peak_batch = std::max(peak_batch, step_batch);
    }

    const std::int64_t kv_bytes_per_token =
        2LL * static_cast<std::int64_t>(sizeof(float)) * cfg.num_layers * cfg.model_dim;
    const std::int64_t live_kv_tokens =
        text_len + untagged_len + voice_len + style_len + peak_batch * S_ctx;
    if (kv_bytes_per_token <= 0 || live_kv_tokens > kMaxAggregateKvBytesLimit / kv_bytes_per_token)
        throw std::runtime_error("Irodori-TTS live KV cache allocation exceeds 1 GiB limit");

    const std::size_t latent_elems = static_cast<std::size_t>(num_frames * cfg.latent_dim);
    std::vector<float> x_t = sample_initial_noise(static_cast<std::uint64_t>(seed), latent_elems);
    std::vector<float> x_batched;
    std::vector<float> t_batched;
    PackedKv pack;
    std::vector<BranchKind> cached_active;
    bool has_cached_pack = false;

    for (std::int64_t i = 0; i < num_steps; ++i) {
        const float t = t_schedule[static_cast<std::size_t>(i)];
        const float dt = t_schedule[static_cast<std::size_t>(i + 1)] - t;
        const auto& active = active_per_step[static_cast<std::size_t>(i)];
        if (!has_cached_pack || active != cached_active) {
            fill_packed_kv(pack, active, num_frames, cfg.num_layers, cfg.num_heads, cfg.head_dim,
                           text_k, text_v, text_len, untagged_k, untagged_v, untagged_len, voice_k,
                           voice_v, voice_len, style_k, style_v, style_len);
            cached_active = active;
            has_cached_pack = true;
        }
        const std::int64_t B = pack.batch;

        x_batched.resize(static_cast<std::size_t>(B) * latent_elems);
        for (std::int64_t b = 0; b < B; ++b) {
            std::memcpy(x_batched.data() + static_cast<std::size_t>(b) * latent_elems, x_t.data(),
                        latent_elems * sizeof(float));
        }
        t_batched.assign(static_cast<std::size_t>(B), t);

        const auto dit_outs = engines_.dit->forward({
            {"x_t", make_tensor(x_batched, {B, num_frames, cfg.latent_dim}, DType::kFloat32)},
            {"t", make_tensor(t_batched, {B}, DType::kFloat32)},
            {"ctx_k",
             make_tensor(pack.ctx_k, {cfg.num_layers, B, cfg.num_heads, S_ctx, cfg.head_dim},
                         DType::kFloat32)},
            {"ctx_v",
             make_tensor(pack.ctx_v, {cfg.num_layers, B, cfg.num_heads, S_ctx, cfg.head_dim},
                         DType::kFloat32)},
            {"attn_mask",
             make_tensor(pack.attn_mask, {B, 1, 1, num_frames + S_ctx}, DType::kFloat32)},
        });
        const auto vel = extract_f32(dit_outs, "velocity", {B, num_frames, cfg.latent_dim});
        const float* v_cond = vel.data();

        for (std::size_t idx = 0; idx < latent_elems; ++idx) {
            double v = static_cast<double>(v_cond[idx]);
            for (std::size_t k = 0; k < active.size(); ++k) {
                double scale = 0.0;
                switch (active[k]) {
                case BranchKind::kText:
                    scale = cfg_scale_text;
                    break;
                case BranchKind::kVoice:
                    scale = cfg_scale_voice;
                    break;
                case BranchKind::kStyle:
                    scale = cfg_scale_style;
                    break;
                case BranchKind::kTag:
                    scale = tag_coefs[static_cast<std::size_t>(i)];
                    break;
                }
                const float* v_drop = vel.data() + (k + 1) * latent_elems;
                v += scale * (static_cast<double>(v_cond[idx]) - static_cast<double>(v_drop[idx]));
            }
            const double next = static_cast<double>(x_t[idx]) + v * static_cast<double>(dt);
            const float next_f = static_cast<float>(next);
            if (!std::isfinite(next) || !std::isfinite(next_f))
                throw std::runtime_error("Irodori-TTS non-finite latent during Euler sampling");
            x_t[idx] = next_f;
        }
    }

    std::int64_t active_frames = num_frames;
    if (trim_tail && manual_target_samples == 0) {
        const std::int64_t flat = find_flattening_point(x_t, num_frames, cfg.latent_dim);
        if (flat > 0)
            active_frames = flat;
    }

    // Transpose (T, D) -> (1, D, T) for dacvae_decoder.plan.
    std::vector<float> latents_cf(static_cast<std::size_t>(cfg.latent_dim * active_frames));
    for (std::int64_t f = 0; f < active_frames; ++f) {
        for (std::int64_t d = 0; d < cfg.latent_dim; ++d) {
            latents_cf[static_cast<std::size_t>(d * active_frames + f)] =
                x_t[static_cast<std::size_t>(f * cfg.latent_dim + d)];
        }
    }

    const auto decoded = engines_.dacvae_decoder->forward({
        {"latents", {latents_cf.data(), {1, cfg.latent_dim, active_frames}, DType::kFloat32}},
    });
    const std::int64_t num_samples = active_frames * cfg.hop_length;
    auto pcm = extract_f32(decoded, "pcm", {1, 1, num_samples});
    if (manual_target_samples > 0 && pcm.size() > static_cast<std::size_t>(manual_target_samples))
        pcm.resize(static_cast<std::size_t>(manual_target_samples));

    internal::AudioResult result;
    result.samples = std::move(pcm);
    result.sample_rate = static_cast<std::uint32_t>(cfg.sample_rate);
    result.channels = 1;
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    return result;
}

} // namespace trtmc::irodori_tts

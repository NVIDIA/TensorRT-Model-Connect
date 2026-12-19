/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::irodori_tts {

constexpr std::int64_t kMaxTextLenLimit = 16384;
constexpr std::int64_t kMaxCaptionLenLimit = 16384;
constexpr std::int64_t kMaxCtxLenLimit = 65536;
constexpr std::int64_t kMaxLatentFramesLimit = 65536;
constexpr std::int64_t kMinCfgBatch = 5;
constexpr std::int64_t kMaxCfgBatchLimit = 16;
constexpr std::int64_t kMaxLatentDimLimit = 4096;
constexpr std::int64_t kMaxModelDimLimit = 65536;
constexpr std::int64_t kMaxLayersLimit = 256;
constexpr std::int64_t kMaxHeadsLimit = 512;
constexpr std::int64_t kMaxHeadDimLimit = 2048;
constexpr std::int64_t kMaxDurationHiddenLimit = 65536;
constexpr std::int64_t kMaxHopLengthLimit = 65536;
constexpr std::int64_t kMaxVocabSizeLimit = 1048576;
constexpr std::size_t kMaxScopePairsLimit = 64;
constexpr std::int64_t kMinSampleRate = 8000;
constexpr std::int64_t kMaxSampleRate = 192000;
constexpr std::int64_t kMaxPcmSamplesLimit = 2147483647LL;
constexpr std::int64_t kMaxAggregateKvBytesLimit = 1073741824LL; // 1 GiB

struct RuntimeConfig {
    std::int64_t tensor_parallel_size = 1;
    std::int64_t max_text_len = 256;
    std::int64_t max_voice_len = 256;
    std::int64_t max_style_len = 256;
    std::int64_t max_caption_len = 256;
    std::int64_t max_ctx_len = 768;
    std::int64_t max_latent_frames = 1500;
    std::int64_t min_latent_frames = 25;
    std::int64_t max_cfg_batch = 5;
    std::int64_t latent_dim = 32;
    std::int64_t model_dim = 1280;
    std::int64_t num_layers = 12;
    std::int64_t num_heads = 20;
    std::int64_t head_dim = 64;
    std::int64_t text_dim = 512;
    std::int64_t caption_dim = 512;
    std::int64_t duration_hidden_dim = 1024;
    float norm_eps = 1e-5F;
    std::int32_t sample_rate = 48000;
    std::int64_t hop_length = 1920;
    std::int64_t vocab_size = 102414;
    std::int64_t base_vocab_size = 102400;
    std::int32_t bos_token_id = 1;
    std::int32_t pad_token_id = 3;
    std::int32_t unk_token_id = 0;
    bool text_add_bos = true;
    std::vector<std::int32_t> scope_open_ids;
    std::vector<std::int32_t> scope_close_ids;
};

struct DurationUnitHead {
    std::vector<float> norm_weight;
    std::vector<float> proj_weight;
    float proj_bias = 0.0F;
};

inline std::int64_t require_bounded_int(const nlohmann::json& obj, const char* key,
                                        std::int64_t min_val, std::int64_t max_val) {
    if (!obj.contains(key) || !obj.at(key).is_number_integer())
        throw std::runtime_error(std::string("Irodori-TTS runtime.json missing integer: ") + key);
    const auto value = obj.at(key).get<std::int64_t>();
    if (value < min_val || value > max_val)
        throw std::runtime_error(std::string("Irodori-TTS runtime.json out of range: ") + key);
    return value;
}

inline std::int32_t require_nonneg_i32(const nlohmann::json& obj, const char* key) {
    return static_cast<std::int32_t>(require_bounded_int(obj, key, 0, 2147483647LL));
}

inline nlohmann::json parse_strict_json_object(std::string_view raw, const char* label) {
    std::vector<std::set<std::string>> key_stack;
    auto cb = [&](int /*depth*/, nlohmann::json::parse_event_t event,
                  nlohmann::json& parsed) -> bool {
        if (event == nlohmann::json::parse_event_t::object_start) {
            key_stack.emplace_back();
        } else if (event == nlohmann::json::parse_event_t::object_end) {
            if (!key_stack.empty())
                key_stack.pop_back();
        } else if (event == nlohmann::json::parse_event_t::key) {
            const auto key = parsed.get<std::string>();
            if (key_stack.empty() || !key_stack.back().insert(key).second) {
                throw std::runtime_error(std::string("Duplicate JSON key in ") + label + ": " +
                                         key);
            }
        }
        return true;
    };
    const auto obj = nlohmann::json::parse(raw.begin(), raw.end(), cb);
    if (!obj.is_object())
        throw std::runtime_error(std::string(label) + " must be a JSON object");
    return obj;
}

inline RuntimeConfig parse_runtime_config(std::string_view raw) {
    if (raw.find('\0') != std::string_view::npos)
        throw std::runtime_error("Irodori-TTS runtime.json contains an embedded NUL byte");
    const auto obj = parse_strict_json_object(raw, "Irodori-TTS runtime.json");

    RuntimeConfig cfg;
    cfg.tensor_parallel_size = require_bounded_int(obj, "tensor_parallel_size", 1, 1);
    cfg.max_text_len = require_bounded_int(obj, "max_text_len", 1, kMaxTextLenLimit);
    cfg.max_voice_len = require_bounded_int(obj, "max_voice_len", 1, kMaxCaptionLenLimit);
    cfg.max_style_len = require_bounded_int(obj, "max_style_len", 1, kMaxCaptionLenLimit);
    cfg.max_caption_len = require_bounded_int(obj, "max_caption_len", 1, kMaxCaptionLenLimit);
    cfg.max_ctx_len = require_bounded_int(obj, "max_ctx_len", 1, kMaxCtxLenLimit);
    cfg.max_latent_frames = require_bounded_int(obj, "max_latent_frames", 1, kMaxLatentFramesLimit);
    cfg.min_latent_frames = require_bounded_int(obj, "min_latent_frames", 1, kMaxLatentFramesLimit);
    cfg.max_cfg_batch = require_bounded_int(obj, "max_cfg_batch", kMinCfgBatch, kMaxCfgBatchLimit);
    cfg.latent_dim = require_bounded_int(obj, "latent_dim", 1, kMaxLatentDimLimit);
    cfg.model_dim = require_bounded_int(obj, "model_dim", 1, kMaxModelDimLimit);
    cfg.num_layers = require_bounded_int(obj, "num_layers", 1, kMaxLayersLimit);
    cfg.num_heads = require_bounded_int(obj, "num_heads", 2, kMaxHeadsLimit);
    cfg.head_dim = require_bounded_int(obj, "head_dim", 2, kMaxHeadDimLimit);
    cfg.text_dim = require_bounded_int(obj, "text_dim", 1, kMaxModelDimLimit);
    cfg.caption_dim = require_bounded_int(obj, "caption_dim", 1, kMaxModelDimLimit);
    cfg.duration_hidden_dim =
        require_bounded_int(obj, "duration_hidden_dim", 1, kMaxDurationHiddenLimit);
    cfg.hop_length = require_bounded_int(obj, "hop_length", 1, kMaxHopLengthLimit);
    cfg.vocab_size = require_bounded_int(obj, "vocab_size", 1, kMaxVocabSizeLimit);
    cfg.base_vocab_size = require_bounded_int(obj, "base_vocab_size", 1, cfg.vocab_size);
    cfg.sample_rate = static_cast<std::int32_t>(
        require_bounded_int(obj, "sample_rate", kMinSampleRate, kMaxSampleRate));

    cfg.bos_token_id = require_nonneg_i32(obj, "bos_token_id");
    cfg.pad_token_id = require_nonneg_i32(obj, "pad_token_id");
    cfg.unk_token_id = require_nonneg_i32(obj, "unk_token_id");

    if (!obj.contains("norm_eps") || !obj.at("norm_eps").is_number())
        throw std::runtime_error("Irodori-TTS runtime.json missing norm_eps");
    cfg.norm_eps = static_cast<float>(obj.at("norm_eps").get<double>());
    if (!std::isfinite(cfg.norm_eps) || cfg.norm_eps <= 0.0F)
        throw std::runtime_error("Irodori-TTS runtime.json invalid norm_eps");

    if (!obj.contains("text_add_bos") || !obj.at("text_add_bos").is_boolean())
        throw std::runtime_error("Irodori-TTS runtime.json missing text_add_bos");
    cfg.text_add_bos = obj.at("text_add_bos").get<bool>();

    if (!obj.contains("scope_open_ids") || !obj.at("scope_open_ids").is_array() ||
        !obj.contains("scope_close_ids") || !obj.at("scope_close_ids").is_array())
        throw std::runtime_error("Irodori-TTS runtime.json missing scope token pairs");
    auto parse_id_array = [&](const char* key) {
        std::vector<std::int32_t> ids;
        for (const auto& item : obj.at(key)) {
            if (!item.is_number_integer())
                throw std::runtime_error(std::string("Irodori-TTS non-integer ID in ") + key);
            const auto val = item.get<std::int64_t>();
            if (val < cfg.base_vocab_size || val >= cfg.vocab_size)
                throw std::runtime_error(std::string("Irodori-TTS out-of-range scope ID in ") +
                                         key);
            ids.push_back(static_cast<std::int32_t>(val));
        }
        return ids;
    };
    cfg.scope_open_ids = parse_id_array("scope_open_ids");
    cfg.scope_close_ids = parse_id_array("scope_close_ids");
    if (cfg.scope_open_ids.empty() || cfg.scope_open_ids.size() != cfg.scope_close_ids.size() ||
        cfg.scope_open_ids.size() > kMaxScopePairsLimit)
        throw std::runtime_error("Irodori-TTS runtime.json invalid scope open/close counts");
    std::set<std::int32_t> seen_scope_ids;
    for (std::size_t i = 0; i < cfg.scope_open_ids.size(); ++i) {
        if (!seen_scope_ids.insert(cfg.scope_open_ids[i]).second ||
            !seen_scope_ids.insert(cfg.scope_close_ids[i]).second) {
            throw std::runtime_error("Irodori-TTS runtime.json duplicate scope token ID");
        }
    }

    if (cfg.max_caption_len != std::max(cfg.max_voice_len, cfg.max_style_len))
        throw std::runtime_error("Irodori-TTS runtime.json max_caption_len must equal "
                                 "max(max_voice_len, max_style_len)");
    if (cfg.min_latent_frames > cfg.max_latent_frames)
        throw std::runtime_error("Irodori-TTS runtime.json min_latent_frames > max_latent_frames");
    if (cfg.num_heads * cfg.head_dim != cfg.model_dim || (cfg.num_heads % 2) != 0 ||
        (cfg.head_dim % 2) != 0)
        throw std::runtime_error("Irodori-TTS runtime.json invalid DiT head geometry");
    if (cfg.max_ctx_len < cfg.max_text_len + cfg.max_voice_len + cfg.max_style_len)
        throw std::runtime_error(
            "Irodori-TTS runtime.json max_ctx_len < max_text_len + max_voice_len + max_style_len");
    if (cfg.max_latent_frames * cfg.hop_length > kMaxPcmSamplesLimit)
        throw std::runtime_error("Irodori-TTS runtime.json max PCM sample count exceeds limit");
    // Aggregate live host KV bytes across source K/V (text + untagged + voice + style) and the
    // single reused packed K/V buffer. All factors are bounded above so 64-bit math cannot
    // overflow.
    const std::int64_t kv_bytes_per_token =
        2LL * static_cast<std::int64_t>(sizeof(float)) * cfg.num_layers * cfg.model_dim;
    const std::int64_t source_kv_tokens =
        2LL * cfg.max_text_len + cfg.max_voice_len + cfg.max_style_len;
    const std::int64_t packed_kv_tokens = cfg.max_cfg_batch * cfg.max_ctx_len;
    if (kv_bytes_per_token <= 0 ||
        source_kv_tokens + packed_kv_tokens > kMaxAggregateKvBytesLimit / kv_bytes_per_token)
        throw std::runtime_error("Irodori-TTS runtime.json aggregate KV bytes exceed 1 GiB limit");
    if (cfg.bos_token_id >= cfg.vocab_size || cfg.pad_token_id >= cfg.vocab_size)
        throw std::runtime_error("Irodori-TTS runtime.json token ID exceeds vocab_size");
    if (cfg.unk_token_id >= cfg.base_vocab_size)
        throw std::runtime_error("Irodori-TTS runtime.json unk_token_id exceeds base_vocab_size");

    return cfg;
}

inline DurationUnitHead parse_unit_head(const std::vector<char>& bytes, std::int64_t hidden_dim) {
    const std::uint32_t endian_marker = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian_marker) != 1)
        throw std::runtime_error("Irodori-TTS bundles require a little-endian host");
    if (hidden_dim <= 0 || hidden_dim > kMaxDurationHiddenLimit)
        throw std::runtime_error("Irodori-TTS invalid duration_hidden_dim for unit head");
    const std::size_t count = static_cast<std::size_t>(2 * hidden_dim + 1);
    const std::size_t expected = count * sizeof(float);
    if (bytes.size() != expected)
        throw std::runtime_error("Irodori-TTS invalid duration_unit_head.bin section size");
    std::vector<float> raw(count);
    std::memcpy(raw.data(), bytes.data(), bytes.size());
    for (float v : raw) {
        if (!std::isfinite(v))
            throw std::runtime_error("Irodori-TTS nonfinite weight in duration_unit_head.bin");
    }
    DurationUnitHead head;
    head.norm_weight.assign(raw.begin(), raw.begin() + hidden_dim);
    head.proj_weight.assign(raw.begin() + hidden_dim, raw.begin() + 2 * hidden_dim);
    head.proj_bias = raw.back();
    return head;
}

} // namespace trtmc::irodori_tts

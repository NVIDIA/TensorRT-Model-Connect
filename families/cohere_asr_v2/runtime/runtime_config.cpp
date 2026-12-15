/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cohere_asr_v2/runtime/runtime_config.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::cohere_asr_v2 {
namespace {

using Json = nlohmann::json;

std::int32_t require_i32(const Json& obj, const char* key, std::int32_t min_val,
                         std::int32_t max_val = std::numeric_limits<std::int32_t>::max()) {
    if (!obj.is_object() || !obj.contains(key))
        throw std::runtime_error(std::string("cohere_asr_v2: missing integer field ") + key);
    const auto& value = obj.at(key);
    if (!value.is_number_integer())
        throw std::runtime_error(std::string("cohere_asr_v2: field must be integer: ") + key);
    const auto raw = value.get<std::int64_t>();
    if (raw < min_val || raw > max_val)
        throw std::runtime_error(std::string("cohere_asr_v2: integer field out of range: ") + key);
    return static_cast<std::int32_t>(raw);
}

double require_f64(const Json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key))
        throw std::runtime_error(std::string("cohere_asr_v2: missing numeric field ") + key);
    const auto& value = obj.at(key);
    if (!value.is_number())
        throw std::runtime_error(std::string("cohere_asr_v2: field must be numeric: ") + key);
    const double raw = value.get<double>();
    if (!std::isfinite(raw))
        throw std::runtime_error(std::string("cohere_asr_v2: field must be finite: ") + key);
    return raw;
}

const Json& require_object(const Json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || !obj.at(key).is_object())
        throw std::runtime_error(std::string("cohere_asr_v2: missing object field ") + key);
    return obj.at(key);
}

void require_id(std::int32_t id, std::int32_t vocab_size, const char* label) {
    if (id < 0 || id >= vocab_size)
        throw std::runtime_error(std::string("cohere_asr_v2: out-of-range id for ") + label);
}

} // namespace

std::int64_t subsampled_length(std::int64_t input_frames, std::int32_t subsampling_factor) {
    std::int64_t length = input_frames;
    for (std::int32_t factor = subsampling_factor; factor > 1; factor /= 2)
        length = (length - 1) / 2 + 1;
    return length;
}

RuntimeConfig parse_runtime_config(const std::vector<char>& bytes) {
    if (bytes.empty())
        throw std::runtime_error("cohere_asr_v2: runtime.json is empty");
    if (std::find(bytes.begin(), bytes.end(), '\0') != bytes.end())
        throw std::runtime_error("cohere_asr_v2: runtime.json contains a raw NUL byte");

    std::vector<std::unordered_set<std::string>> seen_keys;
    const auto root = Json::parse(
        bytes.begin(), bytes.end(), [&](int depth, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::object_start) {
                if (static_cast<std::size_t>(depth) >= seen_keys.size())
                    seen_keys.resize(static_cast<std::size_t>(depth) + 1);
                seen_keys[static_cast<std::size_t>(depth)].clear();
            } else if (event == Json::parse_event_t::key) {
                auto& bucket = seen_keys[static_cast<std::size_t>(depth - 1)];
                if (!bucket.insert(value.get<std::string>()).second)
                    throw std::runtime_error("cohere_asr_v2: duplicate key in runtime.json");
            }
            return true;
        });
    if (!root.is_object())
        throw std::runtime_error("cohere_asr_v2: runtime.json root must be an object");

    if (require_i32(root, "version", 1, 1) != 1)
        throw std::runtime_error("cohere_asr_v2: unsupported runtime.json version");

    RuntimeConfig cfg;
    if (!root.contains("cache_dtype") || !root.at("cache_dtype").is_string())
        throw std::runtime_error("cohere_asr_v2: runtime.json missing cache_dtype");
    const auto dtype_str = root.at("cache_dtype").get<std::string>();
    if (dtype_str == "bf16") {
        cfg.cache_dtype = DType::kBFloat16;
    } else if (dtype_str == "fp32") {
        cfg.cache_dtype = DType::kFloat32;
    } else {
        throw std::runtime_error("cohere_asr_v2: unsupported cache_dtype " + dtype_str);
    }

    cfg.prompt_length = require_i32(root, "prompt_length", 6, 6);
    cfg.max_target_positions = require_i32(root, "max_target_positions", 16, 4096);
    cfg.max_enc_frames = require_i32(root, "max_enc_frames", 1, 16384);

    const auto& enc = require_object(root, "encoder");
    cfg.num_mel_bins = require_i32(enc, "num_mel_bins", 1, 2048);
    cfg.subsampling_factor = require_i32(enc, "subsampling_factor", 2, 64);
    if ((cfg.subsampling_factor & (cfg.subsampling_factor - 1)) != 0)
        throw std::runtime_error("cohere_asr_v2: subsampling_factor must be a power of two");

    const auto& dec = require_object(root, "decoder");
    cfg.vocab_size = require_i32(dec, "vocab_size", 256, 524288);
    cfg.num_layers = require_i32(dec, "num_layers", 1, 128);
    cfg.num_attention_heads = require_i32(dec, "num_attention_heads", 1, 128);
    cfg.num_key_value_heads = require_i32(dec, "num_key_value_heads", 1, cfg.num_attention_heads);
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0)
        throw std::runtime_error("cohere_asr_v2: invalid decoder GQA head ratio");
    cfg.head_dim = require_i32(dec, "head_dim", 2, 1024);

    const auto& fe = require_object(root, "frontend");
    cfg.frontend.feature_size = require_i32(fe, "feature_size", 1, 2048);
    if (cfg.frontend.feature_size != cfg.num_mel_bins)
        throw std::runtime_error(
            "cohere_asr_v2: frontend feature_size disagrees with num_mel_bins");
    cfg.frontend.sampling_rate = require_i32(fe, "sampling_rate", 1000, 192000);
    cfg.frontend.hop_length = require_i32(fe, "hop_length", 1, 8192);
    cfg.frontend.n_fft = require_i32(fe, "n_fft", 2, 16384);
    if ((cfg.frontend.n_fft & (cfg.frontend.n_fft - 1)) != 0)
        throw std::runtime_error("cohere_asr_v2: n_fft must be a power of two");
    cfg.frontend.win_length = require_i32(fe, "win_length", 2, cfg.frontend.n_fft);
    cfg.frontend.preemphasis = require_f64(fe, "preemphasis");
    if (cfg.frontend.preemphasis < 0.0 || cfg.frontend.preemphasis >= 1.0)
        throw std::runtime_error("cohere_asr_v2: preemphasis out of [0, 1)");
    cfg.frontend.dither = fe.contains("dither") ? require_f64(fe, "dither") : 1e-5;
    if (cfg.frontend.dither < 0.0 || cfg.frontend.dither > 1e-4)
        throw std::runtime_error("cohere_asr_v2: dither out of [0, 1e-4]");
    const std::int64_t mel_filter_bytes = static_cast<std::int64_t>(cfg.frontend.feature_size) *
                                          static_cast<std::int64_t>(cfg.frontend.n_fft / 2 + 1) *
                                          static_cast<std::int64_t>(sizeof(float));
    if (mel_filter_bytes > 8LL * 1024LL * 1024LL)
        throw std::runtime_error("cohere_asr_v2: mel filterbank exceeds 8 MiB runtime limit");
    cfg.frontend.max_audio_clip_s = require_f64(fe, "max_audio_clip_s");
    cfg.frontend.overlap_chunk_second = require_f64(fe, "overlap_chunk_second");
    if (cfg.frontend.max_audio_clip_s <= 0.0 || cfg.frontend.overlap_chunk_second < 0.0 ||
        cfg.frontend.overlap_chunk_second >= cfg.frontend.max_audio_clip_s)
        throw std::runtime_error("cohere_asr_v2: invalid audio chunking durations");

    const std::int64_t min_chunk_samples = std::int64_t{4} * cfg.frontend.hop_length;
    constexpr std::int64_t kMaxChunkSamples = std::int64_t{4} * 1024 * 1024;
    const std::int64_t max_chunk_samples_limit =
        std::min<std::int64_t>(std::int64_t{65535} * cfg.frontend.hop_length, kMaxChunkSamples);
    const double raw_max_samples =
        cfg.frontend.max_audio_clip_s * static_cast<double>(cfg.frontend.sampling_rate);
    if (!std::isfinite(raw_max_samples) ||
        raw_max_samples < static_cast<double>(min_chunk_samples) ||
        raw_max_samples > static_cast<double>(max_chunk_samples_limit))
        throw std::runtime_error("cohere_asr_v2: max_audio_clip_s out of supported sample range");
    const std::int64_t expected_max_samples = std::llround(raw_max_samples);
    if (expected_max_samples < min_chunk_samples || expected_max_samples > max_chunk_samples_limit)
        throw std::runtime_error("cohere_asr_v2: max_chunk_samples out of supported range");
    cfg.frontend.max_chunk_samples =
        require_i32(fe, "max_chunk_samples", static_cast<std::int32_t>(min_chunk_samples),
                    static_cast<std::int32_t>(max_chunk_samples_limit));
    if (cfg.frontend.max_chunk_samples != expected_max_samples)
        throw std::runtime_error(
            "cohere_asr_v2: max_chunk_samples disagrees with max_audio_clip_s * sampling_rate");

    const double raw_overlap_samples =
        cfg.frontend.overlap_chunk_second * static_cast<double>(cfg.frontend.sampling_rate);
    const std::int64_t max_overlap_samples = expected_max_samples / 2;
    if (!std::isfinite(raw_overlap_samples) || raw_overlap_samples < 0.0 ||
        raw_overlap_samples > static_cast<double>(max_overlap_samples))
        throw std::runtime_error(
            "cohere_asr_v2: overlap_chunk_second out of supported sample range");
    const std::int64_t expected_overlap_samples = std::llround(raw_overlap_samples);
    if (expected_overlap_samples < 0 || expected_overlap_samples > max_overlap_samples)
        throw std::runtime_error("cohere_asr_v2: overlap_samples out of supported range");
    cfg.frontend.overlap_samples =
        require_i32(fe, "overlap_samples", 0, cfg.frontend.max_chunk_samples / 2);
    if (cfg.frontend.overlap_samples != expected_overlap_samples)
        throw std::runtime_error(
            "cohere_asr_v2: overlap_samples disagrees with overlap_chunk_second * sampling_rate");

    cfg.frontend.min_energy_window_samples =
        require_i32(fe, "min_energy_window_samples", 1, 1048576);
    cfg.frontend.max_mel_frames = require_i32(fe, "max_mel_frames", 3, 65536);
    const std::int64_t expected_mel_frames =
        static_cast<std::int64_t>(cfg.frontend.max_chunk_samples) / cfg.frontend.hop_length + 1;
    if (cfg.frontend.max_mel_frames != expected_mel_frames)
        throw std::runtime_error(
            "cohere_asr_v2: max_mel_frames disagrees with max_chunk_samples and hop_length");
    const std::int64_t expected_enc_frames =
        subsampled_length(cfg.frontend.max_mel_frames, cfg.subsampling_factor);
    if (cfg.max_enc_frames != expected_enc_frames)
        throw std::runtime_error(
            "cohere_asr_v2: max_enc_frames disagrees with max_mel_frames and subsampling_factor");

    const auto& pids = require_object(root, "prompt_ids");
    cfg.prompt_ids.decoder_start_id = require_i32(pids, "decoder_start_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.start_of_context_id =
        require_i32(pids, "start_of_context_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.start_of_transcript_id =
        require_i32(pids, "start_of_transcript_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.pnc_id = require_i32(pids, "pnc_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.verbatim_id = require_i32(pids, "verbatim_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.clean_id = require_i32(pids, "clean_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.unklang_id = require_i32(pids, "unklang_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.eos_id = require_i32(pids, "eos_id", 0, cfg.vocab_size - 1);
    cfg.prompt_ids.pad_id = require_i32(pids, "pad_id", 0, cfg.vocab_size - 1);

    const auto& lang_obj = require_object(pids, "language_ids");
    if (lang_obj.empty())
        throw std::runtime_error("cohere_asr_v2: prompt_ids.language_ids must not be empty");
    for (const auto& [lang, id_val] : lang_obj.items()) {
        if (lang.empty() || !id_val.is_number_integer())
            throw std::runtime_error("cohere_asr_v2: invalid language_ids entry");
        const auto id = id_val.get<std::int64_t>();
        if (id < 0 || id >= cfg.vocab_size)
            throw std::runtime_error("cohere_asr_v2: out-of-range language id for " + lang);
        cfg.prompt_ids.language_ids.emplace(lang, static_cast<std::int32_t>(id));
    }

    if (!root.contains("special_ids") || !root.at("special_ids").is_array())
        throw std::runtime_error("cohere_asr_v2: runtime.json missing special_ids array");
    for (const auto& entry : root.at("special_ids")) {
        if (!entry.is_number_integer())
            throw std::runtime_error("cohere_asr_v2: special_ids must contain integers");
        const auto raw = entry.get<std::int64_t>();
        if (raw < 0 || raw >= cfg.vocab_size)
            throw std::runtime_error("cohere_asr_v2: special_ids out of range");
        const auto id = static_cast<std::int32_t>(raw);
        require_id(id, cfg.vocab_size, "special_ids");
        if (!cfg.special_ids.insert(id).second)
            throw std::runtime_error("cohere_asr_v2: duplicate entry in special_ids");
    }

    if (!root.contains("pieces") || !root.at("pieces").is_array())
        throw std::runtime_error("cohere_asr_v2: runtime.json missing pieces array");
    const auto& pieces = root.at("pieces");
    if (pieces.size() != static_cast<std::size_t>(cfg.vocab_size))
        throw std::runtime_error("cohere_asr_v2: pieces length disagrees with vocab_size");
    cfg.pieces.reserve(pieces.size());
    for (const auto& item : pieces) {
        if (!item.is_string())
            throw std::runtime_error("cohere_asr_v2: pieces entries must be strings");
        cfg.pieces.push_back(item.get<std::string>());
    }

    auto require_piece = [&](std::int32_t id, const std::string& expected, bool require_special,
                             const char* field_name) {
        if (cfg.pieces[static_cast<std::size_t>(id)] != expected)
            throw std::runtime_error(std::string("cohere_asr_v2: prompt_ids.") + field_name +
                                     " does not match expected vocabulary piece");
        if (require_special && cfg.special_ids.count(id) == 0)
            throw std::runtime_error(std::string("cohere_asr_v2: prompt_ids.") + field_name +
                                     " must be marked special in special_ids");
    };
    require_piece(cfg.prompt_ids.decoder_start_id, "\xE2\x96\x81", false, "decoder_start_id");
    require_piece(cfg.prompt_ids.start_of_context_id, "<|startofcontext|>", true,
                  "start_of_context_id");
    require_piece(cfg.prompt_ids.start_of_transcript_id, "<|startoftranscript|>", true,
                  "start_of_transcript_id");
    require_piece(cfg.prompt_ids.pnc_id, "<|pnc|>", true, "pnc_id");
    require_piece(cfg.prompt_ids.verbatim_id, "<|verbatim|>", true, "verbatim_id");
    require_piece(cfg.prompt_ids.clean_id, "<|clean|>", true, "clean_id");
    require_piece(cfg.prompt_ids.unklang_id, "<|unklang|>", true, "unklang_id");
    require_piece(cfg.prompt_ids.eos_id, "<|endoftext|>", true, "eos_id");
    require_piece(cfg.prompt_ids.pad_id, "<pad>", true, "pad_id");
    for (const auto& [lang, id] : cfg.prompt_ids.language_ids) {
        require_piece(id, "<|" + lang + "|>", true, "language_ids");
    }

    return cfg;
}

std::vector<float> parse_mel_filters(const std::vector<char>& bytes, std::int32_t num_mels,
                                     std::int32_t num_freq_bins) {
    if (num_mels <= 0 || num_freq_bins <= 0)
        throw std::runtime_error("cohere_asr_v2: invalid mel filter dimensions");
    const std::size_t count =
        static_cast<std::size_t>(num_mels) * static_cast<std::size_t>(num_freq_bins);
    if (bytes.size() != count * sizeof(float))
        throw std::runtime_error("cohere_asr_v2: mel_filters.bin size mismatch");
    std::vector<float> filters(count);
    std::memcpy(filters.data(), bytes.data(), bytes.size());
    for (const float v : filters) {
        if (!std::isfinite(v) || v < 0.0F)
            throw std::runtime_error("cohere_asr_v2: mel_filters.bin contains invalid value");
    }
    return filters;
}

} // namespace trtmc::cohere_asr_v2

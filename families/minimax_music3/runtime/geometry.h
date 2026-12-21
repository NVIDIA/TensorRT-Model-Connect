/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/minimax_music3/runtime/pipeline.h"
#include "families/minimax_music3/runtime/prompt_format.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace trtmc::minimax_music3 {
using Shape = std::vector<std::int64_t>;

inline std::size_t checked_bytes(const Shape& shape, DType dtype) {
    auto bytes = dtype_size(dtype);
    for (auto dim : shape) {
        if (dim <= 0 ||
            static_cast<std::uint64_t>(dim) > static_cast<std::uint64_t>(PTRDIFF_MAX) / bytes)
            throw std::runtime_error("MiniMax-Music3 tensor dimensions exceed addressable storage");
        bytes *= static_cast<std::size_t>(dim);
    }
    return bytes;
}

inline void check_geometry(const MinimaxMusic3Config& c) {
    if (c.output_channels <= 0 || c.sampling_rate <= 0 || !std::isfinite(c.frame_rate_hz) ||
        c.frame_rate_hz <= 0 || c.latent_hop_length <= 0 ||
        !std::isfinite(c.latent_resample_ratio) || c.latent_resample_ratio <= 0 ||
        c.chunk_frames < 1 || c.chunk_hop < 1 || c.chunk_hop > c.chunk_frames ||
        c.chunk_latent_length < 1 || c.crop_left_latent < 0 || c.crop_right_latent < 0 ||
        std::int64_t{c.crop_left_latent} + c.crop_right_latent >= c.chunk_latent_length ||
        c.default_inference_steps < 1 || c.max_audio_frames < 1 || c.max_frames < 1 ||
        double(c.max_audio_frames) * c.latent_resample_ratio > INT32_MAX ||
        c.guidance_branches != 2 || c.num_residual_codebooks < 1 ||
        std::int64_t{c.num_residual_codebooks} + 1 != c.num_codebooks ||
        c.condition_streams != c.num_codebooks || c.audio_vocab_size < 1 ||
        c.language_model_vocab_size <= kAudioCodeOffset || c.latent_channels <= 0 ||
        c.condition_dim <= 0 || c.language_model_layers <= 0 || c.language_model_hidden_size <= 0 ||
        c.language_model_kv_width <= 0 ||
        std::int64_t{c.language_model_hidden_size} * c.condition_streams != c.frame_hidden_width ||
        !std::isfinite(c.guidance_scale) || !std::isfinite(c.temperature))
        throw std::runtime_error(
            "MiniMax-Music3 bundle has incompatible audio, decoder or window geometry");
    checked_bytes({c.max_frames, c.frame_hidden_width}, DType::kFloat32);
    checked_bytes({c.max_frames, c.num_codebooks}, DType::kInt32);
    const auto latent_frames = std::max<std::int64_t>(
        c.chunk_latent_length,
        static_cast<std::int64_t>(double(c.max_audio_frames) * c.latent_resample_ratio));
    checked_bytes({c.output_channels, latent_frames, c.latent_hop_length}, DType::kFloat32);
}

// A missing fixed dtype denotes an output the existing widening path accepts as FP32 or BF16.
inline DType check_binding(const ITrtModule& module, const std::string& name, bool input,
                           const Shape& shape, std::optional<DType> fixed = std::nullopt) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_shape(name) != shape || (input && module.input_is_dynamic(name)))
        throw std::runtime_error("MiniMax-Music3 invalid fixed binding " + name);
    const auto dtype = module.tensor_dtype(name);
    if (fixed ? dtype != *fixed : (dtype != DType::kFloat32 && dtype != DType::kBFloat16))
        throw std::runtime_error("MiniMax-Music3 invalid binding type for " + name);
    checked_bytes(shape, dtype);
    return dtype;
}

struct CacheGeometry {
    std::int32_t rows;
    Shape cache, present;
    DType dtype;
};

inline CacheGeometry validate_engines(const MinimaxMusic3Engines& nets,
                                      const MinimaxMusic3Config& c) {
    check_geometry(c);
    const auto& lm = *nets.language_model;
    const auto& depth = *nets.depth_decoder;
    const auto& encoder = *nets.condition_encoder;
    const auto& dit = *nets.dit;
    const auto& vocoder = *nets.vocoder;
    constexpr auto fp = DType::kFloat32, i32 = DType::kInt32;
    const auto h = c.language_model_hidden_size;
    const auto n = c.chunk_latent_length;
    const auto width = c.language_model_kv_width;
    const auto layer_count = static_cast<std::size_t>(c.language_model_layers);
    const auto in_count = lm.input_info().size(), out_count = lm.output_info().size();
    if (in_count < 5 || (in_count - 5) != 2 * layer_count || out_count < 2 ||
        (out_count - 2) != 2 * layer_count || !lm.has_input("cache_k_0"))
        throw std::runtime_error(
            "MiniMax-Music3 language model cache layer count disagrees with its bundle");
    auto cache = lm.tensor_shape("cache_k_0");
    // Older plans may retain the leading singleton batch axis.
    if ((cache.size() != 2 && !(cache.size() == 3 && cache[0] == 1)) || cache.back() != width)
        throw std::runtime_error("MiniMax-Music3 language model cache layout is invalid");
    const auto rows = cache[cache.size() - 2];
    if (rows < 1 || rows > INT32_MAX)
        throw std::runtime_error("MiniMax-Music3 language model cache row count is invalid");
    const auto dtype = check_binding(lm, "cache_k_0", true, cache);
    const auto present = lm.tensor_shape("present_k_0");
    if (present != Shape{1, width} && present != Shape{1, 1, width})
        throw std::runtime_error("MiniMax-Music3 decoder must return one cache row");
    for (std::size_t i = 0; i < layer_count; ++i)
        for (const char* side : {"k_", "v_"}) {
            const auto suffix = std::string(side) + std::to_string(i);
            check_binding(lm, "cache_" + suffix, true, cache, dtype);
            check_binding(lm, "present_" + suffix, false, present, dtype);
        }
    check_binding(lm, "token_id", true, {1}, i32);
    check_binding(lm, "position_id", true, {1}, i32);
    check_binding(lm, "attention_mask", true, {1, rows + 1}, fp);
    check_binding(lm, "input_embed", true, {1, h}, fp);
    check_binding(lm, "use_input_embed", true, {1}, fp);
    check_binding(lm, "logits", false, {1, c.language_model_vocab_size});
    check_binding(lm, "hidden_state", false, {1, h});

    check_binding(depth, "lm_hidden", true, {1, 1, h}, fp);
    check_binding(depth, "codes", true, {1, c.num_codebooks}, i32);
    check_binding(depth, "logits", false, {1, c.num_residual_codebooks, c.audio_vocab_size});
    check_binding(depth, "depth_hidden", false, {1, c.num_residual_codebooks, h});
    check_binding(depth, "frame_embed", false, {1, 1, h});

    check_binding(encoder, "hidden_states", true, {1, c.chunk_frames, c.frame_hidden_width}, fp);
    check_binding(encoder, "condition", false, {1, n, c.condition_dim}, fp);
    const Shape latent{1, c.latent_channels, n};
    check_binding(dit, "latents", true, latent, fp);
    check_binding(dit, "condition", true, {1, n, c.condition_dim}, fp);
    check_binding(dit, "timestep", true, {1, 1, 1}, fp);
    check_binding(dit, "velocity", false, latent, fp);
    check_binding(vocoder, "latents", true, latent, fp);
    check_binding(vocoder, "waveform", false,
                  {1, c.output_channels, std::int64_t{n} * c.latent_hop_length}, fp);
    return {static_cast<std::int32_t>(rows), std::move(cache), present, dtype};
}

inline const Tensor* host_output(const TensorMap& outputs, const char* name, const Shape& expected,
                                 DType dtype) {
    const auto it = outputs.find(name);
    const auto alignment = dtype == DType::kBFloat16 ? alignof(std::uint16_t) : alignof(float);
    if (it == outputs.end() || it->second.shape != expected || it->second.dtype != dtype ||
        !it->second.data || reinterpret_cast<std::uintptr_t>(it->second.data) % alignment != 0)
        throw std::runtime_error(std::string("MiniMax-Music3 invalid runtime tensor ") + name);
    return &it->second;
}
} // namespace trtmc::minimax_music3

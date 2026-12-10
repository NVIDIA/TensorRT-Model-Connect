/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/flux/runtime/flux_diffusion_types.h"
#include "trtmc/runtime/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace trtmc::flux {
inline std::size_t elements(std::initializer_list<int64_t> axes) {
    std::size_t result = 1;
    for (const auto n : axes) {
        if (n <= 0 || static_cast<std::uint64_t>(n) >
                          static_cast<std::uint64_t>(PTRDIFF_MAX) / sizeof(float) / result)
            throw std::runtime_error("FLUX tensor exceeds addressable float storage");
        result *= static_cast<std::size_t>(n);
    }
    return result;
}
inline const float* checked_floats(const Tensor& tensor, std::initializer_list<int64_t> expected,
                                   const char* name, bool allow_batch_one = false) {
    const auto& shape = tensor.shape;
    const bool singleton =
        allow_batch_one && shape.size() == expected.size() + 1 && shape.front() == 1;
    if (tensor.dtype != DType::kFloat32 || !tensor.data ||
        reinterpret_cast<std::uintptr_t>(tensor.data) % alignof(float) ||
        shape.size() != expected.size() + (singleton ? 1 : 0) ||
        !std::equal(expected.begin(), expected.end(), shape.begin() + (singleton ? 1 : 0)))
        throw std::runtime_error(std::string("FLUX invalid FP32 output: ") + name);
    return static_cast<const float*>(tensor.data);
}
inline void validate_profile(const FluxDiffusionConfig& c, const FluxPreprocessorWeights& w) {
    const int ph = c.patch_size.size() >= 3 ? c.patch_size[1] : 2;
    const int pw = c.patch_size.size() >= 3 ? c.patch_size[2] : 2;
    if (c.scale_factor_spatial <= 0 || ph <= 0 || pw <= 0 || c.z_dim <= 0 || c.video_height <= 0 ||
        c.video_width <= 0 || c.video_height % c.scale_factor_spatial ||
        c.video_width % c.scale_factor_spatial || c.dit_dim <= 0 || c.dit_num_heads <= 0 ||
        c.dit_dim % c.dit_num_heads || c.text_seq_len <= 0 || c.text_encoder_dim <= 0 ||
        c.num_inference_steps <= 0 || c.num_inference_steps == INT32_MAX ||
        c.max_batch_size.dit <= 0 || c.max_batch_size.text_encoder <= 0 ||
        c.max_batch_size.vae <= 0 || !std::isfinite(c.guidance_scale) ||
        !std::isfinite(c.rope_theta) || c.rope_theta <= 0)
        throw std::runtime_error("FLUX bundle has invalid spatial, text or diffusion dimensions");
    const auto h = c.video_height / c.scale_factor_spatial,
               width = c.video_width / c.scale_factor_spatial;
    const auto packed = elements({c.z_dim, ph, pw});
    if (h % ph || width % pw || h / ph == 0 || width / pw == 0 || packed > INT32_MAX ||
        std::int64_t{h} * width > INT32_MAX ||
        std::int64_t{h / ph} * (width / pw) > INT32_MAX - c.text_seq_len)
        throw std::runtime_error("FLUX packed spatial dimensions exceed the native profile");
    const auto tokens = (h / ph) * (width / pw), head_dim = c.dit_dim / c.dit_num_heads;
    std::int64_t axes = c.axes_dims_rope.empty() ? 128 : 0;
    for (auto axis : c.axes_dims_rope) {
        if (axis <= 0 || axis % 2 || axes + axis > head_dim)
            throw std::runtime_error("FLUX rotary axes exceed head width");
        axes += axis;
    }
    if (axes > head_dim)
        throw std::runtime_error("FLUX rotary dimensions exceed head width");
    elements({c.max_batch_size.dit, tokens, static_cast<int64_t>(packed)});
    elements({c.max_batch_size.dit, tokens, c.dit_dim});
    elements({c.max_batch_size.dit, c.text_seq_len, c.text_encoder_dim});
    elements({c.max_batch_size.dit, c.text_seq_len, c.dit_dim});
    elements({c.max_batch_size.dit, tokens + c.text_seq_len, head_dim});
    elements({3, c.video_height, c.video_width});
    if (!w.vae_bn_mean.empty()) {
        if (w.vae_bn_mean.size() != packed || w.vae_bn_var.size() != packed)
            throw std::runtime_error("FLUX VAE normalization must match the packed channels");
        return;
    }
    auto matrix = [](const std::vector<float>& weights, const std::vector<float>& bias, int64_t in,
                     int64_t out, bool optional) {
        if (weights.empty() && optional && bias.empty())
            return;
        if (weights.size() != elements({in, out}) ||
            (!bias.empty() && bias.size() != static_cast<std::size_t>(out)))
            throw std::runtime_error("FLUX preprocessing weights disagree with matrix dimensions");
    };
    matrix(w.patch_embed_weight, w.patch_embed_bias, packed, c.dit_dim, true);
    matrix(w.context_embed_weight, w.context_embed_bias, c.text_encoder_dim, c.dit_dim, true);
    matrix(w.time_emb_0_weight, w.time_emb_0_bias, c.freq_dim, c.dit_dim, false);
    matrix(w.time_emb_2_weight, w.time_emb_2_bias, c.dit_dim, c.dit_dim, false);
    matrix(w.text_proj_weight, w.text_proj_bias, 768, c.dit_dim, true);
    matrix(w.text_proj_2_weight, w.text_proj_2_bias, c.dit_dim, c.dit_dim, true);
    if (c.guidance_embeds && !w.guidance_emb_0_weight.empty()) {
        matrix(w.guidance_emb_0_weight, w.guidance_emb_0_bias, c.freq_dim, c.dit_dim, false);
        matrix(w.guidance_emb_2_weight, w.guidance_emb_2_bias, c.dit_dim, c.dit_dim, false);
    }
}
} // namespace trtmc::flux

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "native_visual.h"

#include "bf16.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::inkling2_loop {

namespace {

constexpr std::int64_t kMaxVisionAttnElements = 512LL * 1024LL * 1024LL;
constexpr std::int64_t kMaxVisionPatchBytes = 512LL * 1024LL * 1024LL;

// Prevent compiler FMA contraction across mul-sub boundaries even under -ffp-contract=fast.
inline float strict_fp32_mul(float a, float b) noexcept {
    volatile float prod = a * b;
    return prod;
}

template <typename ReadPixelFn>
PreparedImage prepare_image_inputs_impl(ReadPixelFn&& read_pixel, std::int32_t width,
                                        std::int32_t height, const VisualConfig& cfg) {
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("Inkling2-Loop image must have positive dimensions and data");
    const std::int32_t num_tokens = compute_image_token_count(width, height, cfg);
    const auto rows = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(height) + cfg.tile_height - 1) / cfg.tile_height);
    const auto cols = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(width) + cfg.tile_width - 1) / cfg.tile_width);
    const std::int32_t merge = cfg.spatial_merge_size;
    const std::int32_t patch = cfg.patch_size;
    const std::int32_t merge_unit = merge * merge;
    const std::int32_t num_patches = num_tokens * merge_unit;
    const std::int32_t patch_features = 3 * patch * patch;
    const std::int32_t patch_h = rows * merge;
    const std::int32_t patch_w = cols * merge;
    const std::int32_t side = cfg.posemb_grid_size;

    PreparedImage out;
    out.grid_rows = rows;
    out.grid_cols = cols;
    out.num_tokens = num_tokens;
    out.num_patches = num_patches;
    out.patches_bf16.resize(static_cast<std::size_t>(num_patches) *
                            static_cast<std::size_t>(patch_features));
    out.interp_indices.resize(static_cast<std::size_t>(num_patches) * 4U);
    out.interp_weights.resize(static_cast<std::size_t>(num_patches) * 4U);

    const std::int32_t seq_len = num_patches + 1; // index 0 = CLS
    const std::int32_t hd = cfg.head_dim;
    const std::int32_t spatial_dim = hd / 2;
    const std::int32_t n_freq = spatial_dim / 2;
    out.cos.resize(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hd), 1.0F);
    out.sin.resize(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hd), 0.0F);

    std::vector<float> inv_freq(static_cast<std::size_t>(n_freq));
    for (std::int32_t k = 0; k < n_freq; ++k) {
        const double exponent = static_cast<double>(2 * k) / static_cast<double>(spatial_dim);
        inv_freq[static_cast<std::size_t>(k)] =
            static_cast<float>(1.0 / std::pow(static_cast<double>(cfg.rope_theta), exponent));
    }

    auto axis_taps = [&](std::int32_t index, std::int32_t size, std::int32_t& t0, std::int32_t& t1,
                         float& w0, float& w1) {
        const float numer =
            strict_fp32_mul(static_cast<float>(index) + 0.5F, static_cast<float>(side));
        const float src = numer / static_cast<float>(size) - 0.5F;
        const float fl = std::floor(src);
        const auto fi = static_cast<std::int32_t>(fl);
        t0 = std::clamp(fi, 0, side - 1);
        t1 = std::clamp(fi + 1, 0, side - 1);
        w0 = std::max(0.0F, 1.0F - std::fabs(src - fl));
        w1 = std::max(0.0F, 1.0F - std::fabs(src - (fl + 1.0F)));
    };

    for (std::int32_t tr = 0; tr < rows; ++tr) {
        for (std::int32_t tc = 0; tc < cols; ++tc) {
            for (std::int32_t mr = 0; mr < merge; ++mr) {
                for (std::int32_t mc = 0; mc < merge; ++mc) {
                    const std::int32_t p_idx = ((tr * cols + tc) * merge + mr) * merge + mc;
                    std::uint16_t* dst =
                        out.patches_bf16.data() +
                        static_cast<std::size_t>(p_idx) * static_cast<std::size_t>(patch_features);

                    // 1. Pad with pad_value (-1.0) on 0..255 scale, rescale, normalize, HWC patch.
                    for (std::int32_t pr = 0; pr < patch; ++pr) {
                        const std::int32_t y = tr * cfg.tile_height + mr * patch + pr;
                        for (std::int32_t pc = 0; pc < patch; ++pc) {
                            const std::int32_t x = tc * cfg.tile_width + mc * patch + pc;
                            const bool in_bounds = (y < height && x < width);
                            const std::size_t pix_off = in_bounds
                                                            ? (static_cast<std::size_t>(y) *
                                                                   static_cast<std::size_t>(width) +
                                                               static_cast<std::size_t>(x)) *
                                                                  3U
                                                            : 0U;
                            const std::size_t dst_off =
                                (static_cast<std::size_t>(pr) * static_cast<std::size_t>(patch) +
                                 static_cast<std::size_t>(pc)) *
                                3U;
                            for (std::size_t c = 0; c < 3U; ++c) {
                                const float raw =
                                    in_bounds ? read_pixel(pix_off + c) : cfg.pad_value;
                                const float scaled = strict_fp32_mul(raw, cfg.rescale_factor);
                                const float norm = (scaled - cfg.image_mean[c]) / cfg.image_std[c];
                                dst[dst_off + c] = float_to_bf16(norm);
                            }
                        }
                    }

                    // 2. Bilinear position-embedding taps (align_corners=False).
                    const std::int32_t row = tr * merge + mr;
                    const std::int32_t col = tc * merge + mc;
                    std::int32_t h0 = 0, h1 = 0, w0 = 0, w1 = 0;
                    float wh0 = 0.0F, wh1 = 0.0F, ww0 = 0.0F, ww1 = 0.0F;
                    axis_taps(row, patch_h, h0, h1, wh0, wh1);
                    axis_taps(col, patch_w, w0, w1, ww0, ww1);
                    const auto base4 = static_cast<std::size_t>(p_idx) * 4U;
                    out.interp_indices[base4 + 0U] = h0 * side + w0;
                    out.interp_indices[base4 + 1U] = h0 * side + w1;
                    out.interp_indices[base4 + 2U] = h1 * side + w0;
                    out.interp_indices[base4 + 3U] = h1 * side + w1;
                    out.interp_weights[base4 + 0U] = wh0 * ww0;
                    out.interp_weights[base4 + 1U] = wh0 * ww1;
                    out.interp_weights[base4 + 2U] = wh1 * ww0;
                    out.interp_weights[base4 + 3U] = wh1 * ww1;

                    // 3. Axial 2D RoPE: 1-indexed (row + 1, col + 1), [freq_w, freq_h] repeated x2.
                    const auto rope_off =
                        static_cast<std::size_t>(p_idx + 1) * static_cast<std::size_t>(hd);
                    const float pos_h = static_cast<float>(row + 1);
                    const float pos_w = static_cast<float>(col + 1);
                    for (std::int32_t k = 0; k < n_freq; ++k) {
                        const float f = inv_freq[static_cast<std::size_t>(k)];
                        const float aw = pos_w * f;
                        const float ah = pos_h * f;
                        const float cw = std::cos(aw);
                        const float sw = std::sin(aw);
                        const float ch = std::cos(ah);
                        const float sh = std::sin(ah);
                        const auto idx_w = rope_off + static_cast<std::size_t>(2 * k);
                        const auto idx_h = rope_off + static_cast<std::size_t>(spatial_dim + 2 * k);
                        out.cos[idx_w] = cw;
                        out.cos[idx_w + 1U] = cw;
                        out.sin[idx_w] = sw;
                        out.sin[idx_w + 1U] = sw;
                        out.cos[idx_h] = ch;
                        out.cos[idx_h + 1U] = ch;
                        out.sin[idx_h] = sh;
                        out.sin[idx_h + 1U] = sh;
                    }
                }
            }
        }
    }
    return out;
}

} // namespace

void validate_visual_config(const VisualConfig& cfg) {
    if (cfg.max_tokens <= 0 || cfg.num_heads <= 0 || cfg.num_heads > 256 || cfg.patch_size <= 0 ||
        cfg.patch_size > 128 || cfg.spatial_merge_size <= 0 || cfg.spatial_merge_size > 16 ||
        cfg.tile_height != cfg.patch_size * cfg.spatial_merge_size ||
        cfg.tile_width != cfg.patch_size * cfg.spatial_merge_size || cfg.posemb_grid_size <= 0 ||
        cfg.head_dim <= 0 || cfg.head_dim > 512 || cfg.head_dim % 4 != 0 ||
        !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0F || cfg.text_hidden_size <= 0 ||
        !std::isfinite(cfg.pad_value) || !std::isfinite(cfg.rescale_factor) ||
        cfg.rescale_factor <= 0.0F)
        throw std::invalid_argument("Invalid Inkling2-Loop visual configuration");
    const std::int64_t merge_unit =
        static_cast<std::int64_t>(cfg.spatial_merge_size) * cfg.spatial_merge_size;
    const std::int64_t patch_features =
        static_cast<std::int64_t>(3) * cfg.patch_size * cfg.patch_size;
    const std::int64_t max_patches = static_cast<std::int64_t>(cfg.max_tokens) * merge_unit;
    const std::int64_t max_seq = max_patches + 1;
    if (max_patches <= 0 || max_seq > kMaxVisionAttnElements / cfg.num_heads / max_seq ||
        max_patches > kMaxVisionPatchBytes / (patch_features * 2LL))
        throw std::invalid_argument(
            "Inkling2-Loop visual max_tokens exceeds attention score or patch buffer limits");

    for (std::size_t c = 0; c < 3U; ++c) {
        if (!std::isfinite(cfg.image_mean[c]) || !std::isfinite(cfg.image_std[c]) ||
            cfg.image_std[c] <= 0.0F)
            throw std::invalid_argument("Invalid Inkling2-Loop visual normalization constants");
        const float samples[3] = {cfg.pad_value, 0.0F, 255.0F};
        float norm[3] = {0.0F, 0.0F, 0.0F};
        float norm_bf16[3] = {0.0F, 0.0F, 0.0F};
        for (int i = 0; i < 3; ++i) {
            const float scaled = strict_fp32_mul(samples[i], cfg.rescale_factor);
            const float shifted = scaled - cfg.image_mean[c];
            norm[i] = shifted / cfg.image_std[c];
            if (!std::isfinite(scaled) || !std::isfinite(shifted) || !std::isfinite(norm[i]))
                throw std::invalid_argument("Inkling2-Loop visual normalization overflows in FP32");
            norm_bf16[i] = bf16_to_float(float_to_bf16(norm[i]));
            if (!std::isfinite(norm_bf16[i]))
                throw std::invalid_argument("Inkling2-Loop visual normalization overflows in BF16");
        }
        if (norm[1] == norm[2])
            throw std::invalid_argument(
                "Inkling2-Loop visual normalization collapses pixel range in FP32");
        if (norm_bf16[1] == norm_bf16[2])
            throw std::invalid_argument(
                "Inkling2-Loop visual normalization collapses pixel range in BF16");
    }
    const std::int32_t spatial_dim = cfg.head_dim / 2;
    const std::int32_t n_freq = spatial_dim / 2;
    const float max_pos = static_cast<float>(static_cast<std::int64_t>(cfg.max_tokens) *
                                             static_cast<std::int64_t>(cfg.spatial_merge_size));
    for (std::int32_t k = 0; k < n_freq; ++k) {
        const double exponent = static_cast<double>(2 * k) / static_cast<double>(spatial_dim);
        const double denom = std::pow(static_cast<double>(cfg.rope_theta), exponent);
        if (denom == 0.0 || !std::isfinite(denom))
            throw std::invalid_argument("Inkling2-Loop visual rope_theta produces invalid RoPE");
        const double inv_d = 1.0 / denom;
        if (!std::isfinite(inv_d) ||
            std::fabs(inv_d) > static_cast<double>(std::numeric_limits<float>::max()))
            throw std::invalid_argument("Inkling2-Loop visual rope_theta overflows FP32 angles");
        const float inv = static_cast<float>(inv_d);
        const float max_angle = max_pos * inv;
        if (!std::isfinite(inv) || !std::isfinite(max_angle))
            throw std::invalid_argument("Inkling2-Loop visual rope_theta overflows FP32 angles");
    }
}

std::int32_t compute_image_token_count(std::int32_t width, std::int32_t height,
                                       const VisualConfig& cfg) {
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("Inkling2-Loop image must have positive dimensions");
    validate_visual_config(cfg);
    const std::int64_t rows64 =
        (static_cast<std::int64_t>(height) + cfg.tile_height - 1) / cfg.tile_height;
    const std::int64_t cols64 =
        (static_cast<std::int64_t>(width) + cfg.tile_width - 1) / cfg.tile_width;
    if (rows64 <= 0 || cols64 <= 0 || rows64 > cfg.max_tokens || cols64 > cfg.max_tokens ||
        rows64 * cols64 > cfg.max_tokens)
        throw std::invalid_argument("Inkling2-Loop image exceeds maximum visual token budget");
    return static_cast<std::int32_t>(rows64 * cols64);
}

PreparedImage prepare_image_inputs(const std::uint8_t* rgb, std::int32_t width, std::int32_t height,
                                   const VisualConfig& cfg) {
    if (!rgb)
        throw std::invalid_argument("Inkling2-Loop image must have positive dimensions and data");
    return prepare_image_inputs_impl(
        [rgb](std::size_t idx) noexcept { return static_cast<float>(rgb[idx]); }, width, height,
        cfg);
}

PreparedImage prepare_image_inputs_f32(const float* rgb, std::int32_t width, std::int32_t height,
                                       const VisualConfig& cfg) {
    if (!rgb)
        throw std::invalid_argument("Inkling2-Loop image must have positive dimensions and data");
    return prepare_image_inputs_impl(
        [rgb](std::size_t idx) {
            const float v = rgb[idx];
            if (!std::isfinite(v) || v < 0.0F || v > 1.0F)
                throw std::invalid_argument(
                    "Inkling2-Loop float32 RGB pixels must be finite and in [0, 1]");
            return strict_fp32_mul(v, 255.0F);
        },
        width, height, cfg);
}

NativeVisualEncoder::NativeVisualEncoder(std::unique_ptr<ITrtModule> module,
                                         std::unique_ptr<ITrtModule> min_module, VisualConfig cfg)
    : module_(std::move(module)), min_module_(std::move(min_module)), cfg_(cfg) {
    if (!module_ || !min_module_)
        throw std::invalid_argument("Inkling2-Loop visual encoder module is null");
    validate_visual_config(cfg_);
    if (module_->optimization_profile_count() < 2)
        throw std::invalid_argument(
            "Inkling2-Loop visual encoder requires variable and 1-tile optimization profiles");
    if (module_->input_info().size() != 5U || module_->output_info().size() != 1U ||
        min_module_->input_info().size() != 5U || min_module_->output_info().size() != 1U)
        throw std::invalid_argument("Inkling2-Loop visual encoder has unexpected binding count");
    const std::int64_t pf = static_cast<std::int64_t>(3) * cfg_.patch_size * cfg_.patch_size;
    const std::int64_t merge_unit =
        static_cast<std::int64_t>(cfg_.spatial_merge_size) * cfg_.spatial_merge_size;
    const std::int64_t max_patches = static_cast<std::int64_t>(cfg_.max_tokens) * merge_unit;
    auto check_in = [&](const char* name, DType dt, std::int64_t dim1, std::int64_t min0,
                        std::int64_t max0) {
        if (!module_->has_input(name) || module_->tensor_dtype(name) != dt ||
            !min_module_->has_input(name) || min_module_->tensor_dtype(name) != dt)
            throw std::invalid_argument(std::string("Invalid Inkling2-Loop visual input: ") + name);
        const auto shape = module_->tensor_shape(name);
        if (shape.size() != 2U || shape[1] != dim1)
            throw std::invalid_argument(
                std::string("Unexpected Inkling2-Loop visual input shape: ") + name);
        const bool axis0_ok = (max0 > min0)
                                  ? (module_->input_is_dynamic(name) &&
                                     (shape[0] == -1 || (shape[0] >= min0 && shape[0] <= max0)))
                                  : (shape[0] == -1 || shape[0] == min0);
        if (!axis0_ok)
            throw std::invalid_argument(
                std::string("Unexpected Inkling2-Loop visual input shape: ") + name);
        const auto pmin0 = module_->input_profile_shape(name, 0, ProfileShapeSelector::kMin);
        const auto pmax0 = module_->input_profile_shape(name, 0, ProfileShapeSelector::kMax);
        if (pmin0.size() != 2U || pmax0.size() != 2U || pmin0[1] != dim1 || pmax0[1] != dim1 ||
            pmin0[0] > min0 || pmax0[0] < max0)
            throw std::invalid_argument(
                std::string("Incompatible Inkling2-Loop visual profile 0 for: ") + name);
        const auto pmin1 = module_->input_profile_shape(name, 1, ProfileShapeSelector::kMin);
        const auto pmax1 = module_->input_profile_shape(name, 1, ProfileShapeSelector::kMax);
        if (pmin1.size() != 2U || pmax1.size() != 2U || pmin1[1] != dim1 || pmax1[1] != dim1 ||
            pmin1[0] > min0 || pmax1[0] < min0)
            throw std::invalid_argument(
                std::string("Incompatible Inkling2-Loop visual profile 1 for: ") + name);
    };
    check_in("patches", DType::kBFloat16, pf, merge_unit, max_patches);
    check_in("interp_indices", DType::kInt32, 4, merge_unit, max_patches);
    check_in("interp_weights", DType::kFloat32, 4, merge_unit, max_patches);
    check_in("cos", DType::kFloat32, cfg_.head_dim, merge_unit + 1, max_patches + 1);
    check_in("sin", DType::kFloat32, cfg_.head_dim, merge_unit + 1, max_patches + 1);
    if (!module_->has_output("features") || module_->tensor_dtype("features") != DType::kBFloat16 ||
        !min_module_->has_output("features") ||
        min_module_->tensor_dtype("features") != DType::kBFloat16)
        throw std::invalid_argument("Invalid Inkling2-Loop visual output binding: features");
    const auto fshape_max = module_->tensor_shape("features");
    const auto fshape_min = min_module_->tensor_shape("features");
    const bool max_ok = fshape_max.size() == 2U && fshape_max[1] == cfg_.text_hidden_size &&
                        (fshape_max[0] == -1 || fshape_max[0] == cfg_.max_tokens);
    const bool min_ok = fshape_min.size() == 2U && fshape_min[1] == cfg_.text_hidden_size &&
                        (fshape_min[0] == -1 || fshape_min[0] == 1);
    if (!max_ok || !min_ok)
        throw std::invalid_argument("Unexpected Inkling2-Loop visual output shape");
}

EncodedImage NativeVisualEncoder::encode_prepared(PreparedImage&& prep) {
    if (!module_->ok() || !min_module_->ok())
        throw std::runtime_error("Inkling2-Loop visual encoder module is not ready");
    const std::int64_t n = prep.num_patches;
    const std::int64_t pf = static_cast<std::int64_t>(3) * cfg_.patch_size * cfg_.patch_size;

    TensorMap inputs;
    inputs.emplace("patches", Tensor{prep.patches_bf16.data(), {n, pf}, DType::kBFloat16});
    inputs.emplace("interp_indices", Tensor{prep.interp_indices.data(), {n, 4}, DType::kInt32});
    inputs.emplace("interp_weights", Tensor{prep.interp_weights.data(), {n, 4}, DType::kFloat32});
    inputs.emplace("cos", Tensor{prep.cos.data(), {n + 1, cfg_.head_dim}, DType::kFloat32});
    inputs.emplace("sin", Tensor{prep.sin.data(), {n + 1, cfg_.head_dim}, DType::kFloat32});

    auto& active_mod = (prep.num_tokens == 1) ? *min_module_ : *module_;
    const auto outputs = active_mod.forward(inputs);
    const auto& feat = outputs.at("features");
    if (!feat.data || feat.dtype != DType::kBFloat16 ||
        feat.shape != std::vector<std::int64_t>{prep.num_tokens, cfg_.text_hidden_size})
        throw std::runtime_error("Unexpected Inkling2-Loop visual encoder output shape or dtype");

    EncodedImage out;
    out.grid_rows = prep.grid_rows;
    out.grid_cols = prep.grid_cols;
    out.num_tokens = prep.num_tokens;
    out.features_bf16.resize(feat.numel());
    std::memcpy(out.features_bf16.data(), feat.data, feat.nbytes());
    return out;
}

EncodedImage NativeVisualEncoder::encode_rgb(const std::uint8_t* rgb, std::int32_t width,
                                             std::int32_t height) {
    return encode_prepared(prepare_image_inputs(rgb, width, height, cfg_));
}

EncodedImage NativeVisualEncoder::encode_rgb_f32(const float* rgb, std::int32_t width,
                                                 std::int32_t height) {
    return encode_prepared(prepare_image_inputs_f32(rgb, width, height, cfg_));
}

} // namespace trtmc::inkling2_loop

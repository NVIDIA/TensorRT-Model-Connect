/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "experts.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::inkling2_loop {
namespace {

// Exact midpoint between 0x1.fefffep127 (largest FP32 that rounds to finite BF16 0x1.fep127) and
// 0x1.ff0000p127 (rounds to BF16 +inf). Because q (<=3b) * scale (<=4b) * factor (<=24b) has <=31
// significant bits, the FP64 product is exact under all rounding modes and >= cutoff matches
// round-to-nearest-even FP32 -> BF16 overflow identically.
constexpr double kBf16OverflowCutoff = 0x1.feffffp127;

constexpr double kE2M1Abs[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
};

double fp8_e4m3_abs(std::uint8_t byte) noexcept {
    const unsigned u = static_cast<unsigned>(byte) & 0x7FU;
    const unsigned exp = (u >> 3U) & 0xFU;
    const unsigned mant = u & 0x7U;
    if (exp == 0U)
        return (static_cast<double>(mant) / 8.0) * std::ldexp(1.0, -6);
    return (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, static_cast<int>(exp) - 7);
}

void validate_nvfp4_matrix_range(const char* packed_q, const char* scale_fp8, float factor,
                                 std::size_t scale_blocks, std::int32_t expert_id,
                                 const char* name) {
    for (std::size_t i = 0; i < scale_blocks; ++i) {
        if ((static_cast<std::uint8_t>(scale_fp8[i]) & 0x7FU) == 0x7FU)
            throw std::runtime_error(std::string("NaN FP8 scale in Inkling2-Loop NVFP4 expert ") +
                                     name + " record " + std::to_string(expert_id));
    }
    if (!std::isfinite(factor) || factor < 0.0F)
        throw std::runtime_error(std::string("Invalid NVFP4 ") + name +
                                 " factor in Inkling2-Loop expert " + std::to_string(expert_id));
    const double f64 = static_cast<double>(factor);
    if (!((6.0 * 448.0) * f64 >= kBf16OverflowCutoff))
        return;
    for (std::size_t blk = 0; blk < scale_blocks; ++blk) {
        const double s = fp8_e4m3_abs(static_cast<std::uint8_t>(scale_fp8[blk]));
        if (s == 0.0 || !((6.0 * s) * f64 >= kBf16OverflowCutoff))
            continue;
        double max_q = 0.0;
        const std::size_t q_off = blk * 8U;
        for (std::size_t j = 0; j < 8U; ++j) {
            const auto b = static_cast<std::uint8_t>(packed_q[q_off + j]);
            max_q = std::max(max_q, std::max(kE2M1Abs[b & 0xFU], kE2M1Abs[b >> 4U]));
        }
        const double decoded = (max_q * s) * f64;
        if (!std::isfinite(decoded) || decoded >= kBf16OverflowCutoff)
            throw std::runtime_error(std::string("Decoded NVFP4 ") + name +
                                     " weights overflow FP32/BF16 in Inkling2-Loop expert " +
                                     std::to_string(expert_id));
    }
}

void validate_mxfp8_matrix_range(const char* weight_fp8, const char* scale_e8m0,
                                 std::size_t weight_bytes, std::size_t scale_blocks,
                                 std::int32_t expert_id, const char* name) {
    for (std::size_t i = 0; i < weight_bytes; ++i) {
        if ((static_cast<std::uint8_t>(weight_fp8[i]) & 0x7FU) == 0x7FU)
            throw std::runtime_error(std::string("NaN FP8 weight in Inkling2-Loop MXFP8 expert ") +
                                     name + " record " + std::to_string(expert_id));
    }
    for (std::size_t blk = 0; blk < scale_blocks; ++blk) {
        const auto s_byte = static_cast<std::uint8_t>(scale_e8m0[blk]);
        if (s_byte == 0xFFU)
            throw std::runtime_error(
                std::string("Reserved 0xFF E8M0 scale in Inkling2-Loop MXFP8 expert ") + name +
                " record " + std::to_string(expert_id));
        if (s_byte < 245U)
            continue;
        const double s = std::ldexp(1.0, static_cast<int>(s_byte) - 127);
        const std::size_t w_off = blk * 32U;
        for (std::size_t j = 0; j < 32U; ++j) {
            const double w = fp8_e4m3_abs(static_cast<std::uint8_t>(weight_fp8[w_off + j]));
            const double decoded = w * s;
            if (!std::isfinite(decoded) || decoded >= kBf16OverflowCutoff)
                throw std::runtime_error(std::string("Decoded MXFP8 ") + name +
                                         " weights overflow FP32/BF16 in Inkling2-Loop expert " +
                                         std::to_string(expert_id));
        }
    }
}

} // namespace

void validate_expert_record(const std::vector<char>& packed, const ExpertGeometry& geom,
                            std::int32_t expert_id) {
    if (geom.hidden_size <= 0 || geom.moe_intermediate_size <= 0)
        throw std::invalid_argument("Invalid Inkling2-Loop expert geometry");
    const std::int64_t h = geom.hidden_size;
    const std::int64_t inter = geom.moe_intermediate_size;
    if (geom.format == ExpertFormat::kNvfp4) {
        if (h % 16 != 0 || inter % 16 != 0)
            throw std::invalid_argument(
                "Inkling2-Loop NVFP4 expert dimensions must be multiples of 16");
        const auto w13_q_bytes =
            static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h / 2);
        const auto w13_s_bytes =
            static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h / 16);
        const auto w2_q_bytes = static_cast<std::size_t>(h) * static_cast<std::size_t>(inter / 2);
        const auto w2_s_bytes = static_cast<std::size_t>(h) * static_cast<std::size_t>(inter / 16);
        const std::size_t expected =
            4U + w13_q_bytes + w13_s_bytes + 4U + w2_q_bytes + w2_s_bytes + 4U;
        if (packed.size() != expected || std::memcmp(packed.data(), "I2N4", 4) != 0)
            throw std::runtime_error("Corrupt Inkling2-Loop NVFP4 expert record " +
                                     std::to_string(expert_id));
        const char* base = packed.data() + 4U;
        const char* w13_q_ptr = base;
        base += w13_q_bytes;
        const char* w13_s_ptr = base;
        base += w13_s_bytes;
        float w13_factor = 0.0F;
        std::memcpy(&w13_factor, base, sizeof(w13_factor));
        validate_nvfp4_matrix_range(w13_q_ptr, w13_s_ptr, w13_factor, w13_s_bytes, expert_id,
                                    "w13");
        base += 4U;
        const char* w2_q_ptr = base;
        base += w2_q_bytes;
        const char* w2_s_ptr = base;
        base += w2_s_bytes;
        float w2_factor = 0.0F;
        std::memcpy(&w2_factor, base, sizeof(w2_factor));
        validate_nvfp4_matrix_range(w2_q_ptr, w2_s_ptr, w2_factor, w2_s_bytes, expert_id, "w2");
    } else {
        if (h % 32 != 0 || inter % 32 != 0)
            throw std::invalid_argument(
                "Inkling2-Loop MXFP8 expert dimensions must be multiples of 32");
        const auto w13_q_bytes = static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h);
        const auto w13_s_bytes =
            static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h / 32);
        const auto w2_q_bytes = static_cast<std::size_t>(h) * static_cast<std::size_t>(inter);
        const auto w2_s_bytes = static_cast<std::size_t>(h) * static_cast<std::size_t>(inter / 32);
        const std::size_t expected = 4U + w13_q_bytes + w13_s_bytes + w2_q_bytes + w2_s_bytes;
        if (packed.size() != expected || std::memcmp(packed.data(), "I2M8", 4) != 0)
            throw std::runtime_error("Corrupt Inkling2-Loop MXFP8 expert record " +
                                     std::to_string(expert_id));
        const char* base = packed.data() + 4U;
        const char* w13_q_ptr = base;
        base += w13_q_bytes;
        const char* w13_s_ptr = base;
        validate_mxfp8_matrix_range(w13_q_ptr, w13_s_ptr, w13_q_bytes, w13_s_bytes, expert_id,
                                    "w13");
        base += w13_s_bytes;
        const char* w2_q_ptr = base;
        base += w2_q_bytes;
        const char* w2_s_ptr = base;
        validate_mxfp8_matrix_range(w2_q_ptr, w2_s_ptr, w2_q_bytes, w2_s_bytes, expert_id, "w2");
    }
}

std::vector<std::uint16_t>
run_experts(ITrtModule& module, const ExpertGeometry& geom, const Tensor& tokens,
            const Tensor& selected,
            const std::function<const std::vector<char>&(std::int32_t)>& load, bool prevalidated) {
    if (geom.hidden_size <= 0 || geom.moe_intermediate_size <= 0 || geom.num_experts <= 0 ||
        geom.num_experts_per_tok <= 0 || geom.num_experts_per_tok > geom.num_experts)
        throw std::invalid_argument("Invalid Inkling2-Loop expert geometry");

    const auto hidden = static_cast<std::size_t>(geom.hidden_size);
    const auto top_k = static_cast<std::size_t>(geom.num_experts_per_tok);
    const auto n_experts = static_cast<std::size_t>(geom.num_experts);
    const std::int64_t h = geom.hidden_size;
    const std::int64_t inter = geom.moe_intermediate_size;

    if (!tokens.data || !selected.data || tokens.dtype != DType::kBFloat16 ||
        selected.dtype != DType::kInt32 || tokens.shape.size() != 2 || tokens.shape[0] < 1 ||
        tokens.shape[1] != h ||
        selected.shape != std::vector<std::int64_t>{tokens.shape[0], geom.num_experts_per_tok})
        throw std::invalid_argument("Invalid Inkling2-Loop expert routing tensors");

    const auto count = static_cast<std::size_t>(tokens.shape[0]);
    if (count > std::vector<std::uint16_t>().max_size() / top_k / hidden)
        throw std::length_error("Inkling2-Loop expert output size overflows");

    const auto* x = static_cast<const std::uint16_t*>(tokens.data);
    const auto* ids = static_cast<const std::int32_t*>(selected.data);

    std::vector<std::vector<std::size_t>> groups(n_experts);
    std::vector<std::uint8_t> seen(n_experts, 0);
    for (std::size_t t = 0; t < count; ++t) {
        std::fill(seen.begin(), seen.end(), 0);
        for (std::size_t k = 0; k < top_k; ++k) {
            const std::size_t pos = t * top_k + k;
            const std::int32_t id = ids[pos];
            if (id < 0 || id >= geom.num_experts || seen[static_cast<std::size_t>(id)] != 0)
                throw std::invalid_argument("Invalid or duplicate Inkling2-Loop expert id");
            seen[static_cast<std::size_t>(id)] = 1;
            groups[static_cast<std::size_t>(id)].push_back(pos);
        }
    }

    std::vector<std::uint16_t> result(count * top_k * hidden);
    for (std::int32_t id = 0; id < geom.num_experts; ++id) {
        const auto& group = groups[static_cast<std::size_t>(id)];
        if (group.empty())
            continue;
        const auto& packed = load(id);
        if (!prevalidated)
            validate_expert_record(packed, geom, id);

        std::vector<std::uint16_t> gathered(group.size() * hidden);
        for (std::size_t i = 0; i < group.size(); ++i) {
            const std::size_t token_idx = group[i] / top_k;
            std::memcpy(gathered.data() + i * hidden, x + token_idx * hidden,
                        hidden * sizeof(std::uint16_t));
        }

        const auto rows = static_cast<std::int64_t>(group.size());
        TensorMap inputs;
        inputs.emplace("tokens", Tensor{gathered.data(), {rows, h}, DType::kBFloat16});

        if (geom.format == ExpertFormat::kNvfp4) {
            const auto w13_q_bytes =
                static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h / 2);
            const auto w13_s_bytes =
                static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h / 16);
            const auto w2_q_bytes =
                static_cast<std::size_t>(h) * static_cast<std::size_t>(inter / 2);
            const auto w2_s_bytes =
                static_cast<std::size_t>(h) * static_cast<std::size_t>(inter / 16);
            const std::size_t expected =
                4U + w13_q_bytes + w13_s_bytes + 4U + w2_q_bytes + w2_s_bytes + 4U;
            if (packed.size() != expected || std::memcmp(packed.data(), "I2N4", 4) != 0)
                throw std::runtime_error("Corrupt Inkling2-Loop NVFP4 expert record " +
                                         std::to_string(id));
            auto* base = const_cast<char*>(packed.data()) + 4U;
            inputs.emplace("w13_packed", Tensor{base, {2 * inter, h / 2}, DType::kInt8});
            base += w13_q_bytes;
            inputs.emplace("w13_scale", Tensor{base, {2 * inter, h / 16}, DType::kFloat8E4M3});
            base += w13_s_bytes;
            inputs.emplace("w13_factor", Tensor{base, {1}, DType::kFloat32});
            base += 4U;
            inputs.emplace("w2_packed", Tensor{base, {h, inter / 2}, DType::kInt8});
            base += w2_q_bytes;
            inputs.emplace("w2_scale", Tensor{base, {h, inter / 16}, DType::kFloat8E4M3});
            base += w2_s_bytes;
            inputs.emplace("w2_factor", Tensor{base, {1}, DType::kFloat32});
        } else {
            const auto w13_q_bytes =
                static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h);
            const auto w13_s_bytes =
                static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(h / 32);
            const auto w2_q_bytes = static_cast<std::size_t>(h) * static_cast<std::size_t>(inter);
            const auto w2_s_bytes =
                static_cast<std::size_t>(h) * static_cast<std::size_t>(inter / 32);
            const std::size_t expected = 4U + w13_q_bytes + w13_s_bytes + w2_q_bytes + w2_s_bytes;
            if (packed.size() != expected || std::memcmp(packed.data(), "I2M8", 4) != 0)
                throw std::runtime_error("Corrupt Inkling2-Loop MXFP8 expert record " +
                                         std::to_string(id));
            auto* base = const_cast<char*>(packed.data()) + 4U;
            inputs.emplace("w13_fp8", Tensor{base, {2 * inter, h}, DType::kFloat8E4M3});
            base += w13_q_bytes;
            inputs.emplace("w13_scale", Tensor{base, {2 * inter, h / 32}, DType::kInt8});
            base += w13_s_bytes;
            inputs.emplace("w2_fp8", Tensor{base, {h, inter}, DType::kFloat8E4M3});
            base += w2_q_bytes;
            inputs.emplace("w2_scale", Tensor{base, {h, inter / 32}, DType::kInt8});
        }

        const auto outputs = module.forward(inputs);
        const auto& y = outputs.at("result");
        if (!y.data || y.dtype != DType::kBFloat16 || y.shape != std::vector<std::int64_t>{rows, h})
            throw std::runtime_error("Invalid Inkling2-Loop expert engine output");
        const auto* out_ptr = static_cast<const std::uint16_t*>(y.data);
        for (std::size_t i = 0; i < group.size(); ++i) {
            std::memcpy(result.data() + group[i] * hidden, out_ptr + i * hidden,
                        hidden * sizeof(std::uint16_t));
        }
    }
    return result;
}

} // namespace trtmc::inkling2_loop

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

std::vector<std::uint16_t>
run_experts(ITrtModule& module, const ExpertGeometry& geom, const Tensor& tokens,
            const Tensor& selected,
            const std::function<const std::vector<char>&(std::int32_t)>& load) {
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
            for (std::size_t i = 0; i < w13_s_bytes; ++i) {
                if ((static_cast<std::uint8_t>(base[i]) & 0x7FU) == 0x7FU)
                    throw std::runtime_error("NaN FP8 scale in Inkling2-Loop NVFP4 expert record " +
                                             std::to_string(id));
            }
            inputs.emplace("w13_scale", Tensor{base, {2 * inter, h / 16}, DType::kFloat8E4M3});
            base += w13_s_bytes;
            float w13_factor = 0.0F;
            std::memcpy(&w13_factor, base, sizeof(w13_factor));
            if (!std::isfinite(w13_factor) || w13_factor < 0.0F)
                throw std::runtime_error("Invalid NVFP4 w13 factor in Inkling2-Loop expert " +
                                         std::to_string(id));
            inputs.emplace("w13_factor", Tensor{base, {1}, DType::kFloat32});
            base += 4U;
            inputs.emplace("w2_packed", Tensor{base, {h, inter / 2}, DType::kInt8});
            base += w2_q_bytes;
            for (std::size_t i = 0; i < w2_s_bytes; ++i) {
                if ((static_cast<std::uint8_t>(base[i]) & 0x7FU) == 0x7FU)
                    throw std::runtime_error("NaN FP8 scale in Inkling2-Loop NVFP4 expert record " +
                                             std::to_string(id));
            }
            inputs.emplace("w2_scale", Tensor{base, {h, inter / 16}, DType::kFloat8E4M3});
            base += w2_s_bytes;
            float w2_factor = 0.0F;
            std::memcpy(&w2_factor, base, sizeof(w2_factor));
            if (!std::isfinite(w2_factor) || w2_factor < 0.0F)
                throw std::runtime_error("Invalid NVFP4 w2 factor in Inkling2-Loop expert " +
                                         std::to_string(id));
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
            for (std::size_t i = 0; i < w13_q_bytes; ++i) {
                if ((static_cast<std::uint8_t>(base[i]) & 0x7FU) == 0x7FU)
                    throw std::runtime_error(
                        "NaN FP8 weight in Inkling2-Loop MXFP8 expert record " +
                        std::to_string(id));
            }
            inputs.emplace("w13_fp8", Tensor{base, {2 * inter, h}, DType::kFloat8E4M3});
            base += w13_q_bytes;
            for (std::size_t i = 0; i < w13_s_bytes; ++i) {
                if (static_cast<std::uint8_t>(base[i]) == 0xFFU)
                    throw std::runtime_error(
                        "Reserved 0xFF E8M0 scale in Inkling2-Loop MXFP8 expert record " +
                        std::to_string(id));
            }
            inputs.emplace("w13_scale", Tensor{base, {2 * inter, h / 32}, DType::kInt8});
            base += w13_s_bytes;
            for (std::size_t i = 0; i < w2_q_bytes; ++i) {
                if ((static_cast<std::uint8_t>(base[i]) & 0x7FU) == 0x7FU)
                    throw std::runtime_error(
                        "NaN FP8 weight in Inkling2-Loop MXFP8 expert record " +
                        std::to_string(id));
            }
            inputs.emplace("w2_fp8", Tensor{base, {h, inter}, DType::kFloat8E4M3});
            base += w2_q_bytes;
            for (std::size_t i = 0; i < w2_s_bytes; ++i) {
                if (static_cast<std::uint8_t>(base[i]) == 0xFFU)
                    throw std::runtime_error(
                        "Reserved 0xFF E8M0 scale in Inkling2-Loop MXFP8 expert record " +
                        std::to_string(id));
            }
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

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "experts.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::qwen4_moe {

std::vector<std::uint16_t> run_experts(ITrtModule& module, const ExpertGeometry& geom,
                                       const Tensor& tokens, const Tensor& selected,
                                       const std::function<std::vector<char>(std::int32_t)>& load,
                                       ITrtModule* decode_module) {
    if (geom.hidden_size <= 0 || geom.moe_intermediate_size <= 0 || geom.num_experts <= 0 ||
        geom.num_experts_per_tok <= 0 || geom.num_experts_per_tok > geom.num_experts)
        throw std::invalid_argument("Invalid Qwen4-MoE expert geometry");

    const auto hidden = static_cast<std::size_t>(geom.hidden_size);
    const auto top_k = static_cast<std::size_t>(geom.num_experts_per_tok);
    const auto n_experts = static_cast<std::size_t>(geom.num_experts);
    const std::int64_t inter = geom.moe_intermediate_size;

    if (!tokens.data || !selected.data || tokens.dtype != DType::kBFloat16 ||
        selected.dtype != DType::kInt32 || tokens.shape.size() != 2 || tokens.shape[0] < 1 ||
        tokens.shape[1] != geom.hidden_size ||
        selected.shape != std::vector<std::int64_t>{tokens.shape[0], geom.num_experts_per_tok})
        throw std::invalid_argument("Invalid Qwen4-MoE expert routing tensors");

    const auto count = static_cast<std::size_t>(tokens.shape[0]);
    if (count > std::vector<std::uint16_t>().max_size() / top_k / hidden)
        throw std::length_error("Qwen4-MoE expert output size overflows");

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
                throw std::invalid_argument("Invalid or duplicate Qwen4-MoE selected expert id");
            seen[static_cast<std::size_t>(id)] = 1;
            groups[static_cast<std::size_t>(id)].push_back(pos);
        }
    }

    const std::size_t gu_bytes =
        static_cast<std::size_t>(2 * inter) * hidden * sizeof(std::uint16_t);
    const std::size_t dn_bytes = hidden * static_cast<std::size_t>(inter) * sizeof(std::uint16_t);
    const std::size_t expected_bytes = 4U + gu_bytes + dn_bytes;

    std::vector<std::uint16_t> result(count * top_k * hidden);
    for (std::int32_t id = 0; id < geom.num_experts; ++id) {
        const auto& group = groups[static_cast<std::size_t>(id)];
        if (group.empty())
            continue;
        auto packed = load(id);
        if (packed.size() != expected_bytes || std::memcmp(packed.data(), "Q4E1", 4) != 0)
            throw std::runtime_error("Invalid Qwen4-MoE BF16 expert section for expert " +
                                     std::to_string(id));

        std::vector<std::uint16_t> gathered(group.size() * hidden);
        for (std::size_t i = 0; i < group.size(); ++i) {
            const std::size_t token_idx = group[i] / top_k;
            std::memcpy(gathered.data() + i * hidden, x + token_idx * hidden,
                        hidden * sizeof(std::uint16_t));
        }

        const auto rows = static_cast<std::int64_t>(group.size());
        TensorMap inputs;
        inputs.emplace("tokens",
                       Tensor{gathered.data(), {rows, geom.hidden_size}, DType::kBFloat16});
        inputs.emplace("gate_up_proj",
                       Tensor{packed.data() + 4U, {2 * inter, geom.hidden_size}, DType::kBFloat16});
        inputs.emplace(
            "down_proj",
            Tensor{packed.data() + 4U + gu_bytes, {geom.hidden_size, inter}, DType::kBFloat16});

        ITrtModule& active = (rows == 1 && decode_module != nullptr) ? *decode_module : module;
        const auto outputs = active.forward(inputs);
        const auto& y = outputs.at("result");
        if (!y.data || y.dtype != DType::kBFloat16 ||
            y.shape != std::vector<std::int64_t>{rows, geom.hidden_size})
            throw std::runtime_error("Invalid Qwen4-MoE expert engine output");
        const auto* out_ptr = static_cast<const std::uint16_t*>(y.data);
        for (std::size_t i = 0; i < group.size(); ++i) {
            std::memcpy(result.data() + group[i] * hidden, out_ptr + i * hidden,
                        hidden * sizeof(std::uint16_t));
        }
    }
    return result;
}

} // namespace trtmc::qwen4_moe

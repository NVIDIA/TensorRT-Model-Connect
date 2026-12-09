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

std::vector<ExpertField> nvfp4_fields(const ExpertGeometry& geom) {
    const std::int64_t hidden = geom.hidden_size, inter = geom.moe_intermediate_size;
    if (geom.dtype != DType::kFloat16 || hidden <= 0 || inter <= 0 || hidden % 64 || inter % 64)
        throw std::invalid_argument("Invalid Qwen4 NVFP4 geometry or compute precision");
    std::vector<ExpertField> fields;
    for (const std::string p : {"gate", "up", "down"}) {
        const auto rows = p == "down" ? hidden : inter;
        const auto width = p == "down" ? inter : hidden;
        fields.push_back({p + "_codes", DType::kInt32, {rows, width / 8}});
        fields.push_back({p + "_blocks", DType::kInt32, {rows, width / 64}});
        fields.push_back({p + "_weight_scale", DType::kFloat32, {1}});
        fields.push_back({p + "_input_scale", DType::kFloat32, {1}});
        fields.push_back({p + "_limits", DType::kFloat32, {128, 8}});
    }
    return fields;
}

std::vector<std::uint16_t> run_experts(ITrtModule& module, const ExpertGeometry& geom,
                                       const Tensor& tokens, const Tensor& selected,
                                       const std::function<std::vector<char>(std::int32_t)>& load) {
    if (geom.hidden_size <= 0 || geom.moe_intermediate_size <= 0 || geom.num_experts <= 0 ||
        geom.num_experts_per_tok <= 0 || geom.num_experts_per_tok > geom.num_experts)
        throw std::invalid_argument("Invalid Qwen4-MoE expert geometry");

    const auto hidden = static_cast<std::size_t>(geom.hidden_size);
    const auto top_k = static_cast<std::size_t>(geom.num_experts_per_tok);
    const auto n_experts = static_cast<std::size_t>(geom.num_experts);
    const std::int64_t inter = geom.moe_intermediate_size;

    if ((geom.dtype != DType::kFloat16 && geom.dtype != DType::kBFloat16) || !tokens.data ||
        !selected.data || tokens.dtype != geom.dtype || selected.dtype != DType::kInt32 ||
        tokens.shape.size() != 2 || tokens.shape[0] < 1 || tokens.shape[1] != geom.hidden_size ||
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
    const auto fields = geom.mixed_nvfp4 ? nvfp4_fields(geom) : std::vector<ExpertField>{};
    const char* magic =
        geom.mixed_nvfp4 ? "Q4N4" : (geom.dtype == DType::kFloat16 ? "Q4EH" : "Q4E1");

    std::vector<std::uint16_t> result(count * top_k * hidden);
    for (std::int32_t id = 0; id < geom.num_experts; ++id) {
        const auto& group = groups[static_cast<std::size_t>(id)];
        if (group.empty())
            continue;
        auto packed = load(id);
        if (packed.size() < 4 || std::memcmp(packed.data(), magic, 4) != 0)
            throw std::runtime_error("Invalid Qwen4-MoE expert section for expert " +
                                     std::to_string(id));

        std::vector<std::uint16_t> gathered(group.size() * hidden);
        for (std::size_t i = 0; i < group.size(); ++i) {
            const std::size_t token_idx = group[i] / top_k;
            std::memcpy(gathered.data() + i * hidden, x + token_idx * hidden,
                        hidden * sizeof(std::uint16_t));
        }

        const auto rows = static_cast<std::int64_t>(group.size());
        TensorMap inputs;
        inputs.emplace("tokens", Tensor{gathered.data(), {rows, geom.hidden_size}, geom.dtype});
        if (geom.mixed_nvfp4) {
            std::size_t offset = 4;
            for (const auto& field : fields) {
                std::size_t bytes = 4; // int32 packed words and float32 parameters
                for (auto dim : field.shape) {
                    if (static_cast<std::size_t>(dim) > (packed.size() - offset) / bytes)
                        throw std::runtime_error("Truncated Qwen4 NVFP4 expert section");
                    bytes *= static_cast<std::size_t>(dim);
                }
                inputs.emplace(field.name,
                               Tensor{packed.data() + offset, field.shape, field.dtype});
                offset += bytes;
            }
            if (offset != packed.size())
                throw std::runtime_error("Trailing bytes in Qwen4 NVFP4 expert section");
        } else {
            if (packed.size() != 4U + gu_bytes + dn_bytes)
                throw std::runtime_error("Invalid Qwen4 floating expert section size");
            inputs.emplace("gate_up_proj",
                           Tensor{packed.data() + 4U, {2 * inter, geom.hidden_size}, geom.dtype});
            inputs.emplace(
                "down_proj",
                Tensor{packed.data() + 4U + gu_bytes, {geom.hidden_size, inter}, geom.dtype});
        }

        const auto outputs = module.forward(inputs);
        const auto& y = outputs.at("result");
        if (!y.data || y.dtype != geom.dtype ||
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

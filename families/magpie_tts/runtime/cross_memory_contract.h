/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/magpie_tts/runtime/tensor_names.h"
#include "trtmc/runtime/tensor.h"

#include <algorithm>
#include <stdexcept>

namespace trtmc {
inline DType magpie_named_dtype(const std::vector<TensorInfo>& tensors, const std::string& name,
                                bool input, const std::vector<std::int64_t>& shape) {
    const auto found = std::find_if(tensors.begin(), tensors.end(),
                                    [&](const auto& tensor) { return tensor.name == name; });
    if (found == tensors.end() || found->is_input != input || found->shape != shape)
        throw std::runtime_error("Magpie cross-attention binding has invalid role or geometry: " +
                                 name);
    return found->dtype;
}
inline void validate_magpie_cross_inputs(const std::vector<TensorInfo>& inputs,
                                         const std::vector<TensorInfo>* projected_outputs,
                                         const std::vector<std::int64_t>& shape, int layers) {
    for (int layer = 0; layer < layers; ++layer) {
        for (const auto* stem : {"cross_k", "cross_v"}) {
            const auto name = magpie_layer_tensor_name(stem, layer);
            const auto dtype = projected_outputs
                                   ? magpie_named_dtype(*projected_outputs, name, false, shape)
                                   : DType::kFloat32;
            if ((dtype != DType::kFloat32 && dtype != DType::kFloat16 &&
                 dtype != DType::kBFloat16) ||
                magpie_named_dtype(inputs, name, true, shape) != dtype)
                throw std::runtime_error(
                    "Magpie cross-attention binding has invalid element type: " + name);
        }
    }
}
} // namespace trtmc

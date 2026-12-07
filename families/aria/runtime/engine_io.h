/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::aria {

struct ExpectedTensor {
    std::string name;
    bool is_input{true};
    DType dtype{DType::kFloat32};
    std::vector<int64_t> shape;
};

inline void require_engine_io(const ITrtModule& module, const std::vector<ExpectedTensor>& expected,
                              const char* engine_label) {
    std::unordered_set<std::string> expected_inputs;
    std::unordered_set<std::string> expected_outputs;
    for (const auto& item : expected) {
        if (item.is_input)
            expected_inputs.insert(item.name);
        else
            expected_outputs.insert(item.name);
        const bool exists =
            item.is_input ? module.has_input(item.name) : module.has_output(item.name);
        if (!exists || module.tensor_dtype(item.name) != item.dtype ||
            module.tensor_shape(item.name) != item.shape) {
            throw std::runtime_error(std::string("Aria ") + engine_label +
                                     " engine tensor disagrees with runtime.json: " + item.name);
        }
    }
    const auto actual_inputs = module.input_info();
    const auto actual_outputs = module.output_info();
    if (actual_inputs.size() != expected_inputs.size() ||
        actual_outputs.size() != expected_outputs.size()) {
        throw std::runtime_error(std::string("Aria ") + engine_label +
                                 " engine has unexpected input/output tensor count");
    }
    for (const auto& info : actual_inputs) {
        if (!expected_inputs.count(info.name))
            throw std::runtime_error(std::string("Aria ") + engine_label +
                                     " engine has unexpected input tensor: " + info.name);
    }
    for (const auto& info : actual_outputs) {
        if (!expected_outputs.count(info.name))
            throw std::runtime_error(std::string("Aria ") + engine_label +
                                     " engine has unexpected output tensor: " + info.name);
    }
}

} // namespace trtmc::aria

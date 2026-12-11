/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>
#include <stdexcept>
#include <string>

namespace trtmc::deepseek_vl_hybrid {

template <typename Module, typename Inputs>
auto submit(std::unique_ptr<Module>& module, const Inputs& inputs) {
    try {
        return module->forward(inputs);
    } catch (...) {
        // A failed submit can leave queued copies that still reference the caller's inputs.
        try {
            module->sync();
        } catch (...) {
            // Retire the failed context and preserve the original submission exception.
        }
        module.reset();
        try {
            throw;
        } catch (const std::invalid_argument& error) {
            // Shape errors raised by the backend may follow a partial submission.
            throw std::runtime_error(
                std::string("DeepSeek-VL Hybrid TensorRT submission failed; reload the model: ") +
                error.what());
        }
    }
}

} // namespace trtmc::deepseek_vl_hybrid

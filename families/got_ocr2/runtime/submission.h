/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>

namespace trtmc::got_ocr2 {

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
        throw;
    }
}

} // namespace trtmc::got_ocr2

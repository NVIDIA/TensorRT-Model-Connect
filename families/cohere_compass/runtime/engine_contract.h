/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/tensor.h"

#include <stdexcept>

namespace trtmc::cohere_compass {

using Shape = std::vector<std::int64_t>;

struct Binding {
    std::string name;
    DType dtype;
    Shape minimum, maximum;
};

inline void require_binding(const Binding& binding, DType actual_type, const Shape& minimum,
                            const Shape& maximum) {
    if (binding.dtype != actual_type || minimum != binding.minimum || maximum != binding.maximum)
        throw std::invalid_argument("Cohere Compass engine binding mismatch: " + binding.name);
}

} // namespace trtmc::cohere_compass

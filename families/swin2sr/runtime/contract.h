/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/swin2sr/runtime/image.h"
#include "trtmc/runtime/tensor.h"

#include <string_view>
#include <vector>

namespace trtmc::swin2sr {

Geometry parse_geometry(std::string_view text);
void validate_bindings(const std::vector<TensorInfo>& inputs,
                       const std::vector<TensorInfo>& outputs, Geometry geometry);

} // namespace trtmc::swin2sr

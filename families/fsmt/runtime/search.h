/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace trtmc::fsmt {

using NextLogits = std::function<Span<const float>(const std::vector<std::int32_t>&)>;

std::vector<std::int32_t> translate(std::size_t beams, std::size_t steps, std::size_t vocab,
                                    const NextLogits& logits);

} // namespace trtmc::fsmt

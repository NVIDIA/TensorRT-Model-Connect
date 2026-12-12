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

namespace trtmc::prophetnet {

using Tokens = std::vector<std::int32_t>;
using NextLogits = std::function<Span<const float>(const Tokens&)>;

// ProphetNet's default policy uses four beams, early stopping, a length
// penalty of two, and blocks repeated trigrams.
Tokens generate(std::int32_t start, std::int32_t eos, std::size_t steps, std::size_t vocab,
                std::size_t beams, const NextLogits& forward);

} // namespace trtmc::prophetnet

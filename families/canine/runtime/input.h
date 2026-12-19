/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace trtmc::canine {

inline constexpr std::size_t kDownsamplingRate = 4;
inline constexpr std::size_t kMaxLength = 2048;
inline constexpr std::int32_t kHiddenWidth = 768;

std::vector<std::int32_t> encode_text(std::string_view text, std::size_t capacity);

struct EngineInput {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> mask;
    std::vector<std::int32_t> molecules;
};

EngineInput prepare_input(const std::vector<std::int32_t>& ids, std::size_t capacity);

} // namespace trtmc::canine

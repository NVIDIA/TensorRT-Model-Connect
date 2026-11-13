/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc::exaone4 {

struct DecodedPlan {
    std::unique_ptr<char[]> data;
    std::size_t size;
};

DecodedPlan decode_plan(const std::vector<char>& encoded, std::uint64_t expected_size);

} // namespace trtmc::exaone4

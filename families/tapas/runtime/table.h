/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::tapas {

struct Limits {
    std::int64_t sequence_length;
    std::int64_t num_rows;
    std::int64_t num_columns;
    std::int64_t vocab_size;
};

struct SpecialTokens {
    std::int32_t cls;
    std::int32_t sep;
    std::int32_t empty;
};

struct Features {
    std::vector<std::string> columns;
    std::vector<std::vector<std::string>> rows;
    std::vector<std::int32_t> input_ids;
    std::vector<std::int32_t> position_ids;
    std::array<std::vector<std::int32_t>, 7> types;
    std::vector<float> attention_bias;
    std::size_t active = 0;
};

using Encode = std::function<std::vector<std::int32_t>(const std::string&)>;

Features prepare(std::string_view question, std::string_view context, Limits limits,
                 SpecialTokens specials, const Encode& encode);

std::string answer(const Features& features, const std::vector<float>& cell_scores,
                   const std::vector<float>& column_scores,
                   const std::array<float, 4>& aggregation);

} // namespace trtmc::tapas

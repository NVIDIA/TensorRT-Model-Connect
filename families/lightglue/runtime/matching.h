/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace trtmc::lightglue {
inline void normalize(std::span<float> values) {
    double square_sum = 0;
    for (const float value : values) {
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite SuperPoint descriptor");
        square_sum += static_cast<double>(value) * value;
    }
    const double divisor = std::max(std::sqrt(square_sum), static_cast<double>(1e-12F));
    for (auto& value : values)
        value = static_cast<float>(value / divisor);
}

struct Match {
    std::size_t row;
    std::size_t column;
    float score;
};

inline std::vector<Match> mutual_matches(std::span<const float> scores, std::size_t rows,
                                         std::size_t columns, float threshold) {
    if (rows == 0 || columns == 0 || scores.size() % rows != 0 || scores.size() / rows != columns)
        throw std::runtime_error("Invalid LightGlue assignment dimensions");
    std::vector<std::size_t> row_best(rows, 0), column_best(columns, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            const float score = scores[row * columns + column];
            if (!std::isfinite(score) || score < 0 || score > 1)
                throw std::runtime_error("Invalid LightGlue assignment score");
            if (score > scores[row * columns + row_best[row]])
                row_best[row] = column;
            if (score > scores[column_best[column] * columns + column])
                column_best[column] = row;
        }
    }
    std::vector<Match> result;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto column = row_best[row];
        const auto score = scores[row * columns + column];
        if (column_best[column] == row && score > threshold)
            result.push_back({row, column, score});
    }
    return result;
}
} // namespace trtmc::lightglue

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::speech_to_text {

inline constexpr int kBeamWidth = 5;
inline constexpr int kVocabulary = 10000;
inline constexpr std::int32_t kEos = 2;

struct Candidate {
    double score;
    std::size_t parent;
    std::int32_t token;
};

std::vector<Candidate> score_continuations(const std::vector<std::vector<float>>& logits,
                                           const std::vector<double>& accumulated, int beam_width);
std::string decode_tokens(const std::vector<std::int32_t>& tokens,
                          const std::vector<std::string>& pieces);

} // namespace trtmc::speech_to_text

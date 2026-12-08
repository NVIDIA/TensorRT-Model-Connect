/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "decoding.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace trtmc::speech_to_text {

std::vector<Candidate> score_continuations(const std::vector<std::vector<float>>& logits,
                                           const std::vector<double>& accumulated, int beam_width) {
    std::vector<Candidate> candidates;
    for (std::size_t parent = 0; parent < logits.size(); ++parent) {
        const auto& row = logits[parent];
        if (row.size() != kVocabulary ||
            !std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Speech2Text received invalid decoder logits");

        const auto max_logit = static_cast<double>(*std::max_element(row.begin(), row.end()));
        double sum = 0.0;
        for (const auto value : row)
            sum += std::exp(static_cast<double>(value) - max_logit);
        const auto correction = std::log(sum);
        for (int token = 0; token < kVocabulary; ++token) {
            const auto log_probability = (static_cast<double>(row[token]) - max_logit) - correction;
            candidates.push_back({accumulated[parent] + log_probability, parent, token});
        }
    }
    const auto selected = std::min(candidates.size(), static_cast<std::size_t>(2 * beam_width));
    std::partial_sort(candidates.begin(), candidates.begin() + selected, candidates.end(),
                      [](const Candidate& a, const Candidate& b) {
                          if (a.score != b.score)
                              return a.score > b.score;
                          if (a.parent != b.parent)
                              return a.parent < b.parent;
                          return a.token < b.token;
                      });
    candidates.resize(selected);
    return candidates;
}

std::string decode_tokens(const std::vector<std::int32_t>& tokens,
                          const std::vector<std::string>& pieces) {
    std::string text;
    constexpr std::string_view boundary = "▁";
    for (const auto id : tokens) {
        if (id < 0 || static_cast<std::size_t>(id) >= pieces.size())
            throw std::runtime_error("Speech2Text cannot decode a token outside its vocabulary");
        if (id < 4)
            continue;
        std::string_view suffix = pieces[id];
        while (!suffix.empty()) {
            const auto cursor = suffix.find(boundary);
            text.append(suffix.substr(0, cursor));
            if (cursor == std::string_view::npos)
                break;
            if (!text.empty())
                text.push_back(' ');
            suffix.remove_prefix(cursor + boundary.size());
        }
    }
    while (!text.empty() && text.back() == ' ')
        text.pop_back();
    return text;
}

} // namespace trtmc::speech_to_text

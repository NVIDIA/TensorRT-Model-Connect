/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "prompt_guard.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace trtmc::cosmos2_5 {
namespace {

constexpr std::size_t kContext = 1024;
constexpr std::size_t kVocabulary = 151936;
constexpr std::int32_t kPad = 151643;
constexpr std::int32_t kEnd = 151645;
constexpr std::size_t kMaxNew = 128;

std::string_view first_line(std::string_view response) {
    const auto first = response.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return {};
    }
    response.remove_prefix(first);
    auto line = response.substr(0, response.find_first_of("\r\n"));
    const auto last = line.find_last_not_of(" \t");
    return line.substr(0, last + 1);
}

} // namespace

void require_safe_label(std::string_view response) {
    const auto assessment = first_line(response);
    if (assessment == "Safety: Unsafe") {
        throw std::invalid_argument("Cosmos Transfer2.5 safety checker rejected the prompt");
    }
    if (assessment != "Safety: Safe" && assessment != "Safety: Controversial") {
        throw std::runtime_error("Cosmos Transfer2.5 safety checker returned no valid assessment");
    }
}

void check_guard_prompt(ITrtModule& module, const Tokenizer& tokenizer, std::string_view prefix,
                        std::string_view suffix, std::string_view prompt) {
    if (prompt.empty() || prompt.size() > 65536 || prompt.find("<|im_start|>") != prompt.npos ||
        prompt.find("<|im_end|>") != prompt.npos || prompt.find("<|endoftext|>") != prompt.npos) {
        throw std::invalid_argument("Cosmos Transfer2.5 safety checker received an invalid prompt");
    }
    std::string framed(prefix);
    framed.append(prompt);
    framed.append(suffix);
    const auto ids = tokenizer.encode_text(framed, kContext);
    if (ids.empty() || ids.size() > kContext - kMaxNew) {
        throw std::invalid_argument("Cosmos Transfer2.5 prompt exceeds the safety checker context");
    }
    std::array<std::int32_t, kContext> window;
    window.fill(kPad);
    std::ranges::copy(ids, window.begin());
    auto last = static_cast<std::int32_t>(ids.size() - 1);

    std::string response;
    for (std::size_t token = 0; token < kMaxNew; ++token) {
        const auto outputs = module.forward({
            {"input_ids", {window.data(), {kContext}, DType::kInt32}},
            {"last_position", {&last, {1}, DType::kInt32}},
        });
        const auto logits = outputs.find("logits");
        if (logits == outputs.end() || logits->second.dtype != DType::kFloat32 ||
            logits->second.shape != std::vector<std::int64_t>{1, kVocabulary} ||
            logits->second.data == nullptr) {
            throw std::runtime_error("Cosmos Transfer2.5 safety checker returned invalid logits");
        }
        const auto* scores = static_cast<const float*>(logits->second.data);
        if (std::any_of(scores, scores + kVocabulary,
                        [](float score) { return !std::isfinite(score); })) {
            throw std::runtime_error(
                "Cosmos Transfer2.5 safety checker returned non-finite logits");
        }
        const auto selected =
            static_cast<std::int32_t>(std::max_element(scores, scores + kVocabulary) - scores);
        if (selected == kEnd || selected == kPad) {
            break;
        }
        response += tokenizer.decode_token(selected);
        if (const auto first = response.find_first_not_of(" \t\r\n");
            first != response.npos && response.find_first_of("\r\n", first) != response.npos) {
            require_safe_label(response);
            return;
        }
        window.at(++last) = selected;
    }
    require_safe_label(response);
}

} // namespace trtmc::cosmos2_5

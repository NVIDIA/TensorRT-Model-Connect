/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/clef/runtime/tokenizer.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::clef {
using Json = nlohmann::ordered_json;
using Span = std::pair<std::int32_t, std::int32_t>;

inline constexpr std::size_t kMaxRecordBytes = 4 * 1024 * 1024;

inline void validate_record_bytes(const std::string& document) {
    if (document.empty() || document.size() > kMaxRecordBytes)
        throw std::invalid_argument("Clef requires a decision record of at most 4 MiB");
    if (document.find('\0') != std::string::npos)
        throw std::invalid_argument("Clef decision record contains a raw NUL byte");
}

inline bool validate_record_depth(int depth, Json::parse_event_t event, Json&) {
    if (depth >= 64 &&
        (event == Json::parse_event_t::object_start || event == Json::parse_event_t::array_start))
        throw std::invalid_argument("Clef decision record exceeds 64 nesting levels");
    return true;
}

struct Question {
    std::string id;
    std::int32_t type;
    Span span;
    std::vector<Span> option_spans;
    std::vector<std::string> option_ids;
};

struct Record {
    std::vector<std::int32_t> input_ids;
    std::vector<Question> questions;
};

Record encode_record(const ITokenizer& tokenizer, const Json& document,
                     std::int32_t max_length = 16384, std::int32_t max_state_tokens = -1,
                     const std::vector<std::int32_t>& media_ids = {});
Json systemone_answer(const Json& question, const std::vector<std::string>& option_ids,
                      const std::vector<float>& probabilities);
} // namespace trtmc::clef

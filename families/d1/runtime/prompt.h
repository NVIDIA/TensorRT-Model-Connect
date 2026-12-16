/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/d1/runtime/tokenizer.h"

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace trtmc::d1 {
using Json = nlohmann::ordered_json;

enum class Kind { Noul, Choice, Score };

struct Question {
    std::string name;
    Kind kind{Kind::Choice};
    std::string instructions;
    // Choice: option names and descriptions; score: level texts, lowest first.
    std::vector<std::string> labels;
    std::vector<std::optional<std::string>> descriptions;
    // Noul: the "Yes:" / "No:" definitions, printed when the criteria object is non-empty.
    bool defined{false};
    std::optional<std::string> yes, no;
};

struct Record {
    Json state; // null: the images are the whole state
    std::vector<Question> questions;
};

inline constexpr int kMaxQuestions = 64;
inline constexpr int kMaxOptions = 128;
inline constexpr int kMaxJsonDepth = 64;
inline constexpr std::size_t kMaxJsonObjectKeys = 4096;
inline constexpr std::size_t kMaxDocumentBytes = std::size_t{32} << 20;
inline constexpr std::size_t kMaxRenderedStateBytes = std::size_t{8} << 20;

// Refuses JSON text whose parsed value would differ from what Python reads or trigger quadratic
// ordered_json insertion: a repeated key, an integer beyond 64 bits, a raw NUL byte, excessive
// nesting, or more than `max_object_keys` keys in one object (0 disables the per-object key cap).
void check_json(std::string_view text, const char* what = "decision record",
                std::size_t max_object_keys = kMaxJsonObjectKeys);

// Parse and validate a decision record: {"state": <any JSON value>, "questions": {name: question}}.
// Duplicate keys, integers outside 64 bits and unknown fields are refused.
Record parse_record(std::string_view document);

// Python's json.dumps(value, ensure_ascii=False, indent=2), bounded to `max_bytes`.
std::string python_json(const Json& value, std::size_t max_bytes = kMaxRenderedStateBytes);

// Everything before the question, shared by every question of a record; `images` is the markup of
// the record's images ("<image>" each) at the head of the user turn.
std::string prefix_text(const Json& state, const std::string& images,
                        std::size_t max_bytes = kMaxRenderedStateBytes);
// One question block, the end of the user turn and the assistant header, up to the answer slot.
std::string suffix_text(const Tokenizer& tokenizer, const Question& question,
                        std::size_t max_bytes = kMaxRenderedStateBytes);

// The single-token readout of each option: one group of token ids per option, max-pooled.
std::vector<std::vector<std::int32_t>> readout_groups(const Tokenizer& tokenizer,
                                                      const Question& question);
// The option names the Task reports: "yes"/"no", the choice names, or "0".."n-1".
std::vector<std::string> option_ids(const Question& question);
// The typed answer for one question from its option probabilities.
Json answer(const Question& question, const std::vector<double>& probabilities);

} // namespace trtmc::d1

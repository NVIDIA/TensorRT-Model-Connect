/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ibert/runtime/config.h"

#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::ibert {
namespace {

constexpr std::size_t kMaxConfigBytes = 64 * 1024;
constexpr std::int64_t kMaxVocabSize = 1'000'000;
constexpr std::int64_t kMaxPositionEmbeddings = 65'536;

struct DuplicateKeyDetector : nlohmann::json_sax<nlohmann::json> {
    std::vector<std::unordered_set<std::string>> stack;
    bool duplicate = false;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        stack.emplace_back();
        return true;
    }
    bool end_object() override {
        if (!stack.empty()) {
            stack.pop_back();
        }
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool key(string_t& val) override {
        if (!stack.empty() && !stack.back().insert(val).second) {
            duplicate = true;
            return false;
        }
        return true;
    }
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override {
        return false;
    }
};

void reject_duplicate_keys(std::string_view json_text) {
    DuplicateKeyDetector detector;
    const bool ok = nlohmann::json::sax_parse(json_text.begin(), json_text.end(), &detector);
    if (detector.duplicate) {
        throw std::invalid_argument("I-BERT runtime.json contains a duplicate key");
    }
    if (!ok) {
        throw std::invalid_argument("I-BERT runtime.json is not valid JSON");
    }
}

std::int32_t require_uint_range(const nlohmann::json& obj, const char* key, std::int64_t min_val,
                                std::int64_t max_val) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_unsigned()) {
        throw std::invalid_argument(std::string("I-BERT runtime.json field '") + key +
                                    "' must be an unsigned integer");
    }
    const auto raw = it->get<std::uint64_t>();
    if (raw < static_cast<std::uint64_t>(min_val) || raw > static_cast<std::uint64_t>(max_val)) {
        throw std::invalid_argument(std::string("I-BERT runtime.json field '") + key +
                                    "' is out of range");
    }
    return static_cast<std::int32_t>(raw);
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view json_text) {
    if (json_text.empty() || json_text.size() > kMaxConfigBytes) {
        throw std::invalid_argument("I-BERT runtime.json has an invalid size");
    }
    reject_duplicate_keys(json_text);
    const auto doc = nlohmann::json::parse(json_text);
    if (!doc.is_object()) {
        throw std::invalid_argument("I-BERT runtime.json must be a JSON object");
    }
    if (doc.size() != 8) {
        throw std::invalid_argument("I-BERT runtime.json must contain exactly 8 fields");
    }

    RuntimeConfig cfg;
    cfg.vocab_size = require_uint_range(doc, "vocab_size", 1, kMaxVocabSize);
    cfg.max_position_embeddings =
        require_uint_range(doc, "max_position_embeddings", 3, kMaxPositionEmbeddings);
    cfg.pad_token_id = require_uint_range(doc, "pad_token_id", 0, cfg.vocab_size - 1);
    cfg.bos_token_id = require_uint_range(doc, "bos_token_id", 0, cfg.vocab_size - 1);
    cfg.eos_token_id = require_uint_range(doc, "eos_token_id", 0, cfg.vocab_size - 1);
    cfg.mask_token_id = require_uint_range(doc, "mask_token_id", 0, cfg.vocab_size - 1);

    const std::int64_t max_usable = static_cast<std::int64_t>(cfg.max_position_embeddings) -
                                    static_cast<std::int64_t>(cfg.pad_token_id) - 1;
    if (max_usable < 2) {
        throw std::invalid_argument("I-BERT runtime.json usable position capacity must be >= 2");
    }
    cfg.sequence_length = require_uint_range(doc, "sequence_length", 2, max_usable);

    const auto vocab_id_it = doc.find("vocabulary_id");
    if (vocab_id_it == doc.end() || !vocab_id_it->is_string() ||
        vocab_id_it->get_ref<const std::string&>().empty()) {
        throw std::invalid_argument(
            "I-BERT runtime.json field 'vocabulary_id' must be a non-empty string");
    }
    cfg.vocabulary_id = vocab_id_it->get<std::string>();
    return cfg;
}

} // namespace trtmc::ibert

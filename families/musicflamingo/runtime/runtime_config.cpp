/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/musicflamingo/runtime/runtime_config.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace trtmc::musicflamingo {
namespace {

// Generous bounds that keep every size product of the runtime within 64 bits.
constexpr std::int64_t kMaxWidth = 32768;
constexpr std::int64_t kMaxLayers = 128;

[[noreturn]] void invalid(const std::string& what) {
    throw std::invalid_argument("musicflamingo runtime.json: " + what);
}

nlohmann::json parse_without_repeated_keys(const std::vector<char>& data) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        invalid("JSON contains a raw NUL byte");
    std::vector<std::unordered_set<std::string>> keys;
    bool repeated = false;
    auto document =
        nlohmann::json::parse(data.begin(), data.end(),
                              [&](int, nlohmann::json::parse_event_t event, nlohmann::json& value) {
                                  if (event == nlohmann::json::parse_event_t::object_start)
                                      keys.emplace_back();
                                  else if (event == nlohmann::json::parse_event_t::object_end)
                                      keys.pop_back();
                                  else if (event == nlohmann::json::parse_event_t::key &&
                                           !keys.back().insert(value.get<std::string>()).second)
                                      repeated = true;
                                  return true;
                              });
    if (repeated)
        invalid("an object repeats a key");
    if (!document.is_object())
        invalid("the document must be an object");
    return document;
}

// A JSON integer in [low, high]; fractions, booleans, null and out-of-range values are refused
// before any conversion.
std::int64_t integer(const nlohmann::json& value, const std::string& name, std::int64_t low,
                     std::int64_t high) {
    if (!value.is_number_integer())
        invalid(name + " must be an integer");
    std::int64_t number = 0;
    if (value.is_number_unsigned()) {
        const auto unsigned_number = value.get<std::uint64_t>();
        if (unsigned_number > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            invalid(name + " is out of range");
        number = static_cast<std::int64_t>(unsigned_number);
    } else {
        number = value.get<std::int64_t>();
    }
    if (number < low || number > high)
        invalid(name + " must lie in [" + std::to_string(low) + ", " + std::to_string(high) +
                "], got " + std::to_string(number));
    return number;
}

std::int64_t field(const nlohmann::json& json, const char* name, std::int64_t low,
                   std::int64_t high) {
    if (!json.contains(name))
        invalid(std::string(name) + " is missing");
    return integer(json.at(name), name, low, high);
}

std::vector<std::int32_t> token_ids(const nlohmann::json& value, const std::string& name,
                                    std::int64_t vocab_size, std::int32_t placeholder) {
    if (!value.is_array() || value.empty() || value.size() > 16)
        invalid(name + " must be a nonempty array of token ids");
    std::vector<std::int32_t> ids;
    ids.reserve(value.size());
    for (const auto& item : value) {
        const auto id = static_cast<std::int32_t>(integer(item, name, 0, vocab_size - 1));
        if (id == placeholder || std::find(ids.begin(), ids.end(), id) != ids.end())
            invalid(name + " holds a duplicate ID or the audio placeholder token");
        ids.push_back(id);
    }
    return ids;
}

} // namespace

RuntimeConfig parse_runtime_config(const std::vector<char>& data) {
    const auto json = parse_without_repeated_keys(data);
    field(json, "version", 1, 1);
    RuntimeConfig config;
    if (json.at("precision") != "bf16")
        invalid("unsupported precision");

    auto& frontend = config.frontend;
    frontend.sample_rate = static_cast<std::int32_t>(field(json, "sample_rate", 16000, 16000));
    frontend.chunk_samples = field(json, "chunk_samples", 480000, 480000);
    frontend.n_fft = static_cast<std::int32_t>(field(json, "n_fft", 400, 400));
    frontend.hop_length = static_cast<std::int32_t>(field(json, "hop_length", 160, 160));
    frontend.num_mel_bins = static_cast<std::int32_t>(field(json, "num_mel_bins", 128, 128));
    frontend.mel_frames_per_chunk =
        static_cast<std::int32_t>(field(json, "mel_frames_per_chunk", 3000, 3000));

    config.vocab_size = field(json, "vocab_size", 1, kMaxWidth * 8);
    config.hidden_size = field(json, "hidden_size", 1, kMaxWidth);
    config.num_hidden_layers = field(json, "num_hidden_layers", 1, kMaxLayers);
    config.kv_width = field(json, "kv_width", 1, kMaxWidth);
    config.capacity = field(json, "max_cache_length", 1, 32768);
    config.prefill_rows = field(json, "prefill_max_rows", 1, config.capacity);
    config.audio_token_id =
        static_cast<std::int32_t>(field(json, "audio_token_id", 0, config.vocab_size - 1));
    config.audio_bos_token_id =
        static_cast<std::int32_t>(field(json, "audio_bos_token_id", 0, config.vocab_size - 1));
    config.audio_eos_token_id =
        static_cast<std::int32_t>(field(json, "audio_eos_token_id", 0, config.vocab_size - 1));
    if (config.audio_token_id == config.audio_bos_token_id ||
        config.audio_token_id == config.audio_eos_token_id ||
        config.audio_bos_token_id == config.audio_eos_token_id)
        invalid("audio tokens must be distinct");
    const auto& message = json.at("system_message");
    if (!message.is_string())
        invalid("system_message must be a string");
    config.system_message = message.get<std::string>();
    if (config.system_message.empty() || config.system_message.size() > 4096 ||
        config.system_message.find_first_of("<>{}") != std::string::npos)
        invalid("system_message must be a bounded static message");
    config.audio_tokens = field(json, "audio_tokens_per_chunk", 750, 750);
    config.eos_token_ids = token_ids(json.at("eos_token_ids"), "eos_token_ids", config.vocab_size,
                                     config.audio_token_id);
    return config;
}

} // namespace trtmc::musicflamingo

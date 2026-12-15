/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lasr/runtime/ctc.h"

#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>

namespace trtmc::lasr {
namespace {

using Json = nlohmann::json;

constexpr std::int64_t kSampleLimit = 16000LL * 600LL; // 600 s at 16 kHz, matching builder cap
constexpr std::int32_t kExpectedSampleRate = 16000;
constexpr std::int32_t kMaxWinLength = 8192;
constexpr std::int32_t kMaxSubKernel = 64;
constexpr std::int32_t kMaxSubStride = 16;
constexpr std::int32_t kMaxVocabSize = 1 << 20;

[[noreturn]] void invalid(const std::string& what, const std::string& message) {
    throw std::runtime_error("lasr " + what + " " + message);
}

Json parse_unique_keys(std::string_view text, const std::string& what) {
    if (text.find('\0') != std::string_view::npos)
        invalid(what, "contains an embedded NUL byte");
    std::vector<std::set<std::string>> keys;
    try {
        return Json::parse(text.begin(), text.end(),
                           [&keys, &what](int, Json::parse_event_t event, Json& parsed) {
                               if (event == Json::parse_event_t::object_start) {
                                   keys.emplace_back();
                               } else if (event == Json::parse_event_t::object_end) {
                                   keys.pop_back();
                               } else if (event == Json::parse_event_t::key &&
                                          !keys.back().insert(parsed.get<std::string>()).second) {
                                   invalid(what, "repeats the key " + parsed.get<std::string>());
                               }
                               return true;
                           });
    } catch (const Json::exception& error) {
        invalid(what, std::string("is not valid JSON: ") + error.what());
    }
}

void require_keys(const Json& json, const std::set<std::string>& expected,
                  const std::string& what) {
    if (!json.is_object())
        invalid(what, "must hold one JSON object");
    std::set<std::string> present;
    for (const auto& item : json.items())
        present.insert(item.key());
    if (present != expected)
        invalid(what, "does not hold exactly the keys this runtime reads");
}

std::int64_t integer(const Json& json, const char* key, std::int64_t low, std::int64_t high,
                     const std::string& what) {
    const auto& value = json.at(key);
    std::int64_t number = 0;
    if (value.is_number_unsigned()) {
        const auto raw = value.get<std::uint64_t>();
        if (raw > static_cast<std::uint64_t>(high))
            invalid(what, std::string(key) + " is out of range");
        number = static_cast<std::int64_t>(raw);
    } else if (value.is_number_integer()) {
        number = value.get<std::int64_t>();
    } else {
        invalid(what, std::string(key) + " must be a JSON integer");
    }
    if (number < low || number > high)
        invalid(what, std::string(key) + " is out of range");
    return number;
}

std::int32_t int32(const Json& json, const char* key, std::int32_t low, std::int32_t high,
                   const std::string& what) {
    return static_cast<std::int32_t>(integer(json, key, low, high, what));
}

} // namespace

Geometry Geometry::from_json(std::string_view text) {
    const std::string what = "runtime.json";
    const auto json = parse_unique_keys(text, what);
    require_keys(json,
                 {"precision", "sample_rate", "win_length", "hop_length",
                  "subsampling_conv_kernel_size", "subsampling_conv_stride", "min_samples",
                  "max_samples", "vocab_size"},
                 what);
    Geometry geometry;
    const auto& precision = json.at("precision");
    if (!precision.is_string() || (precision != "bf16" && precision != "fp32"))
        invalid(what, "states a precision other than bf16 or fp32");
    geometry.bf16 = precision == "bf16";
    geometry.sample_rate =
        int32(json, "sample_rate", kExpectedSampleRate, kExpectedSampleRate, what);
    geometry.win_length = int32(json, "win_length", 2, kMaxWinLength, what);
    geometry.hop_length =
        int32(json, "hop_length", 1, std::numeric_limits<std::int32_t>::max(), what);
    geometry.subsampling_conv_kernel_size =
        int32(json, "subsampling_conv_kernel_size", 1, kMaxSubKernel, what);
    geometry.subsampling_conv_stride =
        int32(json, "subsampling_conv_stride", 1, kMaxSubStride, what);
    geometry.min_samples = integer(json, "min_samples", 1, kSampleLimit, what);
    geometry.max_samples = integer(json, "max_samples", 1, kSampleLimit, what);
    geometry.vocab_size = int32(json, "vocab_size", 1, kMaxVocabSize, what);
    if (geometry.max_samples < geometry.min_samples)
        invalid(what, "states an empty sample range");
    if (geometry.min_samples < geometry.win_length ||
        geometry.output_frames(geometry.min_samples) < 1)
        invalid(what, "states a shortest clip that yields no CTC frame");
    return geometry;
}

std::int64_t Geometry::mel_frames(std::int64_t samples) const {
    if (samples < win_length)
        return 0;
    return (samples - win_length) / hop_length + 1;
}

std::int64_t Geometry::output_frames(std::int64_t samples) const {
    std::int64_t length = mel_frames(samples);
    for (int layer = 0; layer < 2; ++layer) {
        if (length < subsampling_conv_kernel_size)
            return 0;
        length = (length - subsampling_conv_kernel_size) / subsampling_conv_stride + 1;
    }
    return length;
}

std::vector<float> mix_mono(const float* samples, std::uint64_t values, std::uint32_t channels) {
    if (samples == nullptr || values == 0)
        throw std::invalid_argument("lasr requires float32 PCM input");
    if (channels == 0)
        throw std::invalid_argument("lasr requires at least one audio channel");
    if (values % channels != 0)
        throw std::invalid_argument("lasr input is not a whole number of audio frames");
    const auto frames = values / channels;
    if (frames > static_cast<std::uint64_t>(kSampleLimit))
        throw std::invalid_argument("lasr audio frame count exceeds supported sample limit");
    std::vector<float> mono(static_cast<std::size_t>(frames));
    if (channels == 1) {
        std::memcpy(mono.data(), samples, mono.size() * sizeof(float));
        return mono;
    }
    for (std::uint64_t frame = 0; frame < frames; ++frame) {
        double total = 0.0;
        for (std::uint32_t channel = 0; channel < channels; ++channel)
            total += static_cast<double>(samples[frame * channels + channel]);
        mono[static_cast<std::size_t>(frame)] =
            static_cast<float>(total / static_cast<double>(channels));
    }
    return mono;
}

std::vector<std::int32_t> collapse(const std::int32_t* frame_ids, std::int64_t frames,
                                   std::int32_t blank_id) {
    std::vector<std::int32_t> ids;
    std::int32_t previous = -1;
    for (std::int64_t frame = 0; frame < frames; ++frame) {
        const auto id = frame_ids[frame];
        if (id == previous)
            continue;
        previous = id;
        if (id != blank_id)
            ids.push_back(id);
    }
    return ids;
}

bool valid_utf8(std::string_view bytes) {
    std::size_t i = 0;
    while (i < bytes.size()) {
        const auto lead = static_cast<unsigned char>(bytes[i]);
        std::size_t length = 0;
        unsigned char low = 0x80;
        unsigned char high = 0xBF;
        if (lead < 0x80) {
            length = 1;
        } else if (lead >= 0xC2 && lead <= 0xDF) {
            length = 2;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            length = 3;
            if (lead == 0xE0)
                low = 0xA0;
            else if (lead == 0xED)
                high = 0x9F;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            length = 4;
            if (lead == 0xF0)
                low = 0x90;
            else if (lead == 0xF4)
                high = 0x8F;
        } else {
            return false;
        }
        if (i + length > bytes.size())
            return false;
        for (std::size_t k = 1; k < length; ++k) {
            const auto next = static_cast<unsigned char>(bytes[i + k]);
            const bool first = k == 1;
            if (next < (first ? low : 0x80) || next > (first ? high : 0xBF))
                return false;
        }
        i += length;
    }
    return true;
}

Vocabulary Vocabulary::from_json(std::string_view text, std::int32_t vocab_size) {
    const std::string what = "vocabulary.json";
    if (vocab_size < 1 || vocab_size > kMaxVocabSize)
        invalid(what, "has an invalid vocab_size");
    const auto json = parse_unique_keys(text, what);
    require_keys(json, {"blank_id", "entries"}, what);
    const auto& entries = json.at("entries");
    if (!entries.is_array() || entries.size() != static_cast<std::size_t>(vocab_size))
        invalid(what, "does not hold one entry per id of the CTC head");
    Vocabulary vocabulary;
    vocabulary.blank_id_ =
        static_cast<std::int32_t>(integer(json, "blank_id", 0, vocab_size - 1, what));
    vocabulary.kinds_.reserve(entries.size());
    vocabulary.text_.resize(entries.size());
    for (std::size_t id = 0; id < entries.size(); ++id) {
        const auto& entry = entries[id];
        if (!entry.is_array() || entry.size() != 2 || !entry[0].is_number_unsigned())
            invalid(what, "entry " + std::to_string(id) + " is not [kind, value]");
        const auto kind = entry[0].get<std::uint64_t>();
        const auto& value = entry[1];
        if (kind == 0 && value.is_string() && value.get_ref<const std::string&>().empty()) {
            vocabulary.kinds_.push_back(Kind::kSkip);
        } else if (kind == 1 && value.is_string() &&
                   valid_utf8(value.get_ref<const std::string&>())) {
            vocabulary.kinds_.push_back(Kind::kText);
            vocabulary.text_[id] = value.get<std::string>();
        } else {
            invalid(what, "entry " + std::to_string(id) + " is not a skipped or text entry");
        }
    }
    return vocabulary;
}

std::string Vocabulary::decode(const std::vector<std::int32_t>& ids) const {
    std::string text;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= kinds_.size())
            throw std::out_of_range("lasr cannot decode the id " + std::to_string(id));
        const auto index = static_cast<std::size_t>(id);
        if (kinds_[index] == Kind::kText)
            text += text_[index];
    }
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}

} // namespace trtmc::lasr

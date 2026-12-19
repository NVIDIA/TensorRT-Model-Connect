/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/allegro/runtime/request_config.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <unicode/bytestream.h>
#include <unicode/casemap.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::allegro {
namespace {

int read_dimension(const nlohmann::json& root, const char* key) {
    const auto& value = root.at(key);
    if (!value.is_number_unsigned() || value > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string("Invalid Allegro bundle dimension: ") + key);
    return value.get<int>();
}

void validate_dimension(int value, const char* key, int tile, int stride, int maximum) {
    if (value < tile || value > maximum)
        throw std::invalid_argument(std::string("Invalid Allegro bundle dimension: ") + key);
    if ((value - tile) % stride != 0)
        throw std::invalid_argument(
            std::string("Allegro bundle dimension leaves a partial tile: ") + key);
}

} // namespace

void validate_geometry(const Geometry& geometry) {
    validate_dimension(geometry.frames, "frames", kTileFrames, kStrideFrames, 88);
    validate_dimension(geometry.height, "height", kTileSide, kStrideHeight, 720);
    validate_dimension(geometry.width, "width", kTileSide, kStrideWidth, 1280);
    if (geometry.height % 16 != 0 || geometry.width % 16 != 0)
        throw std::invalid_argument("Allegro tiles must cover full transformer patches");
}

Geometry parse_runtime_config(std::string_view json) {
    if (json.size() > 4096 || json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("Invalid Allegro runtime.json");
    std::set<std::string> keys;
    const auto load_key = [&](int depth, nlohmann::json::parse_event_t type,
                              nlohmann::json& value) {
        if (type == nlohmann::json::parse_event_t::key &&
            (depth != 1 || !keys.insert(value.get<std::string>()).second))
            throw std::invalid_argument("Unexpected nested or duplicate Allegro runtime key");
        return true;
    };
    const auto root = nlohmann::json::parse(json.begin(), json.end(), load_key);
    if (!root.is_object() || root.size() != 3)
        throw std::invalid_argument("Invalid Allegro runtime geometry");
    const Geometry geometry{
        read_dimension(root, "frames"),
        read_dimension(root, "height"),
        read_dimension(root, "width"),
    };
    validate_geometry(geometry);
    return geometry;
}

std::string normalize_prompt(std::string_view prompt) {
    if (prompt.size() > 65536)
        throw std::invalid_argument("Allegro prompt exceeds 65536 bytes");
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(prompt.data());
    const auto length = static_cast<std::int32_t>(prompt.size());
    std::int32_t first = -1;
    std::int32_t last = 0;
    for (std::int32_t offset = 0; offset < length;) {
        const auto start = offset;
        UChar32 codepoint = 0;
        U8_NEXT(bytes, offset, length, codepoint);
        if (codepoint < 0)
            throw std::invalid_argument("Allegro prompt is not valid UTF-8");
        // Python str.strip additionally recognizes the four ASCII separators.
        if (u_isUWhiteSpace(codepoint) || (codepoint >= 0x1c && codepoint <= 0x1f))
            continue;
        if (first < 0)
            first = start;
        last = offset;
    }
    if (first < 0)
        return {};
    prompt = prompt.substr(first, last - first);
    UErrorCode error = U_ZERO_ERROR;
    std::string result;
    icu::StringByteSink<std::string> sink(&result);
    icu::CaseMap::utf8ToLower("", 0, icu::StringPiece(prompt.data(), prompt.size()), sink, nullptr,
                              error);
    if (U_FAILURE(error))
        throw std::invalid_argument("Allegro could not lowercase prompt");
    return result;
}

} // namespace trtmc::allegro

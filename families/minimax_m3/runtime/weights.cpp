/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m3/runtime/weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::minimax_m3 {
namespace {
const std::array<float, 256> e4m3_table = [] {
    std::array<float, 256> table{};
    for (int byte = 0; byte < 256; ++byte) {
        const int exponent = (byte >> 3) & 15;
        const int mantissa = byte & 7;
        if (exponent == 15 && mantissa == 7) {
            table[byte] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        const float value = exponent ? std::ldexp(1.0F + mantissa / 8.0F, exponent - 7)
                                     : std::ldexp(mantissa / 8.0F, -6);
        table[byte] = byte & 128 ? -value : value;
    }
    return table;
}();
float e4m3(unsigned char byte) {
    const auto value = e4m3_table[byte];
    if (!std::isfinite(value))
        throw std::runtime_error("minimax_m3 non-finite FP8 checkpoint value");
    return value;
}
} // namespace
Weights::Weights(BundleReader reader) : reader_(std::move(reader)) {
    auto data = reader_.read_section("weights.json");
    metadata_ = nlohmann::json::parse(data.begin(), data.end());
}
void Weights::shape(const std::string& name, const std::vector<int64_t>& expected) const {
    if (metadata_.at(name).at("shape").get<std::vector<int64_t>>() != expected)
        throw std::runtime_error("minimax_m3 checkpoint shape mismatch: " + name);
}
Weights::Bytes Weights::bytes(const std::string& name) {
    const auto& entry = metadata_.at(name);
    const auto section = entry.at("section").get<std::string>();
    const auto offset = entry.at("offset").get<std::size_t>();
    const auto count = entry.at("bytes").get<std::size_t>();
    auto owner =
        std::make_shared<std::vector<char>>(reader_.read_section_range(section, offset, count));
    return {owner, reinterpret_cast<const unsigned char*>(owner->data()), count};
}
std::vector<float> Weights::values(const std::string& name) {
    const auto& entry = metadata_.at(name);
    if (entry.contains("values")) {
        auto result = entry.at("values").get<std::vector<float>>();
        if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("minimax_m3 non-finite checkpoint value");
        return result;
    }
    auto raw = bytes(name);
    const auto dtype = entry.at("dtype").get<std::string>();
    const int width = dtype == "float32" ? 4 : dtype == "bfloat16" ? 2 : 1;
    if (raw.size % width)
        throw std::runtime_error("minimax_m3 invalid checkpoint scalar width");
    std::vector<float> result(raw.size / width);
    if (dtype == "float32")
        std::memcpy(result.data(), raw.data, raw.size);
    else if (dtype == "bfloat16") {
        for (std::size_t i = 0; i < result.size(); ++i) {
            uint32_t bits = (static_cast<uint32_t>(raw.data[2 * i]) |
                             (static_cast<uint32_t>(raw.data[2 * i + 1]) << 8))
                            << 16;
            std::memcpy(&result[i], &bits, 4);
        }
    } else if (dtype == "float8_e4m3fn") {
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = e4m3(raw.data[i]);
    } else
        throw std::runtime_error("minimax_m3 expected floating-point checkpoint values");
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("minimax_m3 non-finite checkpoint projection");
    return result;
}
std::vector<float> Weights::projection(const std::string& prefix, int n, int k) {
    const auto packed = prefix + ".weight_packed";
    if (metadata_.contains(packed)) {
        shape(packed, {n, k / 2});
        shape(prefix + ".weight_scale", {n, k / 16});
        if (metadata_.at(packed).at("dtype") != "uint8" ||
            metadata_.at(prefix + ".weight_scale").at("dtype") != "float8_e4m3fn")
            throw std::runtime_error("minimax_m3 NVFP4 format mismatch");
        auto raw = bytes(packed);
        auto scales = bytes(prefix + ".weight_scale");
        if (raw.size != static_cast<std::size_t>(n) * k / 2 ||
            scales.size != static_cast<std::size_t>(n) * k / 16)
            throw std::runtime_error("minimax_m3 NVFP4 payload size mismatch");
        const auto global = values(prefix + ".weight_global_scale");
        if (global.size() != 1 || !std::isfinite(global[0]) || global[0] <= 0)
            throw std::runtime_error("minimax_m3 invalid NVFP4 global scale");
        static constexpr float table[] = {0, .5,  1,  1.5,  2,  3,  4,  6,
                                          0, -.5, -1, -1.5, -2, -3, -4, -6};
        std::vector<float> result(static_cast<std::size_t>(n) * k);
        for (std::size_t block = 0; block < result.size() / 16; ++block) {
            const float scale = e4m3(scales.data[block]) / global[0];
            for (std::size_t j = 0; j < 16; ++j) {
                const auto i = block * 16 + j;
                const auto code = (raw.data[i / 2] >> ((i % 2) * 4)) & 15;
                result[i] = table[code] * scale;
            }
        }
        return result;
    }
    shape(prefix + ".weight", {n, k});
    auto result = values(prefix + ".weight");
    if (result.size() != static_cast<std::size_t>(n) * k)
        throw std::runtime_error("minimax_m3 projection payload size mismatch");
    if (metadata_.contains(prefix + ".weight_scale_inv")) {
        shape(prefix + ".weight_scale_inv", {n, k / 32});
        auto scales = bytes(prefix + ".weight_scale_inv");
        if (scales.size != static_cast<std::size_t>(n) * k / 32)
            throw std::runtime_error("minimax_m3 MXFP8 scale size mismatch");
        if (metadata_.at(prefix + ".weight").at("dtype") != "float8_e4m3fn" ||
            metadata_.at(prefix + ".weight_scale_inv").at("dtype") != "uint8")
            throw std::runtime_error("minimax_m3 MXFP8 format mismatch");
        for (std::size_t block = 0; block < result.size() / 32; ++block) {
            if (scales.data[block] == 255)
                throw std::runtime_error("minimax_m3 invalid E8M0 scale");
            const float scale = std::ldexp(1.0F, static_cast<int>(scales.data[block]) - 127);
            for (std::size_t j = 0; j < 32; ++j)
                result[block * 32 + j] *= scale;
        }
    }
    return result;
}
} // namespace trtmc::minimax_m3

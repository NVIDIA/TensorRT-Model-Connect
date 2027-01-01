/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m2/runtime/weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::minimax_m2 {
namespace {
const std::array<float, 256> e4m3_values = [] {
    std::array<float, 256> result{};
    for (int code = 0; code < 256; ++code) {
        const int exponent = (code >> 3) & 15, mantissa = code & 7;
        if (exponent == 15 && mantissa == 7) {
            result[code] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        const float magnitude = exponent ? std::ldexp(1.0F + mantissa / 8.0F, exponent - 7)
                                         : std::ldexp(mantissa / 8.0F, -6);
        result[code] = code & 128 ? -magnitude : magnitude;
    }
    return result;
}();
} // namespace
Weights::Weights(BundleReader reader) : reader_(std::move(reader)) {
    const auto raw = reader_.read_section("weights.json");
    metadata_ = nlohmann::json::parse(raw.begin(), raw.end());
}
void Weights::shape(const std::string& name, const std::vector<int64_t>& expected) const {
    if (metadata_.at(name).at("shape").get<std::vector<int64_t>>() != expected)
        throw std::runtime_error("minimax_m2 checkpoint shape mismatch: " + name);
}
Weights::Bytes Weights::bytes(const std::string& name) {
    auto owner = std::make_shared<std::vector<char>>(
        reader_.read_section(metadata_.at(name).at("section").get<std::string>()));
    return {owner, reinterpret_cast<const unsigned char*>(owner->data()), owner->size()};
}
std::vector<float> Weights::values(const std::string& name) {
    const auto raw = bytes(name);
    const auto& entry = metadata_.at(name);
    const auto dtype = entry.at("dtype").get<std::string>();
    const int width = dtype == "float32"         ? 4
                      : dtype == "bfloat16"      ? 2
                      : dtype == "float8_e4m3fn" ? 1
                                                 : 0;
    if (!width || raw.size % width)
        throw std::runtime_error("minimax_m2 invalid weight scalar format: " + name);
    std::size_t count = 1;
    for (const auto dimension : entry.at("shape").get<std::vector<int64_t>>()) {
        if (dimension <= 0 || count > (raw.size / width) / dimension)
            throw std::runtime_error("minimax_m2 invalid weight shape: " + name);
        count *= dimension;
    }
    if (count != raw.size / width)
        throw std::runtime_error("minimax_m2 weight payload size mismatch: " + name);
    std::vector<float> result(count);
    if (dtype == "float32")
        std::memcpy(result.data(), raw.data, raw.size);
    else if (dtype == "bfloat16") {
        for (std::size_t i = 0; i < count; ++i) {
            const uint32_t bits = (static_cast<uint32_t>(raw.data[2 * i]) |
                                   (static_cast<uint32_t>(raw.data[2 * i + 1]) << 8))
                                  << 16;
            std::memcpy(&result[i], &bits, 4);
        }
    } else {
        for (std::size_t i = 0; i < count; ++i)
            result[i] = e4m3_values[raw.data[i]];
    }
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("minimax_m2 non-finite weight: " + name);
    return result;
}
std::vector<float> Weights::projection(const std::string& prefix, int n, int k) {
    const auto name = prefix + ".weight";
    shape(name, {n, k});
    auto result = values(name);
    const auto scale_name = prefix + ".weight_scale_inv";
    const bool fp8 = metadata_.at(name).at("dtype") == "float8_e4m3fn";
    if (fp8 != metadata_.contains(scale_name))
        throw std::runtime_error("minimax_m2 FP8 weight/scale pair mismatch: " + prefix);
    if (fp8) {
        const int rows = (n + 127) / 128, columns = (k + 127) / 128;
        shape(scale_name, {rows, columns});
        if (metadata_.at(scale_name).at("dtype") != "float32")
            throw std::runtime_error("minimax_m2 FP8 scales must be FP32");
        const auto scales = values(scale_name);
        if (!std::all_of(scales.begin(), scales.end(), [](float v) { return v > 0; }))
            throw std::runtime_error("minimax_m2 FP8 scales must be positive");
        for (int row = 0; row < n; ++row)
            for (int column = 0; column < k; ++column)
                result[static_cast<std::size_t>(row) * k + column] *=
                    scales[(row / 128) * columns + column / 128];
    }
    return result;
}
Weights::Raw Weights::raw(const std::string& name, const std::string& dtype,
                          const std::vector<int64_t>& expected) {
    shape(name, expected);
    if (metadata_.at(name).at("dtype") != dtype)
        throw std::runtime_error("minimax_m2 checkpoint dtype mismatch: " + name);
    const auto type = dtype == "float32"    ? DType::kFloat32
                      : dtype == "bfloat16" ? DType::kBFloat16
                      : dtype == "float8_e4m3fn"
                          ? DType::kFloat8E4M3
                          : throw std::runtime_error("minimax_m2 unsupported raw dtype: " + name);
    auto payload = bytes(name);
    Tensor tensor{const_cast<unsigned char*>(payload.data), expected, type};
    if (tensor.nbytes() != payload.size)
        throw std::runtime_error("minimax_m2 weight payload size mismatch: " + name);
    return {std::move(payload.owner), std::move(tensor)};
}
std::pair<Weights::Raw, Weights::Raw> Weights::packed_projection(const std::string& prefix, int n,
                                                                 int k) {
    const auto scale_name = prefix + ".weight_scale_inv";
    if (!metadata_.contains(scale_name))
        throw std::runtime_error("minimax_m2 FP8 weight/scale pair mismatch: " + prefix);
    auto weight = raw(prefix + ".weight", "float8_e4m3fn", {n, k});
    auto scale = raw(scale_name, "float32", {(n + 127) / 128, (k + 127) / 128});
    const auto* values = static_cast<const float*>(scale.tensor.data);
    if (!std::all_of(values, values + scale.tensor.numel(),
                     [](float v) { return std::isfinite(v) && v > 0; }))
        throw std::runtime_error("minimax_m2 FP8 scales must be positive");
    return {std::move(weight), std::move(scale)};
}
} // namespace trtmc::minimax_m2

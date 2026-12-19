/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/torch_random.h"

#include "families/kandinsky6/runtime/json_utils.h"

#include <cmath>
#include <stdexcept>

namespace trtmc::kandinsky6 {
namespace {

constexpr std::size_t kVecBlock = 16;
constexpr std::size_t kHalfBlock = 8;
constexpr double kPi = 3.14159265358979323846;

void box_muller_block_16(float* values) {
    for (std::size_t pair = 0; pair < kHalfBlock; ++pair) {
        const float u1 = 1.0F - values[pair];
        const float u2 = values[pair + kHalfBlock];
        const float radius = std::sqrt(-2.0F * std::log(u1));
        const auto theta = static_cast<float>(2.0 * kPi * static_cast<double>(u2));
        values[pair] = radius * std::cos(theta);
        values[pair + kHalfBlock] = radius * std::sin(theta);
    }
}

} // namespace

float TorchCpuGenerator::uniform_f32() {
    constexpr std::uint32_t kMask = (1U << 24) - 1U;
    constexpr float kScale = 1.0F / static_cast<float>(1U << 24);
    return static_cast<float>(engine_() & kMask) * kScale;
}

double TorchCpuGenerator::uniform_f64() {
    const std::uint64_t hi = engine_();
    const std::uint64_t lo = engine_();
    const std::uint64_t bits = ((hi << 32) | lo) & ((1ULL << 53) - 1ULL);
    return static_cast<double>(bits) * (1.0 / static_cast<double>(1ULL << 53));
}

float TorchCpuGenerator::scalar_normal() {
    if (has_cached_normal_) {
        has_cached_normal_ = false;
        return cached_normal_;
    }
    const double u1 = uniform_f64();
    const double u2 = uniform_f64();
    const double radius = std::sqrt(-2.0 * std::log(1.0 - u2));
    const double theta = 2.0 * kPi * u1;
    cached_normal_ = static_cast<float>(radius * std::sin(theta));
    has_cached_normal_ = true;
    return static_cast<float>(radius * std::cos(theta));
}

void TorchCpuGenerator::normal_f32(float* out, std::size_t count) {
    if (count == 0)
        return;
    if (out == nullptr)
        throw std::invalid_argument("TorchCpuGenerator::normal_f32 received null buffer");
    if (count < kVecBlock) {
        for (std::size_t i = 0; i < count; ++i)
            out[i] = scalar_normal();
        return;
    }
    for (std::size_t i = 0; i < count; ++i)
        out[i] = uniform_f32();
    for (std::size_t i = 0; i + kVecBlock <= count; i += kVecBlock)
        box_muller_block_16(out + i);
    if (count % kVecBlock != 0) {
        float* tail = out + count - kVecBlock;
        for (std::size_t i = 0; i < kVecBlock; ++i)
            tail[i] = uniform_f32();
        box_muller_block_16(tail);
    }
}

void TorchCpuGenerator::normal_bf16(std::uint16_t* out, std::size_t count) {
    if (count == 0)
        return;
    if (out == nullptr)
        throw std::invalid_argument("TorchCpuGenerator::normal_bf16 received null buffer");
    if (count < kVecBlock) {
        for (std::size_t i = 0; i < count; ++i)
            out[i] = float_to_bf16(scalar_normal());
        return;
    }
    float block[kVecBlock];
    for (std::size_t i = 0; i + kVecBlock <= count; i += kVecBlock) {
        for (std::size_t k = 0; k < kVecBlock; ++k)
            block[k] = uniform_f32();
        box_muller_block_16(block);
        for (std::size_t k = 0; k < kVecBlock; ++k)
            out[i + k] = float_to_bf16(block[k]);
    }
    if (count % kVecBlock != 0) {
        for (std::size_t k = 0; k < kVecBlock; ++k)
            block[k] = uniform_f32();
        box_muller_block_16(block);
        std::uint16_t* tail = out + count - kVecBlock;
        for (std::size_t k = 0; k < kVecBlock; ++k)
            tail[k] = float_to_bf16(block[k]);
    }
}

void TorchCpuGenerator::normal_bf16_as_f32(float* out, std::size_t count) {
    if (count == 0)
        return;
    if (out == nullptr)
        throw std::invalid_argument("TorchCpuGenerator::normal_bf16_as_f32 received null buffer");
    std::vector<std::uint16_t> bf(count);
    normal_bf16(bf.data(), count);
    for (std::size_t i = 0; i < count; ++i)
        out[i] = bf16_to_float(bf[i]);
}

} // namespace trtmc::kandinsky6

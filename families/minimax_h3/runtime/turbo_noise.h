/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <vector>

namespace trtmc::minimax_h3 {

enum class TurboNoiseMath { kHost, kCuda };

TurboNoiseMath parse_turbo_noise_math(const nlohmann::json& config);

// Host implementation of the Philox subsequence/layout used by a fresh CUDA
// PyTorch generator for contiguous BF16 normal noise. The current CUDA device's
// launch limits determine the subsequence-to-element mapping; no GPU kernel is
// launched. Each call starts at offset zero and owns its independent seed.
// Returned FP32 values are BF16-representable, ready for FP32 engine bindings.
// kCuda models the CUDA fixed-point sine/cosine. Host logf can still round
// differently at a BF16 boundary. Unmarked bundles and the original two-argument
// entry point retain kHost.
std::vector<float> make_minimax_h3_turbo_noise(std::size_t count, std::uint64_t seed,
                                               TurboNoiseMath math);
std::vector<float> make_minimax_h3_turbo_noise(std::size_t count, std::uint64_t seed);

} // namespace trtmc::minimax_h3

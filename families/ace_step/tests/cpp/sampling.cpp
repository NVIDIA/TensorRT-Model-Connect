/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ace_step/runtime/sampling.h"

#include "families/ace_step/runtime/tensor_contract.h"

#include <limits>

int main() {
    using namespace trtmc::ace_step;
    constexpr auto sigmas = turbo_sigmas();
    static_assert(sigmas.front() == 1.0F && sigmas.back() == 0.0F && sigmas[4] == 0.75F);
    if (!std::is_sorted(sigmas.rbegin(), sigmas.rend()))
        return 1;
    const auto first = sample_latents(42, 9);
    if (first != sample_latents(42, 9) || first == sample_latents(43, 9) ||
        !std::all_of(first.begin(), first.end(), [](float x) { return std::isfinite(x); }))
        return 2;
    // Narrowing this in the decoder or normalization would overflow before peak scaling.
    const float planar[] = {120000.0F, 0.0F, -60000.0F, 30000.0F};
    const auto pcm = normalize_stereo(planar, 2);
    const float expected[] = {0.891250938F, -0.445625469F, 0.0F, 0.222812735F};
    for (std::size_t i = 0; i < pcm.size(); ++i) {
        if (!std::isfinite(pcm[i]) || std::abs(pcm[i] - expected[i]) > 1e-6F)
            return 3;
    }
    using trtmc::DType;
    using trtmc::TensorInfo;
    const TensorInfo expected_tensor{"latents", {1, 750, 64}, DType::kFloat32, true};
    require_tensors({expected_tensor}, {expected_tensor});
    for (auto altered : {TensorInfo{"x", {1, 750, 64}, DType::kFloat32, true},
                         TensorInfo{"latents", {1, 749, 64}, DType::kFloat32, true},
                         TensorInfo{"latents", {1, 750, 64}, DType::kBFloat16, true},
                         TensorInfo{"latents", {1, 750, 64}, DType::kFloat32, false}}) {
        try {
            require_tensors({altered}, {expected_tensor});
            return 5;
        } catch (const std::runtime_error&) {
        }
    }
    const float bad[] = {0.0F, std::numeric_limits<float>::infinity()};
    try {
        normalize_stereo(bad, 1);
        return 4;
    } catch (const std::runtime_error&) {
    }
    return 0;
}

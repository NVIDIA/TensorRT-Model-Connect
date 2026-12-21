/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ace_step_1_5/runtime/sampling.h"

#include "families/ace_step_1_5/runtime/tensor_contract.h"

#include <limits>

int main() {
    using namespace trtmc::ace_step_1_5;
    constexpr auto sigmas = turbo_sigmas();
    static_assert(sigmas.front() == 1.0F && sigmas.back() == 0.0F && sigmas[4] == 0.75F);
    if (!std::is_sorted(sigmas.rbegin(), sigmas.rend()))
        return 1;
    if (round_bf16(1.0F) != 1.0F || round_bf16(0.75F) != 0.75F || round_bf16(0.0F) != 0.0F)
        return 6;
    if (std::abs(round_bf16(0.95454545F) - 0.953125F) > 1e-7F)
        return 7;
    const auto first = sample_latents(42, 9);
    if (first != sample_latents(42, 9) || first == sample_latents(43, 9) ||
        !std::all_of(first.begin(), first.end(), [](float x) { return std::isfinite(x); }))
        return 2;
    const float planar[] = {120000.0F, 0.0F, -60000.0F, 30000.0F};
    const auto pcm = normalize_stereo(planar, 2);
    const float expected[] = {0.891250938F, -0.445625469F, 0.0F, 0.222812735F};
    if (pcm.size() != 4)
        return 3;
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
    const float ok_values[] = {0.0F, -1.5F, 2.25F};
    require_finite(ok_values, 3, "condition");
    for (float nonfinite :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        const float values[] = {1.0F, nonfinite};
        try {
            require_finite(values, 2, "next_latents");
            return 8;
        } catch (const std::runtime_error&) {
        }
    }
    struct FakeTok {
        std::size_t n;
        std::vector<std::int32_t> encode(const std::string&, std::size_t max_tokens) const {
            return std::vector<std::int32_t>(std::min(n, max_tokens), 7);
        }
    };
    const auto exact = prepare_caption_inputs(FakeTok{255}, "x", 151643);
    if (exact.prompt_length != 256 || exact.prompt_ids.size() != 256 ||
        exact.prompt_ids.back() != 151643 || exact.condition_mask.size() != 268 ||
        exact.condition_mask.back() != 0.0F)
        return 9;
    const auto over = prepare_caption_inputs(FakeTok{256}, "x", 151643);
    if (over.prompt_length != 256 || over.prompt_ids.size() != 256 ||
        over.prompt_ids.back() != 151643 || over.condition_mask.back() != 0.0F)
        return 10;
    static_assert(kConditionMaskPadValue == -1e30F);
    const auto short_cap = prepare_caption_inputs(FakeTok{3}, "x", 151643);
    if (short_cap.prompt_length != 4 || short_cap.prompt_ids[3] != 151643 ||
        short_cap.prompt_ids[4] != 151643 || short_cap.condition_mask.size() != 268)
        return 11;
    for (std::size_t i = 0; i < short_cap.condition_mask.size(); ++i) {
        const float expected_mask = i < 16 ? 0.0F : -1e30F;
        if (short_cap.condition_mask[i] != expected_mask)
            return 11;
    }
    try {
        (void)prepare_caption_inputs(FakeTok{3}, "x", 151643, 0);
        return 12;
    } catch (const std::invalid_argument&) {
    }
    struct OverTok {
        std::vector<std::int32_t> encode(const std::string&, std::size_t max_tokens) const {
            return std::vector<std::int32_t>(max_tokens + 1, 7);
        }
    };
    try {
        (void)prepare_caption_inputs(OverTok{}, "x", 151643, 4);
        return 13;
    } catch (const std::runtime_error&) {
    }
    const float bad[] = {0.0F, std::numeric_limits<float>::infinity()};
    try {
        normalize_stereo(bad, 1);
        return 4;
    } catch (const std::runtime_error&) {
    }
    return 0;
}

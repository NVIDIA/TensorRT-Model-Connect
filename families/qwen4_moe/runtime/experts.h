/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace trtmc::qwen4_moe {

struct ExpertGeometry {
    std::int32_t hidden_size{0};
    std::int32_t moe_intermediate_size{0};
    std::int32_t num_experts{0};
    std::int32_t num_experts_per_tok{0};
};

// Execute all selected routed experts for a chunk of tokens using the shared BF16 expert.plan.
std::vector<std::uint16_t> run_experts(ITrtModule& module, const ExpertGeometry& geom,
                                       const Tensor& tokens, const Tensor& selected,
                                       const std::function<std::vector<char>(std::int32_t)>& load,
                                       ITrtModule* decode_module = nullptr);

} // namespace trtmc::qwen4_moe

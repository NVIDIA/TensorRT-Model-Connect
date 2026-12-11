/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>

namespace trtmc::skyreels_v2 {

int launch_softmax(const void* logits, void* probabilities, int rows, cudaStream_t stream) noexcept;
int launch_rotation(const void* source, const void* cosine, const void* sine, void* result,
                    int64_t heads, int64_t tokens, int64_t width, cudaStream_t stream) noexcept;

int launch_patch_bias(const void* convolution, const void* bias, void* output, int64_t count,
                      int64_t width, cudaStream_t stream) noexcept;

class AttentionPlan;
using AttentionPlanPtr = std::shared_ptr<AttentionPlan>;

AttentionPlanPtr make_attention_plan(int64_t heads, int64_t queries, int64_t keys, int64_t width);
std::size_t attention_workspace(const AttentionPlan& plan) noexcept;
int enqueue_attention(AttentionPlan& plan, const void* const* inputs, void* output, void* workspace,
                      cudaStream_t stream) noexcept;

} // namespace trtmc::skyreels_v2

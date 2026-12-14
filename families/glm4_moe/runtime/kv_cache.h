/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/device_tensor.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <vector>

namespace trtmc {
class ITrtModule;
}

namespace trtmc::glm4_moe {

// Fixed-capacity K/V storage for per-layer GLM-4 MoE engines. Each layer engine
// updates its cache in place (present_k/present_v alias cache_k/cache_v).
class KvCache {
  public:
    KvCache(std::int32_t num_layers, std::int32_t num_kv_heads, std::int32_t head_dim,
            std::int32_t capacity, DType dtype, cudaStream_t stream);

    bool ok() const;
    std::int32_t capacity() const { return capacity_; }
    std::int32_t length() const { return length_; }
    void bind_layer(std::int32_t layer, ITrtModule& module) const;
    void advance() { ++length_; }
    void reset() { length_ = 0; }

  private:
    std::vector<DeviceTensor> keys_;
    std::vector<DeviceTensor> values_;
    std::int32_t num_layers_;
    std::int32_t num_kv_heads_;
    std::int32_t head_dim_;
    std::int32_t capacity_;
    DType dtype_;
    std::int32_t length_{0};
};

} // namespace trtmc::glm4_moe

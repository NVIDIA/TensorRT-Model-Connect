/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/tensor.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <vector>

namespace trtmc {
class ITrtModule;
}

namespace trtmc::zamba2 {

class StateCache {
  public:
    StateCache(std::int32_t layers, std::int32_t hybrid_layers, std::int32_t kv_heads,
               std::int32_t head_dim, std::int32_t conv_dim, std::int32_t d_conv,
               std::int32_t mamba_heads, std::int32_t mamba_headdim, std::int32_t d_state,
               std::int32_t capacity, cudaStream_t stream);

    bool ok() const;
    void bind(ITrtModule& module) const;
    void reset();
    void prepare(TensorMap& inputs, std::int32_t tokens);
    void commit(std::int32_t tokens);

    std::int32_t active_rows(std::int32_t valid_rows) const;

  private:
    std::int32_t layers_;
    std::int32_t hybrid_layers_;
    std::int32_t kv_heads_;
    std::int32_t head_dim_;
    std::int32_t conv_dim_;
    std::int32_t d_conv_;
    std::int32_t mamba_heads_;
    std::int32_t mamba_headdim_;
    std::int32_t d_state_;
    std::int32_t capacity_;
    cudaStream_t stream_;

    std::int32_t length_ = 0;
    std::int32_t write_index_ = 0;
    std::int32_t valid_rows_ = 0;
    bool valid_ = false;
    std::vector<std::int32_t> positions_;
    std::vector<std::int32_t> key_positions_;

    std::vector<DeviceTensor> keys_;
    std::vector<DeviceTensor> values_;
    std::vector<DeviceTensor> conv_in_;
    std::vector<DeviceTensor> conv_out_;
    std::vector<DeviceTensor> ssm_in_;
    std::vector<DeviceTensor> ssm_out_;
};

} // namespace trtmc::zamba2

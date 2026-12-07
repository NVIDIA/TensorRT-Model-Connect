/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <vector>

namespace trtmc::aria {

struct StateGeometry {
    int32_t capacity{0};
    int32_t num_layers{0};
    int32_t kv_width{0};
    DType cache_dtype{DType::kBFloat16};
};

class DecoderState {
  public:
    DecoderState(const StateGeometry& geometry, cudaStream_t stream);
    void bind(ITrtModule& module);
    void reset();
    void prepare(TensorMap& inputs);
    void advance();
    int32_t position() const noexcept { return position_; }

  private:
    StateGeometry geometry_;
    cudaStream_t stream_{nullptr};
    std::vector<DeviceTensor> cache_k_;
    std::vector<DeviceTensor> cache_v_;
    std::vector<DeviceTensor> present_k_;
    std::vector<DeviceTensor> present_v_;
    std::vector<float> mask_;
    int32_t position_{0};
    int32_t position_input_{0};
};

} // namespace trtmc::aria

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

namespace trtmc::llama4 {

class StageKvCache {
  public:
    StageKvCache(std::int32_t start_layer, std::int32_t end_layer, std::int32_t num_kv_heads,
                 std::int32_t head_dim, std::int32_t capacity, DType dtype, cudaStream_t stream);

    bool ok() const;
    void bind(ITrtModule& module) const;

  private:
    std::int32_t start_layer_;
    std::int32_t end_layer_;
    std::int32_t num_kv_heads_;
    std::int32_t head_dim_;
    std::int32_t capacity_;
    DType dtype_;
    std::vector<DeviceTensor> keys_;
    std::vector<DeviceTensor> values_;
};

class KvCursor {
  public:
    explicit KvCursor(std::int32_t capacity);

    void reset() noexcept { length_ = 0; }
    std::int32_t length() const noexcept { return length_; }
    std::int32_t capacity() const noexcept { return capacity_; }
    std::int32_t active_rows(std::int32_t valid_rows) const;
    void prepare(TensorMap& inputs, std::int32_t tokens);
    void commit(std::int32_t tokens);

  private:
    std::int32_t capacity_;
    std::int32_t length_{0};
    std::int32_t write_index_{0};
    std::int32_t valid_rows_{0};
    std::vector<std::int32_t> positions_;
    std::vector<std::int32_t> key_positions_;
};

} // namespace trtmc::llama4

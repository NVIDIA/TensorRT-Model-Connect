/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/tensor.h"

#include <cstdint>
#include <vector>

namespace trtmc {
class ITrtModule;
}

namespace trtmc::jetmoe {

// Fixed-capacity K/V storage shared by the prefill and decode contexts of one engine.
// The engine updates it in place (TensorRT KV-cache update, present aliases cache).
class KvCache {
  public:
    KvCache(std::int32_t num_layers, std::int32_t num_kv_heads, std::int32_t head_dim,
            std::int32_t capacity, DType dtype, cudaStream_t stream);

    bool ok() const;
    std::int32_t capacity() const { return capacity_; }
    std::int32_t length() const { return length_; }

    void bind(ITrtModule& module) const;
    void prepare(TensorMap& inputs, std::int32_t tokens);
    void commit(std::int32_t tokens);
    void reset() { length_ = 0; }

    std::int32_t active_rows(std::int32_t valid_rows) const;

  private:
    std::vector<DeviceTensor> keys_;
    std::vector<DeviceTensor> values_;
    std::int32_t num_layers_;
    std::int32_t num_kv_heads_;
    std::int32_t head_dim_;
    std::int32_t capacity_;
    DType dtype_;
    std::int32_t length_{0};
    std::int32_t write_index_{0};
    std::int32_t valid_rows_{0};
    std::vector<std::int32_t> positions_;
    std::vector<std::int32_t> key_positions_;
};

} // namespace trtmc::jetmoe

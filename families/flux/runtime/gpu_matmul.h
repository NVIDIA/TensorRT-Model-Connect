/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Flux-owned GPU matmul via cuBLAS for preprocessor operations
// (context embedder, timestep embedding) that are not yet baked into TRT engines.

#include <cstdint>
#include <memory>

namespace trtmc {

class FluxGpuMatmul {
  public:
    FluxGpuMatmul();
    ~FluxGpuMatmul();
    void bias(const float* a, const float* b, const float* add, float* out, std::int32_t m,
              std::int32_t k, std::int32_t n);

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace trtmc

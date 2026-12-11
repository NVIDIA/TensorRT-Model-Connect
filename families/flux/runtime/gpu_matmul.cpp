/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Flux-owned GPU matmul via cuBLAS for preprocessor ops not yet baked into TRT engines.

#include "families/flux/runtime/gpu_matmul.h"

#include "families/flux/runtime/device_buffer.h"

#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

namespace trtmc {

struct FluxGpuMatmul::State {
    cublasHandle_t handle{};
    cudaStream_t stream{};
    flux::GrowableBuffer a, b, c;
    ~State() {
        if (stream)
            cudaStreamSynchronize(stream);
        if (handle)
            cublasDestroy(handle);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

FluxGpuMatmul::FluxGpuMatmul() = default;
FluxGpuMatmul::~FluxGpuMatmul() = default;
void FluxGpuMatmul::bias(const float* A, const float* B, const float* bias, float* out, int32_t M,
                         int32_t K, int32_t N) {
    if (!state_) {
        auto created = std::make_unique<State>();
        if (cublasCreate(&created->handle) != CUBLAS_STATUS_SUCCESS ||
            cudaStreamCreate(&created->stream) != cudaSuccess ||
            cublasSetStream(created->handle, created->stream) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("FLUX could not initialize its preprocessing stream");
        state_ = std::move(created);
    }
    const size_t sA = size_t(M) * K * sizeof(float);
    const size_t sB = size_t(K) * N * sizeof(float);
    const size_t sC = size_t(M) * N * sizeof(float);

    flux::ensure_buf(state_->a, sA);
    flux::ensure_buf(state_->b, sB);
    flux::ensure_buf(state_->c, sC);

    auto* dA = static_cast<float*>(state_->a.buf.get());
    auto* dB = static_cast<float*>(state_->b.buf.get());
    auto* dC = static_cast<float*>(state_->c.buf.get());

    // Complete outstanding transfers before returning borrowed host storage to the caller.
    auto drain_on_error = [&](bool failed) {
        if (failed) {
            cudaStreamSynchronize(state_->stream);
            throw std::runtime_error("FLUX preprocessing matrix execution failed");
        }
    };
    drain_on_error(cudaMemcpyAsync(dA, A, sA, cudaMemcpyHostToDevice, state_->stream) !=
                   cudaSuccess);
    drain_on_error(cudaMemcpyAsync(dB, B, sB, cudaMemcpyHostToDevice, state_->stream) !=
                   cudaSuccess);

    const float alpha = 1.0f, beta = 0.0f;
    drain_on_error(cublasSgemm(state_->handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA,
                               K, &beta, dC, N) != CUBLAS_STATUS_SUCCESS);
    drain_on_error(cudaMemcpyAsync(out, dC, sC, cudaMemcpyDeviceToHost, state_->stream) !=
                   cudaSuccess);
    if (cudaStreamSynchronize(state_->stream) != cudaSuccess)
        throw std::runtime_error("FLUX preprocessing matrix synchronization failed");

    if (bias) {
        for (int32_t i = 0; i < M; ++i)
            for (int32_t j = 0; j < N; ++j)
                out[static_cast<size_t>(i) * N + j] += bias[j];
    }
}

} // namespace trtmc

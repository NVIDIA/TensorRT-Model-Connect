/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Synchronous host storage for the GPU-free hybrid-state/binding test executable.
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>

extern "C" cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* stream) {
    static int token;
    *stream = reinterpret_cast<cudaStream_t>(&token);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t) {
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** output, std::size_t bytes) {
    *output = std::malloc(bytes);
    return *output ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* data) {
    std::free(data);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, std::size_t bytes,
                                            cudaMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                                 cudaMemcpyKind kind, cudaStream_t) {
    return cudaMemcpy(dst, src, bytes, kind);
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* dst, int value, std::size_t bytes,
                                                 cudaStream_t) {
    std::memset(dst, value, bytes);
    return cudaSuccess;
}

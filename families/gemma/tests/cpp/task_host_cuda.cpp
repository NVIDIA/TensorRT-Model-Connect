/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Host storage for the one-step CPU binding fixture. It uses only the CUDA
// allocation, fill, copy and stream operations below.
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** out, std::size_t size) {
    *out = std::malloc(size);
    return *out ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpy(void* dest, const void* src, std::size_t n,
                                            cudaMemcpyKind) {
    if (!dest || !src)
        return cudaErrorInvalidValue;
    std::memmove(dest, src, n);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dest, const void* src, std::size_t n,
                                                 cudaMemcpyKind kind, cudaStream_t) {
    return cudaMemcpy(dest, src, n, kind);
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* dest, int value, std::size_t n,
                                                 cudaStream_t) {
    if (!dest)
        return cudaErrorInvalidValue;
    std::memset(dest, value, n);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* stream) {
    *stream = nullptr;
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t) {
    return cudaSuccess;
}

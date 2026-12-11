/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>

// The contract uses host-backed engine and KV fixtures on CPU-only CI.
extern "C" cudaError_t CUDARTAPI cudaGetDeviceCount(int* count) {
    *count = 1;
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaDeviceSynchronize() {
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** ptr, size_t size) {
    *ptr = std::calloc(1, size);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count,
                                            cudaMemcpyKind) {
    std::memcpy(dst, src, count);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                                 cudaMemcpyKind kind, cudaStream_t) {
    return cudaMemcpy(dst, src, count, kind);
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* dst, int value, size_t count, cudaStream_t) {
    std::memset(dst, value, count);
    return cudaSuccess;
}

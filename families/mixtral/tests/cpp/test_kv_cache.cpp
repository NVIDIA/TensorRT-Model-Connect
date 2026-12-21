/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mixtral/runtime/kv_cache.h"
#include "trtmc/internal/config.h"
#include "trtmc/runtime/trt_module.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// CPU-backed CUDA calls exercise the real cache and DeviceTensor implementations
// without a GPU. An overlapping copy is undefined for cudaMemcpyAsync, so the
// shim records it and refuses to copy.
namespace {
constexpr int32_t kRows = 5;
constexpr int32_t kWidth = 3;
constexpr std::size_t kRowBytes = kWidth * sizeof(float);

struct Allocation {
    void* pointer;
    std::size_t size;
};

std::vector<Allocation> allocations;
int copies = 0;
bool overlapping_copy = false;

void check(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

cudaError_t copy(void* destination, const void* source, std::size_t count) {
    ++copies;
    if (!count)
        return cudaSuccess;
    if (!destination || !source)
        return cudaErrorInvalidValue;
    const auto dst = reinterpret_cast<std::uintptr_t>(destination);
    const auto src = reinterpret_cast<std::uintptr_t>(source);
    if (dst < src + count && src < dst + count) {
        overlapping_copy = true;
        return cudaErrorInvalidValue;
    }
    std::memcpy(destination, source, count);
    return cudaSuccess;
}

std::vector<float> read(const trtmc::DeviceTensor& tensor) {
    std::vector<float> values(tensor.nbytes() / sizeof(float));
    check(tensor.copy_to_host(values.data()), "Cache read failed");
    return values;
}

// The single-row present buffers are the only one-row allocations; the
// constructor allocates the key buffer before the value buffer.
void write_present(float key, float value) {
    std::vector<void*> rows;
    for (const auto& allocation : allocations) {
        if (allocation.size == kRowBytes)
            rows.push_back(allocation.pointer);
    }
    check(rows.size() == 2, "Expected one present key and one present value row");
    const std::vector<float> key_row(kWidth, key);
    const std::vector<float> value_row(kWidth, value);
    std::memcpy(rows[0], key_row.data(), kRowBytes);
    std::memcpy(rows[1], value_row.data(), kRowBytes);
}

std::vector<float> rows_of(std::initializer_list<float> values) {
    std::vector<float> result;
    for (const float value : values)
        result.insert(result.end(), kWidth, value);
    return result;
}

class CacheModule final : public trtmc::ITrtModule {
  public:
    std::string wrong_dtype, short_output;
    int width{kWidth}, binds{};
    float storage{};
    trtmc::TensorMap forward(const trtmc::TensorMap&) override { return {}; }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return {}; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& n) const override {
        return n == "attention_mask" || n.rfind("cache_", 0) == 0;
    }
    bool has_output(const std::string& n) const override { return n.rfind("present_", 0) == 0; }
    trtmc::DType tensor_dtype(const std::string& n) const override {
        return n == wrong_dtype ? trtmc::DType::kFloat16 : trtmc::DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& n) const override {
        if (n == "attention_mask")
            return {1, kRows + 1};
        if (n.rfind("cache_", 0) == 0)
            return {kRows, kWidth};
        return {n == short_output ? 1 : present_rows, width};
    }
    int present_rows{1};
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return const_cast<float*>(&storage); }
    void bind_external(const std::string&, void*) override { ++binds; }
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override { ++binds; }
    int32_t input_rank(const std::string&) const override { return 2; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};
void test_cache_bindings_match_allocation() {
    trtmc::MixtralKvCache cache(1, kRows, kWidth, nullptr);
    CacheModule module;
    for (auto name : {"cache_k_0", "cache_v_0", "present_k_0", "present_v_0"}) {
        module.wrong_dtype = name;
        bool rejected = false;
        try {
            cache.bind_to(module);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected && module.binds == 0, "wrong cache dtype accepted/partly bound");
        if (std::string(name).rfind("cache_", 0) == 0) {
            rejected = false;
            try {
                cache.bind_cache_inputs(module);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            check(rejected && module.binds == 0, "prefill cache dtype mismatch accepted");
        }
    }
    module.wrong_dtype.clear();
    cache.bind_to(module);
    check(module.binds == 4, "valid decoder bindings");
    module.present_rows = kRows;
    check(cache.prefill_output(module, "present_k_0", 3) == &module.storage,
          "valid prefill output extent");
    for (const auto& name : {"present_k_0", "present_v_0"}) {
        for (int failure = 0; failure < 3; ++failure) {
            module.wrong_dtype = failure == 0 ? name : "";
            module.short_output = failure == 1 ? name : "";
            module.width = failure == 2 ? kWidth - 1 : kWidth;
            bool rejected = false;
            try {
                (void)cache.prefill_output(module, name, 3);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            check(rejected && cache.position() == 0,
                  "invalid batched K/V extent or dtype accepted");
        }
    }
    module.width = kWidth;
    module.short_output.clear();
    module.wrong_dtype.clear();
    check(cache.prefill_output(module, "present_v_0", 2) == &module.storage,
          "recovered output extent");
}
void test_advance_stops_at_a_full_cache() {
    allocations.clear();
    trtmc::MixtralKvCache cache(1, kRows, kWidth, nullptr);
    check(cache.ok(), "Valid cache allocation was rejected");
    const auto prompt_keys = rows_of({1, 2, 3, 4});
    const auto prompt_values = rows_of({-1, -2, -3, -4});
    cache.write_prefill_kv({prompt_keys.data()}, {prompt_values.data()}, 4);
    check(cache.position() == 4, "Prefill did not fill four rows");

    write_present(5, -5);
    cache.advance();
    check(cache.position() == kRows, "Advance did not append the decoded row");
    check(read(cache.cache_k(0)) == rows_of({1, 2, 3, 4, 5}),
          "Advance wrote the keys to the wrong row");
    check(read(cache.cache_v(0)) == rows_of({-1, -2, -3, -4, -5}),
          "Advance wrote the values to the wrong row");

    // A full cache never drops its oldest rows: the next advance is rejected
    // before any copy, and the cached prompt is unchanged.
    write_present(6, -6);
    const int copies_before = copies;
    bool rejected = false;
    try {
        cache.advance();
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "Advancing a full cache must fail explicitly");
    check(copies == copies_before, "A rejected advance issued a CUDA copy");
    check(cache.position() == kRows, "A rejected advance changed the logical position");
    check(read(cache.cache_k(0)) == rows_of({1, 2, 3, 4, 5}),
          "A rejected advance changed the cached keys");
    check(read(cache.cache_v(0)) == rows_of({-1, -2, -3, -4, -5}),
          "A rejected advance changed the cached values");
    check(!overlapping_copy, "The cache performed an overlapping CUDA copy");

    cache.reset();
    cache.advance();
    check(cache.position() == 1, "The cache did not recover after reset");
}

void test_prompt_capacity() {
    trtmc::MixtralKvCache cache(1, kRows, kWidth, nullptr);
    cache.set_prompt_length(kRows);
    try {
        cache.set_prompt_length(kRows + 1);
    } catch (const trtmc::internal::ConfigError& error) {
        // ConfigError is the request-rejection type: the C API reports it as
        // TRTMC_INVALID_CONFIG and a serving worker answers a request error.
        const std::string message = error.what();
        check(message.find("6 tokens") != std::string::npos &&
                  message.find("holds 5") != std::string::npos &&
                  message.find("--max-sequence-length") != std::string::npos,
              "Prompt overflow error does not name both lengths and the build option: " + message);
        return;
    }
    throw std::runtime_error("A prompt longer than the KV cache must be rejected as invalid");
}
} // namespace

extern "C" cudaError_t CUDARTAPI cudaMalloc(void** pointer, std::size_t size) {
    *pointer = std::malloc(size);
    if (!*pointer)
        return cudaErrorMemoryAllocation;
    std::memset(*pointer, 0xff, size);
    allocations.push_back({*pointer, size});
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* pointer) {
    std::free(pointer);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpy(void* destination, const void* source,
                                            std::size_t count, cudaMemcpyKind) {
    return copy(destination, source, count);
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* destination, const void* source,
                                                 std::size_t count, cudaMemcpyKind, cudaStream_t) {
    return copy(destination, source, count);
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* destination, int value, std::size_t count,
                                                 cudaStream_t) {
    if (!destination)
        return cudaErrorInvalidValue;
    std::memset(destination, value, count);
    return cudaSuccess;
}

int main() {
    try {
        test_advance_stops_at_a_full_cache();
        test_prompt_capacity();
        test_cache_bindings_match_allocation();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

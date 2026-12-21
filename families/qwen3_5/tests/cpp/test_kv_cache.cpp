/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/qwen3_5/runtime/kv_cache.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <map>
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

void test_advance_stops_at_a_full_cache() {
    allocations.clear();
    trtmc::Qwen35KvCache cache(1, kRows, kWidth, nullptr);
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

void test_native_kv_cache_tracks_bounds_without_present_copies() {
    allocations.clear();
    const int copies_before = copies;
    trtmc::Qwen35KvCacheLayout layout;
    layout.native = true;
    layout.num_kv_heads = 1;
    trtmc::Qwen35KvCache cache(1, kRows, kWidth, nullptr, trtmc::DType::kFloat32, {}, layout);
    check(cache.ok() && cache.is_native(), "Native KV cache initialization failed");
    check(allocations.size() == 2, "Native KV cache must allocate only cache_k and cache_v");

    trtmc::TensorMap inputs;
    cache.prepare_step(inputs, 3);
    check(inputs.count("cache_write_idx") == 1 && inputs.count("kv_len") == 1,
          "Native prepare_step did not populate cache_write_idx and kv_len");
    check(*static_cast<const int32_t*>(inputs.at("cache_write_idx").data) == 0,
          "Expected write index 0");
    check(*static_cast<const int32_t*>(inputs.at("kv_len").data) == 3, "Expected kv_len 3");
    cache.advance(3);
    check(cache.position() == 3, "Native advance(3) did not move position to 3");
    check(copies == copies_before, "Native KV advance must not issue device copies");

    bool rejected = false;
    try {
        cache.advance(3);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "Native advance past capacity must fail explicitly");
    check(cache.position() == 3, "Rejected native advance modified position");
}

struct StubTensorSpec {
    trtmc::DType dtype;
    std::vector<int64_t> shape;
    bool dynamic{false};
};

class StubTrtModule final : public trtmc::ITrtModule {
  public:
    std::map<std::string, StubTensorSpec> inputs;
    std::map<std::string, StubTensorSpec> outputs;
    std::map<std::string, void*> bound;

    trtmc::TensorMap forward(const trtmc::TensorMap&) override { return {}; }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override { return inputs.count(name) != 0; }
    bool has_output(const std::string& name) const override { return outputs.count(name) != 0; }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        if (const auto it = inputs.find(name); it != inputs.end())
            return it->second.dtype;
        return outputs.at(name).dtype;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (const auto it = inputs.find(name); it != inputs.end())
            return it->second.shape;
        return outputs.at(name).shape;
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& name) const override {
        const auto it = bound.find(name);
        return it == bound.end() ? nullptr : it->second;
    }
    void bind_external(const std::string& name, void* ptr) override { bound[name] = ptr; }
    void bind_external(const std::string& name, void* ptr, const std::vector<int64_t>&) override {
        bound[name] = ptr;
    }
    int32_t input_rank(const std::string& name) const override {
        return static_cast<int32_t>(inputs.at(name).shape.size());
    }
    bool input_is_dynamic(const std::string& name) const override {
        return inputs.at(name).dynamic;
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};

void test_native_bind_validates_every_layer_before_binding() {
    trtmc::Qwen35KvCacheLayout layout;
    layout.native = true;
    layout.num_kv_heads = 1;
    trtmc::Qwen35KvCache cache(2, kRows, kWidth, nullptr, trtmc::DType::kFloat32, {}, layout);
    check(cache.ok(), "Two-layer native KV cache allocation failed");

    auto make_valid_module = []() {
        StubTrtModule mod;
        mod.inputs["cache_write_idx"] = {trtmc::DType::kInt32, {1}, false};
        mod.inputs["kv_len"] = {trtmc::DType::kInt32, {1}, false};
        for (int i = 0; i < 2; ++i) {
            mod.inputs["cache_k_" + std::to_string(i)] = {
                trtmc::DType::kFloat32, {1, 1, kRows, kWidth}, false};
            mod.inputs["cache_v_" + std::to_string(i)] = {
                trtmc::DType::kFloat32, {1, 1, kRows, kWidth}, false};
        }
        return mod;
    };

    // Valid two-layer module binds all 4 tensors.
    auto valid = make_valid_module();
    cache.bind_to(valid);
    check(valid.bound.size() == 4, "Expected all 4 native KV tensors to bind");

    // Layer 1 has larger capacity than runtime.json while layer 0 matches: must reject before any
    // bind.
    auto bad_shape = make_valid_module();
    bad_shape.inputs["cache_v_1"].shape = {1, 1, kRows + 4, kWidth};
    bool rejected_shape = false;
    try {
        cache.bind_to(bad_shape);
    } catch (const std::runtime_error&) {
        rejected_shape = true;
    }
    check(rejected_shape, "Mismatched layer 1 native KV shape must be rejected");
    check(bad_shape.bound.empty(), "Rejected bind_to must not bind layer 0 externally");

    // Missing layer 1 input must also be rejected before binding layer 0.
    auto missing_layer = make_valid_module();
    missing_layer.inputs.erase("cache_k_1");
    bool rejected_missing = false;
    try {
        cache.bind_to(missing_layer);
    } catch (const std::runtime_error&) {
        rejected_missing = true;
    }
    check(rejected_missing, "Missing layer 1 native KV input must be rejected");
    check(missing_layer.bound.empty(), "Rejected bind_to must not partially bind tensors");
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
        test_native_kv_cache_tracks_bounds_without_present_copies();
        test_native_bind_validates_every_layer_before_binding();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

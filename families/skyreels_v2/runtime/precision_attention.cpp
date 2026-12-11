/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/precision_kernels.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cudnn.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace trtmc::skyreels_v2 {
static_assert(CUDNN_VERSION >= 91300, "SkyReels V2 requires cuDNN 9.13 or newer");
namespace {
void check(cudnnStatus_t status, const char* operation) {
    if (status != CUDNN_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: %s\n", operation, cudnnGetErrorString(status));
        throw std::runtime_error(operation);
    }
}

using Desc = std::unique_ptr<void, decltype(&cudnnBackendDestroyDescriptor)>;
Desc descriptor(cudnnBackendDescriptorType_t type) {
    cudnnBackendDescriptor_t result{};
    check(cudnnBackendCreateDescriptor(type, &result), "create descriptor");
    return Desc(result, cudnnBackendDestroyDescriptor);
}

template <typename T>
void set(const Desc& desc, cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
         int64_t count, const T* values) {
    check(cudnnBackendSetAttribute(desc.get(), name, type, count, values), "set attribute");
}

template <typename T>
void set(const Desc& desc, cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
         T value) {
    set(desc, name, type, 1, &value);
}

Desc tensor(int64_t uid, const std::array<int64_t, 4>& dims, const std::array<int64_t, 4>& strides,
            cudnnDataType_t dtype, bool by_value = false) {
    auto result = descriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    set(result, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, uid);
    set(result, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, dtype);
    set(result, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dims.data());
    set(result, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides.data());
    set(result, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, int64_t{by_value ? 4 : 16});
    if (by_value)
        set(result, CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, true);
    check(cudnnBackendFinalize(result.get()), "tensor finalize");
    return result;
}

} // namespace

class AttentionPlan {
  public:
    AttentionPlan(int64_t heads, int64_t queries, int64_t keys, int64_t width)
        : handle_(make_handle(), cudnnDestroy),
          plan_(descriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR)),
          scale_(1.0f / std::sqrt(static_cast<float>(width))) {
        auto make = [&](int64_t uid, int64_t tokens) {
            return tensor(uid, {1, heads, tokens, width},
                          {heads * tokens * width, tokens * width, width, 1}, CUDNN_DATA_BFLOAT16);
        };
        auto q = make(1, queries);
        auto k = make(2, keys);
        auto v = make(3, keys);
        auto o = make(4, queries);
        auto s = tensor(5, {1, 1, 1, 1}, {1, 1, 1, 1}, CUDNN_DATA_FLOAT, true);
        auto op = descriptor(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
        set(op, CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, q.get());
        set(op, CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, k.get());
        set(op, CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, v.get());
        set(op, CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, o.get());
        set(op, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, s.get());
        check(cudnnBackendFinalize(op.get()), "SDPA finalize");
        auto graph = descriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        set(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, handle_.get());
        set(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, op.get());
        check(cudnnBackendFinalize(graph.get()), "graph finalize");
        auto heur = descriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        set(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            graph.get());
        const auto mode = CUDNN_HEUR_MODE_A;
        set(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, mode);
        check(cudnnBackendFinalize(heur.get()), "heuristics finalize");
        int64_t count{};
        check(cudnnBackendGetAttribute(heur.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                       CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr),
              "get result count");
        std::vector<Desc> configs;
        std::vector<cudnnBackendDescriptor_t> handles;
        for (int64_t i = 0; i < count; ++i) {
            configs.push_back(descriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR));
            handles.push_back(configs.back().get());
        }
        if (count == 0)
            throw std::runtime_error("no cuDNN SDPA engine");
        check(cudnnBackendGetAttribute(heur.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                       CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count,
                                       handles.data()),
              "get results");
        for (int64_t i = 0; i < count; ++i) {
            auto next = descriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
            set(next, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, handle_.get());
            set(next, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                handles[i]);
            if (cudnnBackendFinalize(next.get()) == CUDNN_STATUS_SUCCESS) {
                plan_ = std::move(next);
                break;
            }
        }
        check(cudnnBackendGetAttribute(plan_.get(), CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                       CUDNN_TYPE_INT64, 1, &count, &workspace_),
              "SDPA workspace");
        if (workspace_ < 0)
            throw std::runtime_error("Invalid cuDNN SDPA workspace size");
    }
    std::size_t workspace() const noexcept { return static_cast<std::size_t>(workspace_); }

    void compute(const void* const* input, void* output, void* workspace, cudaStream_t stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        check(cudnnSetStream(handle_.get(), stream), "set stream");
        auto pack = descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        const std::array<int64_t, 5> ids{1, 2, 3, 4, 5};
        const std::array<const void*, 5> pointers{input[0], input[1], input[2], output, &scale_};
        set(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids.size(), ids.data());
        set(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, pointers.size(),
            pointers.data());
        set(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, workspace);
        check(cudnnBackendFinalize(pack.get()), "variant finalize");
        check(cudnnBackendExecute(handle_.get(), plan_.get(), pack.get()), "SDPA enqueue");
    }

  private:
    static cudnnHandle_t make_handle() {
        if (cudnnGetVersion() < 91300)
            throw std::runtime_error("SkyReels V2 requires cuDNN 9.13 or newer");
        cudnnHandle_t result{};
        check(cudnnCreate(&result), "create cuDNN");
        return result;
    }
    std::unique_ptr<std::remove_pointer_t<cudnnHandle_t>, decltype(&cudnnDestroy)> handle_;
    Desc plan_;
    float scale_;
    int64_t workspace_{0};
    std::mutex mutex_;
};

AttentionPlanPtr make_attention_plan(int64_t heads, int64_t queries, int64_t keys, int64_t width) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
        throw std::runtime_error("Could not identify the CUDA device for SkyReels V2 attention");
    using Key = std::tuple<int, int64_t, int64_t, int64_t, int64_t>;
    static std::mutex mutex;
    static std::map<Key, AttentionPlanPtr> plans;
    const Key key{device, heads, queries, keys, width};
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto existing = plans.find(key); existing != plans.end())
        return existing->second;
    auto plan = std::make_shared<AttentionPlan>(heads, queries, keys, width);
    plans[key] = plan;
    return plan;
}

std::size_t attention_workspace(const AttentionPlan& plan) noexcept {
    return plan.workspace();
}

int enqueue_attention(AttentionPlan& plan, const void* const* inputs, void* output, void* workspace,
                      cudaStream_t stream) noexcept {
    try {
        plan.compute(inputs, output, workspace, stream);
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}

} // namespace trtmc::skyreels_v2

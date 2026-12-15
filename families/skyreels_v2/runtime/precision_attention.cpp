/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/precision_kernels.h"
#include "trtmc/bundle.h"

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cudnn.h>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <tvm/ffi/extra/c_env_api.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace trtmc::skyreels_v2 {
static_assert(CUDNN_VERSION >= 91300, "SkyReels V2 requires cuDNN 9.13 or newer");
namespace {
struct CudnnApi {
    decltype(&cudnnGetVersion) version;
    decltype(&cudnnGetErrorString) error_string;
    decltype(&cudnnCreate) create;
    decltype(&cudnnDestroy) destroy;
    decltype(&cudnnSetStream) set_stream;
    decltype(&cudnnBackendCreateDescriptor) create_descriptor;
    decltype(&cudnnBackendDestroyDescriptor) destroy_descriptor;
    decltype(&cudnnBackendSetAttribute) set_attribute;
    decltype(&cudnnBackendGetAttribute) get_attribute;
    decltype(&cudnnBackendFinalize) finalize;
    decltype(&cudnnBackendExecute) execute;
};

template <typename Function>
Function cudnn_symbol(void* library, const char* name) {
    dlerror();
    auto* address = dlsym(library, name);
    if (const char* error = dlerror())
        throw std::runtime_error(std::string("cannot resolve ") + name + ": " + error);
    return reinterpret_cast<Function>(address);
}

std::filesystem::path object_directory(const void* symbol) {
    Dl_info info{};
    if (dladdr(symbol, &info) != 0 && info.dli_fname)
        return std::filesystem::path(info.dli_fname).parent_path();
    return {};
}

void preload_nvrtc_builtins(const std::filesystem::path& cudnn_dir) {
    const auto cuda_major = std::to_string(CUDART_VERSION / 1000);
    const auto nvrtc_name = "libnvrtc.so." + cuda_major;
    auto* nvrtc = dlopen(nvrtc_name.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!nvrtc && cudnn_dir.is_absolute()) {
        const auto wheel_lib = cudnn_dir.parent_path().parent_path() / ("cu" + cuda_major) / "lib";
        nvrtc = dlopen((wheel_lib / nvrtc_name).c_str(), RTLD_LAZY | RTLD_LOCAL);
    }
    if (!nvrtc)
        return;

    // NVRTC loads its matching builtins by basename. Anchor that lookup to
    // the selected NVRTC library when its wheel directory is outside RUNPATH.
    using Version = int (*)(int*, int*);
    auto version = reinterpret_cast<Version>(dlsym(nvrtc, "nvrtcGetVersion"));
    int major = 0;
    int minor = 0;
    if (version && version(&major, &minor) == 0) {
        const auto directory = object_directory(reinterpret_cast<const void*>(version));
        const auto builtins =
            "libnvrtc-builtins.so." + std::to_string(major) + "." + std::to_string(minor);
        if (directory.is_absolute())
            dlopen((directory / builtins).c_str(), RTLD_LAZY | RTLD_LOCAL);
    }
    // NVRTC and its builtins are used by cuDNN's cached execution plans.
}

CudnnApi load_cudnn() {
    constexpr char soname[] = "libcudnn.so.9";
    const std::filesystem::path wheel_library = "nvidia/cudnn/lib/libcudnn.so.9";
    std::vector<std::filesystem::path> candidates{soname};
    std::array<char, PATH_MAX> executable{};
    const auto size = readlink("/proc/self/exe", executable.data(), executable.size());
    std::filesystem::path executable_dir;
    if (size > 0 && static_cast<std::size_t>(size) < executable.size())
        executable_dir = std::filesystem::path(std::string(executable.data(), size)).parent_path();
    const auto core_dir = object_directory(reinterpret_cast<const void*>(&trtmc::InspectBundle));
    const auto ffi_dir = object_directory(reinterpret_cast<const void*>(&TVMFFIEnvGetStream));
    for (const auto& directory : {executable_dir, core_dir, ffi_dir}) {
        if (directory.is_absolute())
            candidates.push_back(directory.parent_path().parent_path() / wheel_library);
    }
    for (const auto& directory : {executable_dir, core_dir}) {
        if (directory.is_absolute())
            candidates.push_back(directory / wheel_library);
    }

    std::string failures;
    for (const auto& candidate : candidates) {
        std::unique_ptr<void, decltype(&dlclose)> library(
            dlopen(candidate.c_str(), RTLD_LAZY | RTLD_LOCAL), dlclose);
        if (!library) {
            const char* error = dlerror();
            failures +=
                "\n  " + candidate.string() + ": " + (error ? error : "unknown loader error");
            continue;
        }
        try {
            CudnnApi api{
                cudnn_symbol<decltype(&cudnnGetVersion)>(library.get(), "cudnnGetVersion"),
                cudnn_symbol<decltype(&cudnnGetErrorString)>(library.get(), "cudnnGetErrorString"),
                cudnn_symbol<decltype(&cudnnCreate)>(library.get(), "cudnnCreate"),
                cudnn_symbol<decltype(&cudnnDestroy)>(library.get(), "cudnnDestroy"),
                cudnn_symbol<decltype(&cudnnSetStream)>(library.get(), "cudnnSetStream"),
                cudnn_symbol<decltype(&cudnnBackendCreateDescriptor)>(
                    library.get(), "cudnnBackendCreateDescriptor"),
                cudnn_symbol<decltype(&cudnnBackendDestroyDescriptor)>(
                    library.get(), "cudnnBackendDestroyDescriptor"),
                cudnn_symbol<decltype(&cudnnBackendSetAttribute)>(library.get(),
                                                                  "cudnnBackendSetAttribute"),
                cudnn_symbol<decltype(&cudnnBackendGetAttribute)>(library.get(),
                                                                  "cudnnBackendGetAttribute"),
                cudnn_symbol<decltype(&cudnnBackendFinalize)>(library.get(),
                                                              "cudnnBackendFinalize"),
                cudnn_symbol<decltype(&cudnnBackendExecute)>(library.get(), "cudnnBackendExecute"),
            };
            if (api.version() < 91300)
                throw std::runtime_error("cuDNN 9.13 or newer is required");
            preload_nvrtc_builtins(object_directory(reinterpret_cast<const void*>(api.version)));
            // Cached attention plans use these entry points until process exit.
            library.release();
            return api;
        } catch (const std::runtime_error& error) {
            failures += "\n  " + candidate.string() + ": " + error.what();
        }
    }
    throw std::runtime_error("SkyReels V2 could not load cuDNN 9.13 or newer:" + failures);
}

const CudnnApi& cudnn() {
    static std::once_flag initialized;
    static std::optional<CudnnApi> api;
    std::call_once(initialized, [] { api.emplace(load_cudnn()); });
    return *api;
}

void check(cudnnStatus_t status, const char* operation) {
    if (status != CUDNN_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: %s\n", operation, cudnn().error_string(status));
        throw std::runtime_error(operation);
    }
}

using Desc = std::unique_ptr<void, decltype(&cudnnBackendDestroyDescriptor)>;
Desc descriptor(cudnnBackendDescriptorType_t type) {
    cudnnBackendDescriptor_t result{};
    check(cudnn().create_descriptor(type, &result), "create descriptor");
    return Desc(result, cudnn().destroy_descriptor);
}

template <typename T>
void set(const Desc& desc, cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
         int64_t count, const T* values) {
    check(cudnn().set_attribute(desc.get(), name, type, count, values), "set attribute");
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
    check(cudnn().finalize(result.get()), "tensor finalize");
    return result;
}

} // namespace

class AttentionPlan {
  public:
    AttentionPlan(int64_t heads, int64_t queries, int64_t keys, int64_t width)
        : handle_(make_handle(), cudnn().destroy), plan_(nullptr, cudnn().destroy_descriptor),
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
        check(cudnn().finalize(op.get()), "SDPA finalize");
        auto graph = descriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        set(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, handle_.get());
        set(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, op.get());
        check(cudnn().finalize(graph.get()), "graph finalize");
        auto heur = descriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        set(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            graph.get());
        const auto mode = CUDNN_HEUR_MODE_A;
        set(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, mode);
        check(cudnn().finalize(heur.get()), "heuristics finalize");
        int64_t count{};
        check(cudnn().get_attribute(heur.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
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
        check(cudnn().get_attribute(heur.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count, handles.data()),
              "get results");
        for (int64_t i = 0; i < count; ++i) {
            auto next = descriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
            set(next, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, handle_.get());
            set(next, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                handles[i]);
            if (cudnn().finalize(next.get()) == CUDNN_STATUS_SUCCESS) {
                plan_ = std::move(next);
                break;
            }
        }
        if (!plan_)
            throw std::runtime_error("no cuDNN SDPA engine could be finalized");
        check(cudnn().get_attribute(plan_.get(), CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                    CUDNN_TYPE_INT64, 1, &count, &workspace_),
              "SDPA workspace");
        if (workspace_ < 0)
            throw std::runtime_error("Invalid cuDNN SDPA workspace size");
    }
    std::size_t workspace() const noexcept { return static_cast<std::size_t>(workspace_); }

    void compute(const void* const* input, void* output, void* workspace, cudaStream_t stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        check(cudnn().set_stream(handle_.get(), stream), "set stream");
        auto pack = descriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        const std::array<int64_t, 5> ids{1, 2, 3, 4, 5};
        const std::array<const void*, 5> pointers{input[0], input[1], input[2], output, &scale_};
        set(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids.size(), ids.data());
        set(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, pointers.size(),
            pointers.data());
        set(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, workspace);
        check(cudnn().finalize(pack.get()), "variant finalize");
        check(cudnn().execute(handle_.get(), plan_.get(), pack.get()), "SDPA enqueue");
    }

  private:
    static cudnnHandle_t make_handle() {
        cudnnHandle_t result{};
        check(cudnn().create(&result), "create cuDNN");
        return result;
    }
    std::unique_ptr<std::remove_pointer_t<cudnnHandle_t>, decltype(&cudnnDestroy)> handle_;
    Desc plan_;
    float scale_;
    int64_t workspace_{0};
    std::mutex mutex_;
};

AttentionPlanPtr make_attention_plan(int64_t heads, int64_t queries, int64_t keys, int64_t width) {
    if (heads <= 0 || queries <= 0 || keys <= 0 || width <= 0 ||
        queries > std::numeric_limits<int64_t>::max() / width / heads ||
        keys > std::numeric_limits<int64_t>::max() / width / heads)
        throw std::invalid_argument("Invalid SkyReels V2 attention dimensions");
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

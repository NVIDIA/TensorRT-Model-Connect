/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// TrtBackend: IBackend implementation for standard TensorRT.
// Compiled into libtrtmc_backend_trt.so. Links libnvinfer.so.

#include "trtmc/runtime/trt_backend.h"

#include "runtime/primitives/cuda_common.h"
#include "runtime/tensorrt/trt_logger.h"
#include "trt_activation_arena.h"
#include "trt_module_impl.h"

#include <NvInfer.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace trtmc {

namespace {

void keep_backend_resources(ITrtModule& module,
                            const std::shared_ptr<nvinfer1::ICudaEngine>& engine,
                            const std::shared_ptr<void>& stream_owner,
                            const std::shared_ptr<void>& distributed_owner) {
    module.keep_alive(engine);
    if (stream_owner)
        module.keep_alive(stream_owner);
    if (distributed_owner)
        module.keep_alive(distributed_owner);
}

std::vector<char> read_plan_section(const char* path, std::uint64_t offset, std::uint64_t size) {
    if (path == nullptr || !*path || size == 0 ||
        size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        size > std::numeric_limits<size_t>::max())
        throw std::invalid_argument("[trtmc] Invalid TRT plan section");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff end = file.tellg();
    if (end < 0 || offset > static_cast<std::uint64_t>(end) ||
        size > static_cast<std::uint64_t>(end) - offset)
        throw std::invalid_argument("[trtmc] TRT plan section is outside its file");
    std::vector<char> plan(static_cast<size_t>(size));
    file.seekg(static_cast<std::streamoff>(offset));
    if (!file.read(plan.data(), static_cast<std::streamsize>(size)))
        throw std::runtime_error("[trtmc] Failed to read the complete TRT plan section");
    return plan;
}

} // namespace

class TrtBackend final : public IBackend {
  public:
    TrtBackend() : runtime_(create_trt_runtime()) {
        if (!runtime_)
            throw std::runtime_error("[trtmc] Failed to create TRT runtime");
    }

    std::unique_ptr<ITrtModule> create_module(const void* plan_data, size_t plan_size,
                                              const ModuleCreateOptions& options) override {
        return create_module_impl(plan_data, plan_size, options, {});
    }

    std::unique_ptr<ITrtModule>
    create_module_prebound(const void* plan_data, size_t plan_size,
                           const ModuleCreateOptions& options,
                           const std::vector<ModuleExternalBinding>& external_bindings) override {
        if (external_bindings.empty())
            throw std::invalid_argument("[trtmc] External I/O prebindings must not be empty");
        return create_module_impl(plan_data, plan_size, options, external_bindings);
    }

    std::unique_ptr<ITrtModule> create_module_from_file(
        const char* path, std::uint64_t offset, std::uint64_t size,
        const ModuleCreateOptions& options, const std::vector<ModuleExternalBinding>& bindings,
        std::int64_t weight_budget, bool retain_engine, bool serial_execution_context) override {
        if (retain_engine || weight_budget != -1)
            throw std::invalid_argument("[trtmc] Standard TRT file plans do not support engine "
                                        "retention or a weight streaming budget");
        validate_serial_execution_context(options, serial_execution_context);
        auto plan = read_plan_section(path, offset, size);
        auto arena =
            serial_execution_context ? activation_arenas_.for_stream(options.stream) : nullptr;
        return create_module_impl(plan.data(), plan.size(), options, bindings, std::move(arena));
    }

    BackendDualProfileModules
    create_dual_profile_modules(const void* plan_data, size_t plan_size,
                                const ModuleCreateOptions& options) override {
        auto* engine_raw = deserialize(plan_data, plan_size);
        if (!engine_raw)
            throw std::runtime_error("[trtmc] Failed to deserialize engine (TRT)");
        std::shared_ptr<nvinfer1::ICudaEngine> engine(engine_raw,
                                                      [](nvinfer1::ICudaEngine* p) { delete p; });

        cudaStream_t stream = options.stream;
        std::shared_ptr<void> stream_owner;
        if (!stream) {
            auto owned = std::make_shared<CudaStream>();
            if (!owned->ok())
                throw std::runtime_error("[trtmc] Failed to create CUDA stream");
            stream = owned->get();
            stream_owner = owned;
        }

        const int32_t nprofiles = engine->getNbOptimizationProfiles();
        auto make_ctx_module = [&](int32_t profile_idx) -> std::unique_ptr<ITrtModule> {
            auto* ctx = engine->createExecutionContext();
            if (!ctx)
                throw std::runtime_error("[trtmc] Failed to create TRT execution context");
            auto mod = std::make_unique<TrtModuleImpl>(engine.get(), ctx, stream, profile_idx,
                                                       options.distributed_communicator);
            if (!mod->ok())
                throw std::runtime_error("[trtmc] TrtModuleImpl creation failed");
            keep_backend_resources(*mod, engine, stream_owner, options.distributed_owner);
            return mod;
        };

        BackendDualProfileModules out;
        if (nprofiles < 2)
            throw std::runtime_error("[trtmc] Dual-profile engine requires two profiles");
        out.prefill = make_ctx_module(0);
        out.decode = make_ctx_module(1);
        return out;
    }

    const char* name() const override { return "trt"; }

  private:
    // TensorRT allocates engine weights with cudaMallocAsync from the device's current pool; on
    // Thor the default pool stops at a third of the memory (see use_full_size_mem_pool).
    nvinfer1::ICudaEngine* deserialize(const void* plan_data, size_t plan_size) {
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess)
            use_full_size_mem_pool(device);
        return runtime_->deserializeCudaEngine(plan_data, plan_size);
    }

    std::unique_ptr<ITrtModule>
    create_module_impl(const void* plan_data, size_t plan_size, const ModuleCreateOptions& options,
                       const std::vector<ModuleExternalBinding>& external_bindings,
                       std::shared_ptr<ITrtActivationArena> activation_arena = {}) {
        auto engine = std::shared_ptr<nvinfer1::ICudaEngine>(deserialize(plan_data, plan_size));
        if (!engine)
            throw std::runtime_error("[trtmc] Failed to deserialize engine (TRT)");

        cudaStream_t stream = options.stream;
        std::shared_ptr<void> stream_owner;
        if (!stream) {
            auto owned = std::make_shared<CudaStream>();
            if (!owned->ok())
                throw std::runtime_error("[trtmc] Failed to create CUDA stream");
            stream = owned->get();
            stream_owner = owned;
        }

        const auto strategy = activation_arena
                                  ? nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED
                                  : nvinfer1::ExecutionContextAllocationStrategy::kSTATIC;
        auto ctx =
            std::unique_ptr<nvinfer1::IExecutionContext>(engine->createExecutionContext(strategy));
        if (!ctx)
            throw std::runtime_error("[trtmc] Failed to create TRT execution context");
        const auto activation_bytes =
            activation_arena ? engine->getDeviceMemorySizeForProfileV2(options.optimization_profile)
                             : 0;
        auto module = std::make_unique<TrtModuleImpl>(
            engine.get(), ctx.get(), stream, options.optimization_profile,
            options.distributed_communicator, external_bindings, false, activation_arena,
            activation_bytes);
        (void)ctx.release();
        if (!module->ok())
            throw std::runtime_error("[trtmc] TrtModuleImpl creation failed");
        keep_backend_resources(*module, engine, stream_owner, options.distributed_owner);
        return module;
    }
    TrtActivationArenas activation_arenas_{"trt"};
    TrtUniquePtr<nvinfer1::IRuntime> runtime_;
};

} // namespace trtmc

extern "C" trtmc::IBackend* trtmc_create_backend() {
    try {
        return new trtmc::TrtBackend();
    } catch (const std::exception& e) {
        std::cerr << "[trtmc] TRT backend init failed: " << e.what() << std::endl;
        return nullptr;
    }
}

extern "C" void trtmc_destroy_backend(trtmc::IBackend* b) {
    delete b;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trt_module_impl.h"

#include "runtime/primitives/trt_common.h"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace trtmc {

namespace {

void check_io_status(cudaError_t status, const char* operation, const std::string& name) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("TensorRT ") + operation + " failed for " + name +
                                 ": " + cudaGetErrorString(status));
}

bool engine_has_io_tensor(nvinfer1::ICudaEngine* engine, const std::string& expected_name) {
    for (int32_t index = 0; index < engine->getNbIOTensors(); ++index) {
        const char* name = engine->getIOTensorName(index);
        if (name != nullptr && expected_name == name)
            return true;
    }
    return false;
}

void allocate_host_output_staging(
    std::unordered_map<std::string, std::vector<uint8_t>>& host_output_staging,
    const std::string& name, std::size_t nbytes, bool is_external) {
    if (nbytes > 0 && !is_external)
        host_output_staging[name].resize(nbytes);
}

// One arena is shared only by explicitly marked contexts on one CUDA stream.
// Context creation records each profile upper bound. Allocation is deferred to
// the first enqueue, after that context has received its request shapes. Each
// serial context caches its shape-sized requirement until its input shapes
// change, so repeated forwards avoid repartitioning activation memory.
class TrtActivationArena final : public ITrtActivationArena {
  public:
    TrtActivationArena(int device, cudaStream_t stream, const char* backend)
        : device_(device), stream_(stream), backend_(backend) {}

    ~TrtActivationArena() override {
        if (memory_ == nullptr)
            return;
        int previous_device = -1;
        const bool restore_device = cudaGetDevice(&previous_device) == cudaSuccess &&
                                    previous_device >= 0 && previous_device != device_;
        if (restore_device && cudaSetDevice(device_) != cudaSuccess)
            return;
        (void)cudaStreamSynchronize(stream_);
        if (memory_)
            (void)cudaFree(memory_);
        if (restore_device)
            (void)cudaSetDevice(previous_device);
    }

    void attach(nvinfer1::IExecutionContext* context, cudaStream_t stream,
                std::int64_t required_bytes) override {
        if (context == nullptr)
            throw std::invalid_argument("[trtmc] Cannot attach a null TensorRT execution context");
        if (stream == nullptr || stream != stream_)
            throw std::invalid_argument("[trtmc] TensorRT activation arena stream mismatch");
        if (required_bytes < 0 ||
            static_cast<std::uint64_t>(required_bytes) >
                static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::overflow_error("[trtmc] TensorRT activation memory requirement is invalid");
        }
        require_current_device();

        std::lock_guard<std::mutex> lock(mutex_);
        if (contexts_.count(context) != 0)
            throw std::logic_error(
                "[trtmc] TensorRT execution context is already attached to an arena");
        contexts_.emplace(context, required_bytes);
        required_bytes_ = std::max(required_bytes_, required_bytes);
    }

    void begin_enqueue(nvinfer1::IExecutionContext* context) override {
        mutex_.lock();
        try {
            require_current_device();
            const auto found = contexts_.find(context);
            if (found == contexts_.end()) {
                throw std::logic_error(
                    "[trtmc] TensorRT execution context is not attached to its activation arena");
            }
            auto shaped = shaped_requirements_.find(context);
            if (shaped == shaped_requirements_.end()) {
                const std::int64_t requested = shaped_requirement(*context, found->second);
                shaped = shaped_requirements_.emplace(context, requested).first;
            }
            ensure_capacity_locked(shaped->second);
            // setDeviceMemoryV2 has no status return. Rebind on every enqueue
            // because a later serial context may have raised the arena's
            // high-water mark and replaced its allocation.
            context->setDeviceMemoryV2(memory_, capacity_bytes_);
        } catch (...) {
            mutex_.unlock();
            throw;
        }
    }

    void end_enqueue() noexcept override { mutex_.unlock(); }

    void invalidate_shapes(nvinfer1::IExecutionContext* context) override {
        std::lock_guard<std::mutex> lock(mutex_);
        shaped_requirements_.erase(context);
    }

    void detach(nvinfer1::IExecutionContext* context) noexcept override {
        if (context == nullptr)
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto found = contexts_.find(context);
        if (found == contexts_.end())
            return;
        // TensorRT permits the activation buffer and execution context to be
        // released only after the enqueued work completes.
        const cudaError_t status = cudaStreamSynchronize(stream_);
        if (status != cudaSuccess) {
            std::cerr << "[trtmc] Failed to synchronize shared TensorRT activation memory during "
                         "context teardown: "
                      << cudaGetErrorString(status) << '\n';
        }
        contexts_.erase(found);
        shaped_requirements_.erase(context);
        if (memory_ == nullptr) {
            required_bytes_ = 0;
            for (const auto& [attached_context, attached_bytes] : contexts_) {
                (void)attached_context;
                required_bytes_ = std::max(required_bytes_, attached_bytes);
            }
        }
    }

  private:
    int device_{-1};
    cudaStream_t stream_{nullptr};
    const char* backend_;
    std::mutex mutex_;
    std::unordered_map<nvinfer1::IExecutionContext*, std::int64_t> contexts_;
    std::unordered_map<nvinfer1::IExecutionContext*, std::int64_t> shaped_requirements_;
    void* memory_{nullptr};
    std::int64_t capacity_bytes_{0};
    std::int64_t required_bytes_{0};

    void require_current_device() const {
        int current_device = -1;
        const cudaError_t status = cudaGetDevice(&current_device);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("[trtmc] Failed to identify the CUDA device: ") +
                                     cudaGetErrorString(status));
        }
        if (current_device != device_)
            throw std::runtime_error("[trtmc] TensorRT activation arena CUDA device mismatch");
    }

    static std::int64_t shaped_requirement(nvinfer1::IExecutionContext& context,
                                           std::int64_t profile_upper_bound) {
        const std::size_t shaped_bytes = context.updateDeviceMemorySizeForShapes();
        // Zero reports an error (including incomplete shapes). Preserve the
        // validated profile bound as a correctness-first fallback.
        if (shaped_bytes == 0)
            return profile_upper_bound;
        if (shaped_bytes > static_cast<std::size_t>(profile_upper_bound)) {
            throw std::runtime_error(
                "[trtmc] TensorRT shape-sized activation memory exceeds the profile bound");
        }
        return static_cast<std::int64_t>(shaped_bytes);
    }

    void ensure_capacity_locked(std::int64_t requested_bytes) {
        if (requested_bytes <= capacity_bytes_)
            return;
        if (memory_ != nullptr) {
            // Serial work using the old high-water allocation is ordered on
            // this stream. Synchronize once before replacing it for a larger
            // context encountered later in the same request.
            const cudaError_t synchronize_status = cudaStreamSynchronize(stream_);
            if (synchronize_status != cudaSuccess) {
                throw std::runtime_error(
                    std::string(
                        "[trtmc] Failed to synchronize before growing the TensorRT activation "
                        "arena: ") +
                    cudaGetErrorString(synchronize_status));
            }
            const cudaError_t free_status = cudaFree(memory_);
            if (free_status != cudaSuccess) {
                throw std::runtime_error(
                    std::string(
                        "[trtmc] Failed to release the previous TensorRT activation arena: ") +
                    cudaGetErrorString(free_status));
            }
            memory_ = nullptr;
            capacity_bytes_ = 0;
        }

        const cudaError_t allocation_status =
            cudaMalloc(&memory_, static_cast<std::size_t>(requested_bytes));
        if (allocation_status != cudaSuccess) {
            memory_ = nullptr;
            throw std::runtime_error(
                std::string("[trtmc] Failed to allocate shared TensorRT activation memory (") +
                std::to_string(requested_bytes) +
                " bytes): " + cudaGetErrorString(allocation_status));
        }
        capacity_bytes_ = requested_bytes;
        std::cerr << "[trtmc." << backend_ << "_activation_arena] device=" << device_
                  << " contexts=" << contexts_.size() << " capacity_bytes=" << capacity_bytes_
                  << " profile_capacity_bytes=" << required_bytes_ << '\n';
    }
};

} // namespace

void validate_serial_execution_context(const ModuleCreateOptions& options,
                                       bool serial_execution_context) {
    if (!serial_execution_context)
        return;
    if (options.stream == nullptr) {
        throw std::invalid_argument(
            "[trtmc] Shared TensorRT activation memory requires an explicit CUDA stream");
    }
    if (options.cuda_graphs) {
        throw std::invalid_argument(
            "[trtmc] Shared TensorRT activation memory is incompatible with CUDA graph capture");
    }
}

std::shared_ptr<ITrtActivationArena> TrtActivationArenas::for_stream(cudaStream_t stream) {
    int device = -1;
    const cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("[trtmc] Failed to identify the CUDA device: ") +
                                 cudaGetErrorString(status));
    }

    const auto key = std::make_pair(device, reinterpret_cast<std::uintptr_t>(stream));
    std::lock_guard<std::mutex> lock(activation_arenas_mutex_);
    const auto found = activation_arenas_.find(key);
    if (found != activation_arenas_.end()) {
        if (auto arena = found->second.lock())
            return arena;
        activation_arenas_.erase(found);
    }
    auto arena = std::make_shared<TrtActivationArena>(device, stream, backend_);
    activation_arenas_.emplace(key, arena);
    return arena;
}

// --- DType conversion ---

DType TrtModuleImpl::from_trt_dtype(nvinfer1::DataType dt) {
    switch (dt) {
    case nvinfer1::DataType::kFLOAT:
        return DType::kFloat32;
    case nvinfer1::DataType::kHALF:
        return DType::kFloat16;
    case nvinfer1::DataType::kBF16:
        return DType::kBFloat16;
    case nvinfer1::DataType::kINT32:
        return DType::kInt32;
    case nvinfer1::DataType::kINT64:
        return DType::kInt64;
    case nvinfer1::DataType::kINT8:
        return DType::kInt8;
    case nvinfer1::DataType::kFP8:
        return DType::kFloat8E4M3;
    default:
        return DType::kFloat32;
    }
}

void TrtModuleImpl::validate_io_tensor_format(nvinfer1::DataType dtype,
                                              nvinfer1::TensorFormat format) {
    // Tensor views and uploads describe packed elements, not padded/vectorized
    // layouts. Reject those FP8 layouts rather than under-allocate their buffers.
    if (dtype == nvinfer1::DataType::kFP8 && format != nvinfer1::TensorFormat::kLINEAR)
        throw std::invalid_argument("FP8 engine I/O requires TensorRT kLINEAR format");
}

// --- Construction ---

TrtModuleImpl::TrtModuleImpl(nvinfer1::ICudaEngine* engine, nvinfer1::IExecutionContext* ctx,
                             cudaStream_t stream, int32_t profile_idx,
                             void* distributed_communicator,
                             const std::vector<ModuleExternalBinding>& external_bindings,
                             bool backend_managed_cuda_graph,
                             std::shared_ptr<ITrtActivationArena> activation_arena,
                             std::int64_t activation_memory_bytes)
    : engine_(engine), ctx_(ctx), stream_(stream), profile_idx_(profile_idx),
      distributed_communicator_(distributed_communicator),
      activation_arena_(std::move(activation_arena)),
      backend_managed_cuda_graph_(backend_managed_cuda_graph) {
    if (!ctx_)
        return;
    try {
        // Validate the selected profile before either external prebinding or
        // internally owned buffers can use logical-shape allocation sizes.
        for (int32_t index = 0; index < engine->getNbIOTensors(); ++index) {
            const char* name = engine->getIOTensorName(index);
            if (name != nullptr)
                validate_io_tensor_format(engine->getTensorDataType(name),
                                          engine->getTensorFormat(name, profile_idx_));
        }
        initialize_module(engine, external_bindings, activation_memory_bytes);
    } catch (const std::exception& error) {
        std::cerr << "[trt_module] Module initialization failed: " << error.what() << '\n';
        cleanup_failed_initialization();
    } catch (...) {
        std::cerr << "[trt_module] Module initialization failed\n";
        cleanup_failed_initialization();
    }
}

void TrtModuleImpl::initialize_module(nvinfer1::ICudaEngine* engine,
                                      const std::vector<ModuleExternalBinding>& external_bindings,
                                      std::int64_t activation_memory_bytes) {
    cuda_graph_ = std::make_unique<CudaGraphExec>();
    discover_tensor_aliases(engine);
    validate_initial_external_bindings(engine, external_bindings);
    if (!attach_distributed_communicator())
        throw std::runtime_error("failed to attach the distributed communicator");
    select_optimization_profile();
    if (activation_arena_)
        activation_arena_->attach(ctx_, stream_, activation_memory_bytes);
    allocate_buffers(engine);
}

void TrtModuleImpl::select_optimization_profile() {
    if (profile_idx_ <= 0)
        return;
    if (!ctx_->setOptimizationProfileAsync(profile_idx_, stream_))
        throw std::runtime_error("failed to select the optimization profile");
    const cudaError_t status = cudaStreamSynchronize(stream_);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("failed to synchronize the optimization ") +
                                 "profile selection: " + cudaGetErrorString(status));
    }
}

void TrtModuleImpl::cleanup_failed_initialization() noexcept {
    try {
        free_buffers();
    } catch (...) {
    }
    destroy_execution_context();
}

void TrtModuleImpl::discover_tensor_aliases(nvinfer1::ICudaEngine* engine) {
    for (int32_t index = 0; index < engine->getNbIOTensors(); ++index) {
        const char* raw_output_name = engine->getIOTensorName(index);
        if (raw_output_name == nullptr ||
            engine->getTensorIOMode(raw_output_name) != nvinfer1::TensorIOMode::kOUTPUT) {
            continue;
        }
        const char* raw_input_name = engine->getAliasedInputTensor(raw_output_name);
        if (raw_input_name == nullptr)
            continue;
        if (!engine_has_io_tensor(engine, raw_input_name) ||
            engine->getTensorIOMode(raw_input_name) != nvinfer1::TensorIOMode::kINPUT) {
            throw std::invalid_argument("Aliased output '" + std::string(raw_output_name) +
                                        "' refers to invalid input '" +
                                        std::string(raw_input_name) + "'");
        }
        const std::string output_name(raw_output_name);
        const std::string input_name(raw_input_name);
        alias_input_by_output_.emplace(output_name, input_name);
        alias_outputs_by_input_[input_name].push_back(output_name);
        alias_groups_ready_ = false;
    }
}

nvinfer1::Dims TrtModuleImpl::initial_external_binding_dims(nvinfer1::ICudaEngine* engine,
                                                            const std::string& name) const {
    auto dims = engine->getTensorShape(name.c_str());
    if (dims_are_dynamic(dims)) {
        if (engine->getTensorIOMode(name.c_str()) != nvinfer1::TensorIOMode::kINPUT)
            throw std::invalid_argument("dynamic output prebinding is unsupported: " + name);
        if (profile_idx_ < 0 || engine->getNbOptimizationProfiles() <= profile_idx_)
            throw std::invalid_argument("dynamic tensor has no selected optimization profile: " +
                                        name);
        dims =
            engine->getProfileShape(name.c_str(), profile_idx_, nvinfer1::OptProfileSelector::kMAX);
        if (!dims_are_resolved(dims))
            throw std::invalid_argument("prebinding requires a bounded input profile: " + name);
    }
    return dims;
}

void TrtModuleImpl::validate_initial_external_bindings(
    nvinfer1::ICudaEngine* engine, const std::vector<ModuleExternalBinding>& external_bindings) {
    for (const auto& binding : external_bindings) {
        validate_initial_external_binding_identity(engine, binding);
        const auto required_bytes = initial_external_binding_required_bytes(engine, binding);
        validate_external_binding_capacity(binding.tensor_name, binding.capacity_bytes,
                                           required_bytes);
        initial_external_bindings_.emplace(binding.tensor_name, binding.device_ptr);
        initial_external_binding_capacities_.emplace(binding.tensor_name, binding.capacity_bytes);
    }
}

void TrtModuleImpl::validate_initial_external_binding_identity(
    nvinfer1::ICudaEngine* engine, const ModuleExternalBinding& binding) const {
    if (binding.tensor_name.empty())
        throw std::invalid_argument("tensor name must not be empty");
    if (binding.device_ptr == nullptr)
        throw std::invalid_argument("buffer for '" + binding.tensor_name + "' is null");
    if (initial_external_bindings_.count(binding.tensor_name) != 0)
        throw std::invalid_argument("duplicate tensor '" + binding.tensor_name + "'");
    if (!engine_has_io_tensor(engine, binding.tensor_name))
        throw std::invalid_argument("unknown tensor '" + binding.tensor_name + "'");
    if (alias_input_by_output_.count(binding.tensor_name) != 0 ||
        alias_outputs_by_input_.count(binding.tensor_name) != 0) {
        throw std::invalid_argument("TensorRT alias tensor '" + binding.tensor_name +
                                    "' must be bound after module creation");
    }
}

std::size_t
TrtModuleImpl::initial_external_binding_required_bytes(nvinfer1::ICudaEngine* engine,
                                                       const ModuleExternalBinding& binding) const {
    const auto declared = engine->getTensorShape(binding.tensor_name.c_str());
    // A serial context validates the output at its profile maximum after all input shapes
    // have been set. All other contexts retain the standard static-output rule.
    if (activation_arena_ && dims_are_dynamic(declared) &&
        engine->getTensorIOMode(binding.tensor_name.c_str()) == nvinfer1::TensorIOMode::kOUTPUT)
        return 0;
    const auto dims = initial_external_binding_dims(engine, binding.tensor_name);
    std::vector<int64_t> shape;
    return compute_alloc_bytes(
        dims, from_trt_dtype(engine->getTensorDataType(binding.tensor_name.c_str())), shape);
}

void TrtModuleImpl::validate_external_binding_capacity(const std::string& name,
                                                       std::size_t available,
                                                       std::size_t required) {
    if (required > 0 && available < required) {
        throw std::invalid_argument("buffer for '" + name + "' has " + std::to_string(available) +
                                    " bytes; expected at least " + std::to_string(required));
    }
}

bool TrtModuleImpl::attach_initial_external_binding(const std::string& name, BufferEntry& entry) {
    const auto external = initial_external_bindings_.find(name);
    if (external == initial_external_bindings_.end())
        return false;
    const auto capacity = initial_external_binding_capacities_.find(name);
    const auto available =
        capacity == initial_external_binding_capacities_.end() ? std::size_t{0} : capacity->second;
    validate_external_binding_capacity(name, available, entry.nbytes);
    entry.d_ptr = external->second;
    entry.is_external = true;
    return true;
}

void TrtModuleImpl::assign_initial_input_storage(const std::string& name, BufferEntry& entry) {
    if (attach_initial_external_binding(name, entry))
        return;
    if (entry.is_dynamic || !should_allocate_input(name, entry.nbytes))
        return;
    void* allocation = nullptr;
    if (cudaMalloc(&allocation, entry.nbytes) == cudaSuccess) {
        entry.d_ptr = allocation;
        cudaMemsetAsync(entry.d_ptr, 0, entry.nbytes, stream_);
    }
}

void TrtModuleImpl::assign_initial_output_storage(const std::string& name, BufferEntry& entry) {
    if (attach_initial_external_binding(name, entry) || entry.nbytes == 0 || entry.lazy_output)
        return;
    if (cudaMalloc(&entry.d_ptr, entry.nbytes) != cudaSuccess) {
        entry.d_ptr = nullptr;
        return;
    }
    cudaMemsetAsync(entry.d_ptr, 0, entry.nbytes, stream_);
}

void TrtModuleImpl::bind_external(const std::string& name, void* ptr,
                                  const std::vector<int64_t>& shape) {
    bind_external(name, ptr);
    if (shape.empty())
        return;
    auto it = buffers_.find(name);
    if (it == buffers_.end())
        return;
    update_dynamic_shape(name, it->second, shape);
}

int32_t TrtModuleImpl::input_rank(const std::string& name) const {
    auto it = buffers_.find(name);
    if (it == buffers_.end() || !it->second.is_input)
        return 0;
    return static_cast<int32_t>(it->second.shape.size());
}

bool TrtModuleImpl::input_is_dynamic(const std::string& name) const {
    auto it = buffers_.find(name);
    return it != buffers_.end() && it->second.is_input && it->second.is_dynamic;
}

bool TrtModuleImpl::attach_distributed_communicator() {
    if (distributed_communicator_ == nullptr || ctx_ == nullptr)
        return true;
    if (ctx_->setCommunicator(distributed_communicator_))
        return true;
    std::cerr << "[trt_module] Failed to set TRT distributed communicator\n";
    return false;
}

bool TrtModuleImpl::bind_tensor_address(const std::string& name, const BufferEntry& entry) {
    if (!ctx_ || !entry.d_ptr)
        return false;
    const bool ok = entry.is_input ? ctx_->setInputTensorAddress(name.c_str(), entry.d_ptr)
                                   : ctx_->setOutputTensorAddress(name.c_str(), entry.d_ptr);
    if (!ok) {
        std::cerr << "[trt_module] Failed to bind " << (entry.is_input ? "input" : "output")
                  << " tensor address for '" << name << "'\n";
    }
    return ok;
}

void TrtModuleImpl::reset_execution_context() {
    // TensorRT execution contexts contain engine/profile/binding state, not
    // sequence-local KV or sampler state. Replacing the context here made a
    // warm request pay context creation, profile selection, synchronization,
    // dynamic-shape replay, and CUDA-graph recapture even when none changed.
    // Shape changes already invalidate CUDA graphs in update_dynamic_shape(),
    // and bind_external() updates the live context when a binding changes.
}

TrtModuleImpl::~TrtModuleImpl() {
    if (stream_failed_)
        (void)cudaStreamSynchronize(stream_);
    flush_timing_events();
    // CUDA Graphs may contain TensorRT collective launches that retain the
    // distributed communicator. Destroy the captured graph before member
    // teardown releases distributed_owner from keep_alive_.
    if (cuda_graph_)
        cuda_graph_->reset();
    auto activation_arena = activation_arena_;
    if (activation_arena && ctx_)
        activation_arena->detach(ctx_);
    free_buffers();
    delete ctx_;
    ctx_ = nullptr;
    activation_arena_.reset();
}

void TrtModuleImpl::destroy_execution_context() noexcept {
    if (activation_arena_ && ctx_)
        activation_arena_->detach(ctx_);
    delete ctx_;
    ctx_ = nullptr;
}

void TrtModuleImpl::keep_alive(std::shared_ptr<void> resource) {
    keep_alive_.push_back(std::move(resource));
}

void TrtModuleImpl::set_timing_label(std::string label) {
    timing_label_ = label.empty() ? std::string("engine") : std::move(label);
}

// --- Buffer allocation helpers ---

bool TrtModuleImpl::dims_are_resolved(const nvinfer1::Dims& dims) {
    return dims.nbDims >= 0 && !dims_are_dynamic(dims);
}

bool TrtModuleImpl::dims_are_dynamic(const nvinfer1::Dims& dims) {
    for (int32_t d = 0; d < dims.nbDims; ++d)
        if (dims.d[d] == -1)
            return true;
    return false;
}

std::vector<int64_t> TrtModuleImpl::dims_to_shape(const nvinfer1::Dims& dims) {
    std::vector<int64_t> shape;
    shape.reserve(static_cast<std::size_t>(dims.nbDims));
    for (int32_t d = 0; d < dims.nbDims; ++d)
        shape.push_back(dims.d[d]);
    return shape;
}

void TrtModuleImpl::update_dynamic_shape(const std::string& name, BufferEntry& entry,
                                         const std::vector<int64_t>& new_shape) {
    // Skip static inputs: TRT rejects setInputShape on them even when the
    // engine as a whole advertises dynamic shapes via optimization profiles.
    if (!has_dynamic_shapes_ || !entry.is_dynamic || new_shape == entry.shape)
        return;
    // Any captured CUDA graph was baked against the OLD shape; force a
    // re-capture on the next enqueue so the new shape actually takes.
    if (use_cuda_graph_)
        cuda_graph_->reset();
    nvinfer1::Dims dims;
    dims.nbDims = static_cast<int32_t>(new_shape.size());
    for (int32_t d = 0; d < dims.nbDims; ++d)
        dims.d[d] = new_shape[d];
    if (!ctx_->setInputShape(name.c_str(), dims))
        throw std::invalid_argument("TensorRT rejected dynamic shape for tensor '" + name + "'");
    entry.shape = new_shape;
    if (activation_arena_)
        activation_arena_->invalidate_shapes(ctx_);
}

std::size_t TrtModuleImpl::compute_alloc_bytes(const nvinfer1::Dims& dims, DType dtype,
                                               std::vector<int64_t>& shape_out) {
    shape_out.clear();
    std::size_t n = 1;
    for (int32_t d = 0; d < dims.nbDims; ++d) {
        int64_t dim = std::max(static_cast<int64_t>(dims.d[d]), int64_t{1});
        shape_out.push_back(dim);
        n *= static_cast<std::size_t>(dim);
    }
    return n * dtype_size(dtype);
}

void TrtModuleImpl::detect_dynamic_shapes(nvinfer1::ICudaEngine* engine, int32_t num_io) {
    has_dynamic_shapes_ = false;
    for (int32_t i = 0; i < num_io && !has_dynamic_shapes_; ++i) {
        const char* raw_name = engine->getIOTensorName(i);
        if (raw_name == nullptr)
            continue;
        const std::string name(raw_name);
        if (engine->getTensorIOMode(name.c_str()) != nvinfer1::TensorIOMode::kINPUT)
            continue;
        if (dims_are_dynamic(engine->getTensorShape(name.c_str())))
            has_dynamic_shapes_ = true;
    }
}

void TrtModuleImpl::set_dynamic_input_shapes(nvinfer1::ICudaEngine* engine, int32_t num_io,
                                             nvinfer1::OptProfileSelector selector) {
    for (int32_t i = 0; i < num_io; ++i) {
        const char* raw_name = engine->getIOTensorName(i);
        if (raw_name == nullptr)
            continue;
        const std::string name(raw_name);
        if (engine->getTensorIOMode(name.c_str()) != nvinfer1::TensorIOMode::kINPUT)
            continue;
        if (dims_are_dynamic(engine->getTensorShape(name.c_str()))) {
            auto dims = engine->getProfileShape(name.c_str(), profile_idx_, selector);
            if (!ctx_->setInputShape(name.c_str(), dims))
                throw std::runtime_error("TensorRT rejected profile input shape for '" + name +
                                         "'");
        }
    }
}

void TrtModuleImpl::allocate_single_input(nvinfer1::ICudaEngine* engine, const std::string& name,
                                          int32_t num_profiles) {
    auto trt_shape = engine->getTensorShape(name.c_str());
    auto dtype = from_trt_dtype(engine->getTensorDataType(name.c_str()));

    // Determine allocation shape (max) and initial runtime shape (opt).
    nvinfer1::Dims alloc_dims = trt_shape;
    nvinfer1::Dims init_dims = trt_shape;
    bool is_dynamic = num_profiles > 0 && dims_are_dynamic(trt_shape);

    if (is_dynamic) {
        alloc_dims =
            engine->getProfileShape(name.c_str(), profile_idx_, nvinfer1::OptProfileSelector::kMAX);
        init_dims =
            engine->getProfileShape(name.c_str(), profile_idx_, nvinfer1::OptProfileSelector::kOPT);
    }

    std::vector<int64_t> shape;
    std::size_t nbytes = compute_alloc_bytes(alloc_dims, dtype, shape);

    BufferEntry entry;
    entry.dtype = dtype;
    entry.nbytes = nbytes;
    entry.is_input = true;
    entry.is_dynamic = is_dynamic;
    entry.lazy_input = activation_arena_ && !backend_managed_cuda_graph_ && is_dynamic &&
                       should_allocate_input(name, nbytes);
    entry.shape = is_dynamic ? dims_to_shape(init_dims) : shape;

    assign_initial_input_storage(name, entry);

    if (entry.d_ptr)
        bind_tensor_address(name, entry);

    buffers_[name] = std::move(entry);

    if (is_dynamic && !ctx_->setInputShape(name.c_str(), init_dims))
        throw std::runtime_error("TensorRT rejected initial dynamic input shape for '" + name +
                                 "'");
}

void TrtModuleImpl::validate_input_profile(const std::string& name, const BufferEntry& entry,
                                           const std::vector<int64_t>& shape, DType dtype) const {
    const auto minimum =
        engine_->getProfileShape(name.c_str(), profile_idx_, nvinfer1::OptProfileSelector::kMIN);
    const auto maximum =
        engine_->getProfileShape(name.c_str(), profile_idx_, nvinfer1::OptProfileSelector::kMAX);
    if (dtype != entry.dtype || minimum.nbDims < 0 || minimum.nbDims != maximum.nbDims ||
        shape.size() != static_cast<std::size_t>(maximum.nbDims)) {
        throw std::invalid_argument("TensorRT input dtype or rank mismatch for '" + name + "'");
    }
    for (int32_t axis = 0; axis < maximum.nbDims; ++axis) {
        if (shape[axis] < minimum.d[axis] || shape[axis] > maximum.d[axis]) {
            throw std::invalid_argument("TensorRT input shape exceeds its profile for '" + name +
                                        "'");
        }
    }
}

void TrtModuleImpl::prepare_input_buffer(const std::string& name, BufferEntry& entry,
                                         const std::vector<int64_t>& shape, DType dtype) {
    if (!ctx_)
        throw std::runtime_error("TensorRT execution context is unavailable");
    if (entry.lazy_input && !entry.is_external)
        validate_input_profile(name, entry, shape, dtype);
    const auto previous_shape = entry.shape;
    update_dynamic_shape(name, entry, shape);
    try {
        ensure_input_buffer(name, entry);
    } catch (...) {
        // A failed growth must not leave a larger live shape bound to the
        // smaller, still-owned allocation from the preceding forward.
        if (entry.lazy_input && !entry.is_external) {
            try {
                update_dynamic_shape(name, entry, previous_shape);
            } catch (...) {
                destroy_execution_context();
            }
        }
        throw;
    }
}

void TrtModuleImpl::ensure_input_buffer(const std::string& name, BufferEntry& entry) {
    if (entry.is_external || !should_allocate_input(name, entry.nbytes))
        return;
    std::size_t required_bytes = entry.nbytes;
    if (entry.lazy_input) {
        required_bytes = dtype_size(entry.dtype);
        for (const auto dim : entry.shape)
            required_bytes *= static_cast<std::size_t>(std::max(dim, int64_t{1}));
        if (required_bytes > entry.nbytes)
            throw std::runtime_error("TensorRT input shape exceeds its profile capacity for '" +
                                     name + "'");
    }
    if (entry.d_ptr && (!entry.lazy_input || required_bytes <= entry.input_capacity_bytes))
        return;

    grow_buffer(name, entry, required_bytes);
}

void TrtModuleImpl::grow_buffer(const std::string& name, BufferEntry& entry,
                                std::size_t required_bytes) {
    // The previous forward may still reference this allocation. Preserve its
    // allocation and binding until a replacement has been initialized.
    if (entry.d_ptr && cudaStreamSynchronize(stream_) != cudaSuccess)
        throw std::runtime_error("Unable to synchronize TensorRT I/O growth for '" + name + "'");
    BufferEntry candidate = entry;
    candidate.d_ptr = nullptr;
    if (cudaMalloc(&candidate.d_ptr, required_bytes) != cudaSuccess)
        throw std::runtime_error("Unable to allocate TensorRT I/O buffer for '" + name + "'");
    if (cudaMemsetAsync(candidate.d_ptr, 0, required_bytes, stream_) != cudaSuccess ||
        !bind_tensor_address(name, candidate)) {
        cudaFree(candidate.d_ptr);
        throw std::runtime_error("Unable to initialize TensorRT I/O buffer for '" + name + "'");
    }
    void* const previous_ptr = entry.d_ptr;
    if (candidate.is_input)
        candidate.input_capacity_bytes = required_bytes;
    else
        candidate.output_capacity_bytes = required_bytes;
    entry = std::move(candidate);
    if (previous_ptr)
        cudaFree(previous_ptr);
}

void TrtModuleImpl::allocate_input_buffers(nvinfer1::ICudaEngine* engine, int32_t num_io,
                                           int32_t num_profiles) {
    for (int32_t i = 0; i < num_io; ++i) {
        const char* raw_name = engine->getIOTensorName(i);
        if (raw_name == nullptr)
            continue;
        const std::string name(raw_name);
        if (engine->getTensorIOMode(name.c_str()) != nvinfer1::TensorIOMode::kINPUT)
            continue;
        allocate_single_input(engine, name, num_profiles);
    }
}

void TrtModuleImpl::allocate_output_buffers(nvinfer1::ICudaEngine* engine, int32_t num_io) {
    for (int32_t i = 0; i < num_io; ++i) {
        const char* raw_name = engine->getIOTensorName(i);
        if (raw_name == nullptr)
            continue;
        const std::string name(raw_name);
        if (engine->getTensorIOMode(name.c_str()) == nvinfer1::TensorIOMode::kINPUT)
            continue;
        allocate_single_output(engine, name);
    }
}

void TrtModuleImpl::allocate_single_output(nvinfer1::ICudaEngine* engine, const std::string& name) {
    auto dtype = from_trt_dtype(engine->getTensorDataType(name.c_str()));

    // For dynamic engines, query the context for inferred output shape
    // (based on the max input shapes set by the caller).
    // For static engines, use the engine shape directly.
    nvinfer1::Dims out_dims = has_dynamic_shapes_ ? ctx_->getTensorShape(name.c_str())
                                                  : engine->getTensorShape(name.c_str());

    if (initial_external_bindings_.count(name) && !dims_are_resolved(out_dims))
        throw std::invalid_argument("prebinding requires a bounded output profile: " + name);
    std::vector<int64_t> shape;
    std::size_t nbytes = compute_alloc_bytes(out_dims, dtype, shape);

    BufferEntry entry;
    entry.shape = shape;
    entry.dtype = dtype;
    entry.nbytes = nbytes;
    entry.is_input = false;

    if (alias_input_by_output_.count(name) != 0) {
        buffers_[name] = std::move(entry);
        return;
    }

    // Only serial, non-graph contexts opt into live-shape output storage.
    // Keep MAX metadata for profile validation and external-buffer contracts.
    // Data-dependent outputs retain their existing allocation policy.
    entry.lazy_output = activation_arena_ && !backend_managed_cuda_graph_ &&
                        dims_are_dynamic(engine->getTensorShape(name.c_str())) &&
                        dims_are_resolved(out_dims);
    assign_initial_output_storage(name, entry);

    if (entry.d_ptr)
        bind_tensor_address(name, entry);

    if (!entry.lazy_output)
        allocate_host_output_staging(host_output_staging_, name, nbytes, entry.is_external);

    buffers_[name] = std::move(entry);
}

void TrtModuleImpl::ensure_output_buffers() {
    for (auto& [name, entry] : buffers_) {
        if (entry.lazy_output && !entry.is_external)
            ensure_output_buffer(name, entry);
    }
}

void TrtModuleImpl::ensure_output_buffer(const std::string& name, BufferEntry& entry) {
    const auto dims = ctx_->getTensorShape(name.c_str());
    if (!dims_are_resolved(dims))
        throw std::runtime_error("TensorRT output shape is unresolved for '" + name + "'");
    std::vector<int64_t> runtime_shape;
    const auto required_bytes = compute_alloc_bytes(dims, entry.dtype, runtime_shape);
    if (required_bytes > entry.nbytes)
        throw std::runtime_error("TensorRT output shape exceeds its profile capacity for '" + name +
                                 "'");
    if (entry.d_ptr && required_bytes <= entry.output_capacity_bytes)
        return;

    grow_buffer(name, entry, required_bytes);
}

// --- Buffer allocation ---

void TrtModuleImpl::allocate_buffers(nvinfer1::ICudaEngine* engine) {
    const int32_t num_io = engine->getNbIOTensors();
    const int32_t num_profiles = engine->getNbOptimizationProfiles();
    detect_dynamic_shapes(engine, num_io);

    // Pass 1: record selected-profile input capacity. Dynamic input storage is
    // deferred until forward; serial contexts allocate only the live shape.
    allocate_input_buffers(engine, num_io, num_profiles);

    // Pass 2: allocate output buffers. For dynamic shapes, temporarily set
    // inputs to max shapes, query inferred output shapes, then restore opt.
    if (has_dynamic_shapes_ && num_profiles > 0)
        set_dynamic_input_shapes(engine, num_io, nvinfer1::OptProfileSelector::kMAX);

    allocate_output_buffers(engine, num_io);

    if (has_dynamic_shapes_ && num_profiles > 0)
        set_dynamic_input_shapes(engine, num_io, nvinfer1::OptProfileSelector::kOPT);

    initial_external_bindings_.clear();
    initial_external_binding_capacities_.clear();
    cudaStreamSynchronize(stream_);
}

bool TrtModuleImpl::should_allocate_input(const std::string& name, std::size_t nbytes) const {
    return nbytes > 0 && alias_outputs_by_input_.count(name) == 0;
}

void TrtModuleImpl::validate_alias_outputs_exist(
    const std::vector<std::string>& output_names) const {
    for (const auto& output_name : output_names) {
        if (buffers_.count(output_name) == 0) {
            throw std::invalid_argument("Incomplete TensorRT alias group for output '" +
                                        output_name + "'");
        }
    }
}

void TrtModuleImpl::bind_alias_outputs_or_invalidate(const std::vector<std::string>& output_names,
                                                     void* ptr) {
    for (const auto& output_name : output_names) {
        auto output = buffers_.find(output_name);
        BufferEntry candidate_output = output->second;
        candidate_output.d_ptr = ptr;
        candidate_output.is_external = true;
        if (!bind_tensor_address(output_name, candidate_output)) {
            // TensorRT address updates are not transactional. Once part of a
            // group has changed, discard the context rather than risk enqueue
            // with mixed state addresses.
            if (cuda_graph_)
                cuda_graph_->reset();
            destroy_execution_context();
            throw std::runtime_error("TensorRT rejected external alias output '" + output_name +
                                     "'");
        }
    }
}

void TrtModuleImpl::reset_cuda_graph_if_rebound(void* previous_ptr, void* ptr) {
    if (previous_ptr != ptr && use_cuda_graph_)
        cuda_graph_->reset();
}

void TrtModuleImpl::bind_alias_group(const std::string& input_name, void* ptr) {
    if (ptr == nullptr)
        throw std::invalid_argument("External alias buffer for '" + input_name + "' is null");

    auto input = buffers_.find(input_name);
    const auto outputs = alias_outputs_by_input_.find(input_name);
    if (input == buffers_.end() || outputs == alias_outputs_by_input_.end()) {
        throw std::invalid_argument("Incomplete TensorRT alias group for input '" + input_name +
                                    "'");
    }
    validate_alias_outputs_exist(outputs->second);

    BufferEntry candidate_input = input->second;
    candidate_input.d_ptr = ptr;
    candidate_input.is_external = true;
    if (!bind_tensor_address(input_name, candidate_input)) {
        throw std::runtime_error("TensorRT rejected external alias input '" + input_name + "'");
    }

    bind_alias_outputs_or_invalidate(outputs->second, ptr);

    reset_cuda_graph_if_rebound(input->second.d_ptr, ptr);
    input->second.d_ptr = ptr;
    input->second.is_external = true;
    for (const auto& output_name : outputs->second) {
        auto& output = buffers_.at(output_name);
        output.d_ptr = ptr;
        output.is_external = true;
    }
    alias_groups_ready_ = false;
}

void TrtModuleImpl::validate_alias_groups_bound() const {
    for (const auto& [input_name, output_names] : alias_outputs_by_input_) {
        const auto input = buffers_.find(input_name);
        if (input == buffers_.end() || input->second.d_ptr == nullptr) {
            throw std::runtime_error("TensorRT alias input '" + input_name +
                                     "' has no external buffer");
        }
        for (const auto& output_name : output_names) {
            const auto output = buffers_.find(output_name);
            if (output == buffers_.end() || output->second.d_ptr == nullptr ||
                output->second.d_ptr != input->second.d_ptr) {
                throw std::runtime_error("TensorRT alias output '" + output_name +
                                         "' is not bound to input '" + input_name + "'");
            }
        }
    }
}

void TrtModuleImpl::free_buffers() {
    for (auto& [name, entry] : buffers_) {
        if (entry.d_ptr && !entry.is_external) {
            cudaFree(entry.d_ptr);
        }
        entry.d_ptr = nullptr;
    }
    buffers_.clear();
    host_output_staging_.clear();
    output_device_tensors_.clear();
}

// --- Forward pass (CPU → GPU → CPU) ---

TensorMap TrtModuleImpl::forward(const TensorMap& inputs) {
    forward_async(inputs);
    sync();

    // Download outputs — skip externally-bound buffers (they stay on device)
    TensorMap outputs;
    for (auto& [name, entry] : buffers_) {
        if (entry.is_input)
            continue;
        if (entry.is_external)
            continue;

        std::vector<int64_t> runtime_shape = entry.shape;
        std::size_t runtime_nbytes = entry.nbytes;
        if (has_dynamic_shapes_ && ctx_ != nullptr) {
            std::vector<int64_t> inferred_shape;
            runtime_nbytes = compute_alloc_bytes(ctx_->getTensorShape(name.c_str()), entry.dtype,
                                                 inferred_shape);
            if (runtime_nbytes <= entry.nbytes) {
                runtime_shape = std::move(inferred_shape);
            } else {
                runtime_nbytes = entry.nbytes;
            }
        }

        auto& staging = host_output_staging_[name];
        if (entry.lazy_output)
            staging.resize(runtime_nbytes);
        const auto status =
            cudaMemcpy(staging.data(), entry.d_ptr, runtime_nbytes, cudaMemcpyDeviceToHost);
        check_io_status(status, "output transfer", name);

        Tensor t;
        t.data = staging.data();
        t.shape = std::move(runtime_shape);
        t.dtype = entry.dtype;
        outputs[name] = t;
    }
    return outputs;
}

// --- Forward async ---

void TrtModuleImpl::enable_cuda_graph() {
    if (backend_managed_cuda_graph_)
        return;
    if (activation_arena_) {
        throw std::logic_error(
            "CUDA graph capture is incompatible with a shared TensorRT activation arena");
    }
    use_cuda_graph_ = true;
    cuda_graph_->reset();
}

void TrtModuleImpl::upload_host_input(const std::string& name, const Tensor& tensor,
                                      BufferEntry& entry) {
    const auto capacity =
        entry.lazy_input && !entry.is_external ? entry.input_capacity_bytes : entry.nbytes;
    auto copy_bytes = std::min(tensor.nbytes(), capacity);
    if (copy_bytes > 0 && tensor.data) {
        const auto status =
            cudaMemcpyAsync(entry.d_ptr, tensor.data, copy_bytes, cudaMemcpyHostToDevice, stream_);
        check_io_status(status, "input transfer", name);
        // A short upload must not inherit bytes from an earlier request.
        // External state and dynamically shaped buffers retain their own
        // lifetime and shape contracts.
        if (!entry.is_external && !entry.is_dynamic && copy_bytes < entry.nbytes) {
            const auto clear_status = cudaMemsetAsync(static_cast<char*>(entry.d_ptr) + copy_bytes,
                                                      0, entry.nbytes - copy_bytes, stream_);
            check_io_status(clear_status, "input padding", name);
        }
    }
}

void TrtModuleImpl::require_usable_stream() const {
    if (stream_failed_)
        throw std::runtime_error("TensorRT stream is unusable after a synchronization failure");
}

void TrtModuleImpl::forward_async(const TensorMap& inputs) {
    require_usable_stream();
    try {
        upload_host_inputs(inputs);
        execute_enqueue();
    } catch (...) {
        // Callers can release host buffers when submission fails. Wait for
        // any accepted uploads before the exception leaves this call.
        sync();
        throw;
    }
}

void TrtModuleImpl::upload_host_inputs(const TensorMap& inputs) {
    // Upload inputs H2D, updating shapes for dynamic engines
    for (const auto& [name, tensor] : inputs) {
        auto it = buffers_.find(name);
        if (it == buffers_.end())
            continue;
        auto& entry = it->second;
        if (!entry.is_input)
            continue;

        prepare_input_buffer(name, entry, tensor.shape, tensor.dtype);
        if (!entry.d_ptr)
            continue;

        upload_host_input(name, tensor, entry);
    }
}

void TrtModuleImpl::execute_enqueue() {
    if (!ctx_)
        throw std::runtime_error("TensorRT execution context is unavailable");
    if (!alias_groups_ready_) {
        validate_alias_groups_bound();
        alias_groups_ready_ = true;
    }
    if (activation_arena_)
        ensure_output_buffers();
    if (!activation_arena_) {
        record_timed_enqueue();
        return;
    }
    activation_arena_->begin_enqueue(ctx_);
    try {
        record_timed_enqueue();
    } catch (...) {
        activation_arena_->end_enqueue();
        throw;
    }
    activation_arena_->end_enqueue();
}

bool TrtModuleImpl::cuda_graph_captured() const {
    return use_cuda_graph_ && cuda_graph_->ready();
}

bool TrtModuleImpl::begin_timing_event(TimingEvent& event) {
    // Retain events only while their launches remain in flight, without
    // introducing a synchronization barrier for asynchronous callers.
    collect_timing_events(false);
    if (cudaEventCreate(&event.start) != cudaSuccess)
        return false;
    if (cudaEventCreate(&event.stop) != cudaSuccess) {
        cudaEventDestroy(event.start);
        event.start = nullptr;
        return false;
    }
    if (cudaEventRecord(event.start, stream_) == cudaSuccess)
        return true;
    cudaEventDestroy(event.start);
    cudaEventDestroy(event.stop);
    event.start = nullptr;
    event.stop = nullptr;
    return false;
}

void TrtModuleImpl::finish_timing_event(TimingEvent event) {
    if (event.start && event.stop && cudaEventRecord(event.stop, stream_) == cudaSuccess) {
        timing_events_.push_back(event);
        return;
    }
    if (event.start)
        cudaEventDestroy(event.start);
    if (event.stop)
        cudaEventDestroy(event.stop);
}

void TrtModuleImpl::launch_ready_cuda_graph() {
    if (!cuda_graph_->launch(stream_))
        throw std::runtime_error("CUDA graph launch failed");
}

void TrtModuleImpl::capture_and_launch_cuda_graph() {
    if (!cuda_graph_->begin_capture(stream_))
        throw std::runtime_error("CUDA graph capture failed to begin");
    if (!ctx_->enqueueV3(stream_)) {
        (void)cuda_graph_->end_capture(stream_);
        cuda_graph_->reset();
        throw std::runtime_error("TensorRT enqueue failed during CUDA graph capture");
    }
    if (!cuda_graph_->end_capture(stream_))
        throw std::runtime_error("CUDA graph capture failed to instantiate");
    if (!cuda_graph_->launch(stream_))
        throw std::runtime_error("CUDA graph launch failed after capture");
}

void TrtModuleImpl::enqueue_without_cuda_graph() {
    if (!ctx_->enqueueV3(stream_))
        throw std::runtime_error("TensorRT enqueue failed");
}

void TrtModuleImpl::record_timed_enqueue() {
    TimingEvent timing_event;
    const bool timing_ok = begin_timing_event(timing_event);
    try {
        if (!use_cuda_graph_)
            enqueue_without_cuda_graph();
        else if (cuda_graph_->ready())
            launch_ready_cuda_graph();
        else
            capture_and_launch_cuda_graph();
    } catch (...) {
        if (timing_ok)
            finish_timing_event(timing_event);
        throw;
    }
    if (timing_ok)
        finish_timing_event(timing_event);
}

bool TrtModuleImpl::collect_timing_event(TimingEvent& event, bool wait) {
    const auto status = wait ? cudaEventSynchronize(event.stop) : cudaEventQuery(event.stop);
    if (status == cudaErrorNotReady)
        return false;
    if (status == cudaSuccess) {
        float elapsed_ms = 0;
        if (cudaEventElapsedTime(&elapsed_ms, event.start, event.stop) == cudaSuccess) {
            timing_total_ms_ += static_cast<double>(elapsed_ms);
            ++timing_launches_;
        }
    }
    if (event.start)
        cudaEventDestroy(event.start);
    if (event.stop)
        cudaEventDestroy(event.stop);
    event = {};
    return true;
}

void TrtModuleImpl::collect_timing_events(bool wait) {
    // Launches share one stream, so an unfinished event also bounds every
    // event behind it. Avoid scanning the rest of an asynchronous backlog.
    while (!timing_events_.empty()) {
        if (!collect_timing_event(timing_events_.front(), wait))
            break;
        timing_events_.pop_front();
    }
}

void TrtModuleImpl::flush_timing_events() {
    collect_timing_events(true);
    if (timing_launches_ == 0)
        return;
    std::ostringstream line;
    line << std::fixed << std::setprecision(6) << "[trtmc.engine_timing] label=\"" << timing_label_
         << "\" execute_ms=" << timing_total_ms_ << " launches=" << timing_launches_;
    std::cerr << line.str() << '\n';
    timing_total_ms_ = 0;
    timing_launches_ = 0;
}

void TrtModuleImpl::sync() {
    const auto status = cudaStreamSynchronize(stream_);
    collect_timing_events(false);
    if (status != cudaSuccess) {
        stream_failed_ = true;
        throw std::runtime_error(std::string("TensorRT stream synchronization failed: ") +
                                 cudaGetErrorString(status));
    }
}

// --- Forward device async (GPU → GPU, no sync) ---

void TrtModuleImpl::forward_device_async(const DeviceTensorMap& inputs) {
    require_usable_stream();
    // D2D copy input DeviceTensors into our buffers
    for (const auto& [name, dt_ptr] : inputs) {
        auto it = buffers_.find(name);
        if (it == buffers_.end() || !dt_ptr)
            continue;
        auto& entry = it->second;
        if (!entry.is_input)
            continue;

        prepare_input_buffer(name, entry, dt_ptr->shape(), dt_ptr->dtype());
        if (!entry.d_ptr)
            continue;

        if (dt_ptr->data() != entry.d_ptr) {
            const auto capacity =
                entry.lazy_input && !entry.is_external ? entry.input_capacity_bytes : entry.nbytes;
            auto copy_bytes = std::min(dt_ptr->nbytes(), capacity);
            if (copy_bytes > 0) {
                cudaMemcpyAsync(entry.d_ptr, dt_ptr->data(), copy_bytes, cudaMemcpyDeviceToDevice,
                                stream_);
            }
        }
    }

    // Execute (no sync — caller will sync or run more kernels on same stream)
    execute_enqueue();
}

// --- Forward device (GPU → GPU, synchronous) ---

DeviceTensorMap TrtModuleImpl::forward_device(const DeviceTensorMap& inputs) {
    forward_device_async(inputs);
    sync();

    // Return non-owning DeviceTensor* pointers to our internal output buffers.
    // The output_device_tensors_ map is lazily populated on first call.
    DeviceTensorMap out;
    for (auto& [name, entry] : buffers_) {
        if (entry.is_input)
            continue;

        auto it = output_device_tensors_.find(name);
        if (it == output_device_tensors_.end()) {
            // Create a non-owning view. DeviceTensor constructor allocates memory,
            // so we create a placeholder and overwrite its pointer below.
            // Instead, just map the name to nullptr for now — callers use device_ptr().
        }
        out[name] = nullptr; // callers access via device_ptr(name)
    }
    return out;
}

// --- Introspection ---

std::vector<TensorInfo> TrtModuleImpl::input_info() const {
    std::vector<TensorInfo> result;
    for (const auto& [name, entry] : buffers_) {
        if (!entry.is_input)
            continue;
        TensorInfo ti;
        ti.name = name;
        ti.shape = entry.shape;
        ti.dtype = entry.dtype;
        ti.is_input = true;
        result.push_back(ti);
    }
    return result;
}

std::vector<TensorInfo> TrtModuleImpl::output_info() const {
    std::vector<TensorInfo> result;
    for (const auto& [name, entry] : buffers_) {
        if (entry.is_input)
            continue;
        TensorInfo ti;
        ti.name = name;
        ti.shape = entry.shape;
        ti.dtype = entry.dtype;
        ti.is_input = false;
        result.push_back(ti);
    }
    return result;
}

bool TrtModuleImpl::has_input(const std::string& name) const {
    auto it = buffers_.find(name);
    return it != buffers_.end() && it->second.is_input;
}

bool TrtModuleImpl::has_output(const std::string& name) const {
    auto it = buffers_.find(name);
    return it != buffers_.end() && !it->second.is_input;
}

DType TrtModuleImpl::tensor_dtype(const std::string& name) const {
    auto it = buffers_.find(name);
    if (it == buffers_.end())
        return DType::kFloat32;
    return it->second.dtype;
}

std::vector<int64_t> TrtModuleImpl::tensor_shape(const std::string& name) const {
    auto it = buffers_.find(name);
    if (it == buffers_.end())
        return {};
    return it->second.shape;
}

namespace {

nvinfer1::OptProfileSelector to_trt_selector(ProfileShapeSelector selector) {
    switch (selector) {
    case ProfileShapeSelector::kMin:
        return nvinfer1::OptProfileSelector::kMIN;
    case ProfileShapeSelector::kOpt:
        return nvinfer1::OptProfileSelector::kOPT;
    case ProfileShapeSelector::kMax:
        return nvinfer1::OptProfileSelector::kMAX;
    }
    return nvinfer1::OptProfileSelector::kOPT;
}

} // namespace

std::vector<int64_t> TrtModuleImpl::input_profile_shape(const std::string& name,
                                                        int32_t profile_idx,
                                                        ProfileShapeSelector selector) const {
    if (engine_ == nullptr || !has_input(name))
        return {};
    if (profile_idx < 0 || profile_idx >= engine_->getNbOptimizationProfiles())
        return {};
    const auto dims =
        engine_->getProfileShape(name.c_str(), profile_idx, to_trt_selector(selector));
    if (dims.nbDims < 0)
        return {};
    return dims_to_shape(dims);
}

int32_t TrtModuleImpl::optimization_profile_count() const {
    return engine_ != nullptr ? engine_->getNbOptimizationProfiles() : 0;
}

// --- Direct buffer access ---

void* TrtModuleImpl::device_ptr(const std::string& name) const {
    auto it = buffers_.find(name);
    if (it == buffers_.end())
        return nullptr;
    return it->second.d_ptr;
}

void TrtModuleImpl::bind_external(const std::string& name, void* external_device_ptr) {
    auto it = buffers_.find(name);
    if (it == buffers_.end())
        return;

    if (alias_input_by_output_.count(name) != 0) {
        throw std::invalid_argument("Bind TensorRT alias input '" +
                                    alias_input_by_output_.at(name) + "', not output '" + name +
                                    "'");
    }
    if (alias_outputs_by_input_.count(name) != 0) {
        bind_alias_group(name, external_device_ptr);
        return;
    }

    auto& entry = it->second;
    if (external_device_ptr == nullptr)
        throw std::invalid_argument("External buffer for '" + name + "' is null");
    if (external_device_ptr == entry.d_ptr)
        return;

    // Bind the candidate before changing ownership. If TensorRT rejects the
    // address, the module must retain both its previous context binding and its
    // still-live owned buffer.
    BufferEntry candidate = entry;
    candidate.d_ptr = external_device_ptr;
    candidate.is_external = true;
    if (!bind_tensor_address(name, candidate))
        throw std::runtime_error("TensorRT rejected external buffer for '" + name + "'");

    void* const previous_ptr = entry.d_ptr;
    const bool free_previous =
        previous_ptr != nullptr && !entry.is_external && previous_ptr != external_device_ptr;
    reset_cuda_graph_if_rebound(previous_ptr, external_device_ptr);
    entry = std::move(candidate);
    if (free_previous)
        cudaFree(previous_ptr);
}

} // namespace trtmc

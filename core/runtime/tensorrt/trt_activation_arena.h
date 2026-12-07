/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trt_module_impl.h"

#include <algorithm>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace trtmc {
namespace {

inline void validate_serial_execution_context(const ModuleCreateOptions& options,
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

struct ActivationArenaKey {
    int device{-1};
    cudaStream_t stream{nullptr};

    bool operator==(const ActivationArenaKey& other) const noexcept {
        return device == other.device && stream == other.stream;
    }
};

struct ActivationArenaKeyHash {
    std::size_t operator()(const ActivationArenaKey& key) const noexcept {
        const auto stream = reinterpret_cast<std::uintptr_t>(key.stream);
        return std::hash<std::uintptr_t>{}(stream) ^
               (std::hash<int>{}(key.device) + 0x9e3779b9U + (stream << 6U) + (stream >> 2U));
    }
};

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

class TrtActivationArenas {
  public:
    explicit TrtActivationArenas(const char* backend) : backend_(backend) {}

    std::shared_ptr<ITrtActivationArena> for_stream(cudaStream_t stream) {
        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("[trtmc] Failed to identify the CUDA device: ") +
                                     cudaGetErrorString(status));
        }

        const ActivationArenaKey key{device, stream};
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

  private:
    const char* backend_;
    std::mutex activation_arenas_mutex_;
    std::unordered_map<ActivationArenaKey, std::weak_ptr<TrtActivationArena>,
                       ActivationArenaKeyHash>
        activation_arenas_;
};

} // namespace
} // namespace trtmc

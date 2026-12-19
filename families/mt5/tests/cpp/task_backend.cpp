/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// CPU backend for the public SDK contract test. The real family owns tokenization,
// attention uploads, cache reset, greedy token selection and detokenization.
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
class Engine final : public trtmc::ITrtModule {
  public:
    Engine(bool encoder, int32_t cache_length) : encoder_(encoder), cache_length_(cache_length) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        if (encoder_) {
            const auto* ids = static_cast<const int32_t*>(inputs.at("input_ids").data);
            const auto* mask = static_cast<const float*>(inputs.at("attention_mask").data);
            if (ids[0] != 2 || ids[1] != 1 || ids[2] != 0 || mask[1] != 0 || mask[2] >= 0)
                throw std::runtime_error("mT5 encoder must receive source, EOS and masked padding");
            values_[0] = static_cast<float>(ids[0]);
            return {{"encoder_output", {values_.data(), {4, 1}, trtmc::DType::kFloat32}}};
        }
        if (!cross_ || cross_[0] != 2)
            throw std::runtime_error("mT5 decoder did not receive encoder output");
        const auto id = *static_cast<const int32_t*>(inputs.at("token_id").data);
        if (id != 0 && id != 3)
            throw std::runtime_error(
                "mT5 decoder did not start at pad or feed its prediction back");
        values_.fill(0);
        values_[id == 0 ? 3 : 1] = 5;
        return {{"logits", {values_.data(), {1, 4}, trtmc::DType::kFloat32}}};
    }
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
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override {
        return {cache_length_, 1};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string& name, void* ptr) override {
        if (name == "cross_k_0")
            cross_ = static_cast<const float*>(ptr);
    }
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 2; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool encoder_;
    int32_t cache_length_;
    const float* cross_{nullptr};
    std::array<float, 4> values_{};
};

class Backend final : public trtmc::IBackend {
  public:
    const char* name() const override { return "mt5_test"; }
    std::unique_ptr<trtmc::ITrtModule> create_module(const void* data, std::size_t size,
                                                     const trtmc::ModuleCreateOptions&) override {
        std::string_view plan(static_cast<const char*>(data), size);
        if (plan == "encoder")
            return std::make_unique<Engine>(true, 4);
        constexpr std::string_view decoder = "decoder:";
        if (plan.substr(0, decoder.size()) == decoder)
            return std::make_unique<Engine>(false,
                                            std::stoi(std::string(plan.substr(decoder.size()))));
        throw std::runtime_error("unexpected mT5 fixture plan");
    }
    std::unique_ptr<trtmc::ITrtModule>
    create_module_prebound(const void*, std::size_t, const trtmc::ModuleCreateOptions&,
                           const std::vector<trtmc::ModuleExternalBinding>&) override {
        return {};
    }
    trtmc::BackendDualProfileModules
    create_dual_profile_modules(const void*, std::size_t,
                                const trtmc::ModuleCreateOptions&) override {
        return {};
    }
};
} // namespace

extern "C" trtmc::IBackend* trtmc_create_backend() {
    return new Backend;
}
extern "C" void trtmc_destroy_backend(trtmc::IBackend* backend) {
    delete backend;
}

// CPU storage for the family's CUDA API calls, interposed only in the test subprocess.
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** ptr, size_t size) {
    *ptr = std::calloc(1, size);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t size,
                                                 cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, size);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}

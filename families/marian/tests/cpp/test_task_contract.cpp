/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

// The provider always uses fixed-size CUDA buffers. Back them with host storage
// so the production factory, tokenizer, KV cache and Task can run on CPU CI.
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** pointer, std::size_t size) {
    *pointer = std::calloc(1, size);
    return *pointer ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, std::size_t count,
                                            cudaMemcpyKind) {
    std::memcpy(dst, src, count);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, std::size_t count,
                                                 cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, count);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* dst, int value, std::size_t count,
                                                 cudaStream_t) {
    std::memset(dst, value, count);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}

namespace {
using namespace trtmc;
struct Module final : ITrtModule {
    explicit Module(bool encoder) : encoder_(encoder) {}
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (encoder_) {
            const auto& ids = inputs.at("input_ids");
            if (ids.shape != std::vector<int64_t>{4} || ids.dtype != DType::kInt32)
                throw std::runtime_error("invalid encoder inputs");
            const auto* source = static_cast<const int32_t*>(ids.data);
            for (int i = 0; i < 4; ++i) {
                encoded_[2 * i] = static_cast<float>(source[i]);
                encoded_[2 * i + 1] = 0;
            }
            return {{"encoder_output", {encoded_.data(), {4, 2}, DType::kFloat32}}};
        }
        const auto token = *static_cast<const int32_t*>(inputs.at("token_id").data);
        if (!cross_)
            throw std::runtime_error("missing encoder state");
        const int next = token == 1 ? static_cast<int>(cross_[0]) : 2;
        logits_.fill(0);
        logits_.at(next) = 1.0F;
        return {{"logits", {logits_.data(), {1, 6}, DType::kFloat32}}};
    }
    int calls{};
    bool small_present{};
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
    bool has_output(const std::string& name) const override {
        return name == "logits" || name == "present_k_0" || name == "present_v_0";
    }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "cache_k_0" || name == "cache_v_0")
            return {5, 2};
        if (name == "cross_k_0" || name == "cross_v_0")
            return {4, 2};
        if (name == "present_k_0" || name == "present_v_0")
            return {1, small_present ? 1 : 2};
        if (name == "encoder_mask")
            return {4};
        return {};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string& name, void* data) override {
        if (name == "cross_k_0")
            cross_ = static_cast<float*>(data);
    }
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        return name == "attention_mask" ? 1 : 2;
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool encoder_;
    const float* cross_{};
    std::array<float, 8> encoded_{};
    std::array<float, 6> logits_{};
};
class Backend final : public IBackend {
  public:
    const char* name() const override { return "fixture"; }
    std::unique_ptr<ITrtModule> create_module(const void* data, std::size_t size,
                                              const ModuleCreateOptions&) override {
        if (size != 1)
            throw std::runtime_error("invalid fixture plan");
        const bool encoder = *static_cast<const char*>(data) == 'E';
        auto module = std::make_unique<Module>(encoder);
        module->small_present = invalid_present;
        if (encoder)
            encoder_ = module.get();
        return module;
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, std::size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::logic_error("unexpected prebound fixture module");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, std::size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::logic_error("unexpected dual-profile fixture module");
    }
    bool invalid_present{};
    Module* encoder_{};
};
void check(bool pass) {
    if (!pass)
        throw std::runtime_error("Marian Task contract failed");
}
} // namespace
int main(int argc, char** argv) {
    using namespace trtmc::internal;
    try {
        if (argc != 2)
            return 1;
        BundleReader bundle(argv[1]);
        Backend backend;
        backend.invalid_present = true;
        try {
            std::unique_ptr<ITask> invalid(trtmc_create_family({bundle, backend}));
            return 1;
        } catch (const std::runtime_error&) {
        }
        backend.invalid_present = false;
        std::unique_ptr<ITask> owned(trtmc_create_family({bundle, backend}));
        auto& model = dynamic_cast<IModel&>(*owned);
        auto bindings = model.task_bindings();
        check(bindings.size() == 1 && bindings[0].key.id == IConditionalTextGeneration::kTask &&
              bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
              bindings[0].implementation == dynamic_cast<IConditionalTextGeneration*>(&model));
        auto& task = *static_cast<IConditionalTextGeneration*>(bindings[0].implementation);
        const int32_t ids[] = {4};
        const ConfigEntry greedy[] = {
            {"max_new_tokens", int64_t{2}}, {"temperature", 0.0}, {"top_k", int64_t{1}}};
        auto result = task.run({Span<const int32_t>{ids}}, greedy);
        check(result.token_ids == std::vector<int32_t>{4, 2});
        const ConfigEntry eos[] = {{"eos_token_id", int64_t{4}}};
        check(task.run({Span<const int32_t>{ids}}, eos).token_ids == std::vector<int32_t>{4});
        for (const std::int64_t seed : {0, 42}) {
            const ConfigEntry sampling[] = {
                {"seed", seed}, {"temperature", 0.0}, {"top_k", std::int64_t{1}}};
            check(task.run({Span<const int32_t>{ids}}, sampling).token_ids == result.token_ids);
        }
        const ConfigEntry raw[] = {{"use_chat_template", false}, {"max_new_tokens", int64_t{2}}};
        check(config_get<bool>({}, bindings[0].fields, "use_chat_template") == false);
        check(task.run({Span<const int32_t>{ids}}, raw).token_ids == result.token_ids);
        const auto translated = task.run({std::string_view{"b"}}, raw);
        check(!translated.token_ids.empty() &&
              translated.token_ids == task.run({std::string_view{"b"}}, greedy).token_ids);
        const auto calls = backend.encoder_->calls;
        const ConfigEntry chat[] = {{"use_chat_template", true}};
        try {
            (void)task.run({std::string_view{"b"}}, chat);
            return 1;
        } catch (const ConfigError&) {
        }
        const std::string oversized(256 * 1024 + 1, 'x');
        try {
            (void)task.run({std::string_view{oversized}}, raw);
            return 1;
        } catch (const std::invalid_argument&) {
        }
        const ConfigEntry sample[] = {
            {"temperature", 0.8}, {"top_k", std::int64_t{5}}, {"top_p", 0.7}};
        const ConfigEntry penalty[] = {{"repetition_penalty", 2.0}};
        for (const auto invalid : {ConfigView{sample}, ConfigView{penalty}}) {
            try {
                (void)task.run({Span<const int32_t>{ids}}, invalid);
                return 1;
            } catch (const ConfigError&) {
            }
        }
        const ConfigEntry invalid_seed[] = {{"seed", std::int64_t{INT32_MAX} + 1}};
        try {
            (void)task.run({Span<const int32_t>{ids}}, invalid_seed);
            return 1;
        } catch (const ConfigError&) {
        }
        const int32_t invalid[] = {6};
        try {
            (void)task.run({Span<const int32_t>{invalid}}, {});
            return 1;
        } catch (const std::invalid_argument&) {
        }
        check(backend.encoder_->calls == calls);
        check(task.run({Span<const int32_t>{ids}}, greedy).token_ids == result.token_ids);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

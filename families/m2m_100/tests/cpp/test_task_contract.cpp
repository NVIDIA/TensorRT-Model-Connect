/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/m2m_100/runtime/plugin_helpers.h"
#include "families/m2m_100/runtime/translation.h"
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
static bool fail_next_copy;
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
    if (fail_next_copy) {
        fail_next_copy = false;
        return cudaErrorInvalidValue;
    }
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
            source_ids.assign(source, source + 4);
            for (int i = 0; i < 4; ++i) {
                encoded_[2 * i] = static_cast<float>(source[i]);
                encoded_[2 * i + 1] = 0;
            }
            return {{"encoder_output", {encoded_.data(), {4, 2}, DType::kFloat32}}};
        }
        const auto token = *static_cast<const int32_t*>(inputs.at("token_id").data);
        if (!cross_)
            throw std::runtime_error("missing encoder state");
        const int next = token == 2 ? 3 : token == 4 || token == 5 ? 3 : 2;
        logits_.fill(0);
        logits_.at(next) = 1.0F;
        return {{"logits", {logits_.data(), {1, 8}, DType::kFloat32}}};
    }
    int calls{};
    std::vector<int32_t> source_ids;
    bool small_present{};
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap& inputs) override { (void)forward(inputs); }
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
        return name == "encoder_output" || name == "logits" || name == "present_k_0" ||
               name == "present_v_0";
    }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "cache_k_0" || name == "cache_v_0")
            return {5, 2};
        if (name == "encoder_output" || name == "cross_k_0" || name == "cross_v_0")
            return {4, 2};
        if (name == "present_k_0" || name == "present_v_0")
            return {1, small_present ? 1 : 2};
        if (name == "cross_attention_mask")
            return {4};
        return {};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& n) const override {
        return n == "encoder_output" ? const_cast<float*>(encoded_.data()) : nullptr;
    }
    void bind_external(const std::string& name, void* data) override {
        if (name == "cross_k_0")
            cross_ = static_cast<float*>(data);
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
    const float* cross_{};
    std::array<float, 8> encoded_{};
    std::array<float, 8> logits_{};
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
        throw std::runtime_error("NLLB Task contract failed");
}
} // namespace
int main(int argc, char** argv) {
    using namespace trtmc::internal;
    try {
        if (argc != 2)
            return 1;
        BundleReader bundle(argv[1]);
        const auto tokenizer = m2m_100::create_tokenizer(bundle);
        for (const auto* malformed : {"[]", "null", "1", R"("NllbTokenizer")"}) {
            bool rejected = false;
            try {
                (void)m2m_100::load_languages(bundle, *tokenizer, malformed, 8);
            } catch (const std::runtime_error& error) {
                rejected = std::string(error.what()).find("must be an object") != std::string::npos;
            }
            check(rejected);
        }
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
        check(bindings.size() == 2 && bindings[0].key.id == ITextTranslation::kTask &&
              bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
              bindings[1].key.id == IConditionalTextGeneration::kTask);
        auto& translate = *static_cast<ITextTranslation*>(bindings[0].implementation);
        auto& generate = *static_cast<IConditionalTextGeneration*>(bindings[1].implementation);
        const TextTranslationRequest forward{"a", std::string_view("fra_Latn"),
                                             std::string_view("eng_Latn")};
        const ConfigEntry controls[] = {
            {"max_new_tokens", int64_t{3}}, {"temperature", 0.0}, {"seed", int64_t{42}}};
        const auto result = translate.run(forward, controls);
        check(result.token_ids == std::vector<int32_t>{5, 3});
        check(backend.encoder_->source_ids.front() == 4 &&
              backend.encoder_->source_ids.back() == 2);
        const auto reverse = translate.run(
            {"a", std::string_view("eng_Latn"), std::string_view("fra_Latn")}, controls);
        check(reverse.token_ids == std::vector<int32_t>{4, 3} &&
              backend.encoder_->source_ids.front() == 5);
        check(
            translate.run({"a", std::string_view("fra_Latn"), std::nullopt}, controls).token_ids ==
            result.token_ids);
        const int32_t source_ids[] = {4, 7, 3, 2};
        const ConfigEntry numeric[] = {{"forced_bos_token_id", int64_t{5}}};
        const auto encoded = backend.encoder_->calls;
        const int32_t too_many[] = {4, 7, 7, 3, 2};
        for (auto bad : {Span<const int32_t>{}, Span<const int32_t>{too_many}}) {
            try {
                (void)generate.run({bad}, numeric);
                return 1;
            } catch (const std::invalid_argument&) {
            }
        }
        const std::string oversized(256 * 1024 + 1, 'x');
        try {
            (void)generate.run({std::string_view{oversized}}, numeric);
            return 1;
        } catch (const std::invalid_argument&) {
        }
        check(backend.encoder_->calls == encoded);
        check(generate.run({Span<const int32_t>{source_ids}}, numeric).token_ids ==
              result.token_ids);
        check(!generate.run({Span<const int32_t>{source_ids}}, {}).token_ids.empty());
        fail_next_copy = true;
        try {
            (void)translate.run(forward, controls);
            return 1;
        } catch (const std::runtime_error&) {
        }
        const auto before = backend.encoder_->calls;
        for (const auto& invalid :
             {TextTranslationRequest{"a", std::string_view(""), std::nullopt},
              TextTranslationRequest{"a", std::nullopt, std::nullopt},
              TextTranslationRequest{"a", std::string_view("a"), std::nullopt}}) {
            try {
                (void)translate.run(invalid, controls);
                return 1;
            } catch (const std::invalid_argument&) {
            }
        }
        const ConfigEntry conflict[] = {{"forced_bos_token_id", int64_t{4}}};
        try {
            (void)translate.run(forward, conflict);
            return 1;
        } catch (const ConfigError&) {
        }
        check(backend.encoder_->calls == before &&
              translate.run(forward, controls).token_ids == result.token_ids);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

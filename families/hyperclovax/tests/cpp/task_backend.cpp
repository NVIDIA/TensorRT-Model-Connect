/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// A deterministic single-layer decoder for the public SDK integration test.
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <stdexcept>

namespace {
class Engine final : public trtmc::ITrtModule {
  public:
    explicit Engine(std::string mode) : mode_(std::move(mode)) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        const auto token = *static_cast<const int32_t*>(inputs.at("input_ids").data);
        const auto pos = *static_cast<const int32_t*>(inputs.at("position").data);
        const auto& k = inputs.at("past_k_0");
        const auto& v = inputs.at("past_v_0");
        if (k.shape != std::vector<int64_t>{24, 1} || v.shape != k.shape || pos < 0 || pos >= 24)
            throw std::runtime_error("invalid cache profile");
        const auto* past_k = static_cast<const float*>(k.data);
        const auto* past_v = static_cast<const float*>(v.data);
        for (int i = 0; i < 24; ++i) {
            const auto expected = static_cast<float>(i < pos ? i + 1 : 0);
            if (past_k[i] != expected || past_v[i] != -expected)
                throw std::runtime_error("cache reset or state propagation failed");
            keys_[i] = past_k[i];
            values_[i] = past_v[i];
        }
        keys_[pos] = static_cast<float>(pos + 1);
        values_[pos] = -keys_[pos];
        constexpr std::array<int, 8> next = {2, 3, 2, 4, 6, 2, 2, 7};
        logits_.fill(0);
        logits_.at(next.at(static_cast<std::size_t>(token))) = 1;
        return {{"logits", {logits_.data(), {1, 8}, trtmc::DType::kFloat32}},
                {"present_k_0", {keys_.data(), {24, 1}, trtmc::DType::kFloat32}},
                {"present_v_0", {values_.data(), {24, 1}, trtmc::DType::kFloat32}}};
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
    std::vector<trtmc::TensorInfo> input_info() const override {
        return {{"input_ids", {1}, trtmc::DType::kInt32, true},
                {"position", {1}, trtmc::DType::kInt32, true},
                {"past_k_0", {24, 1}, trtmc::DType::kFloat32, true},
                {"past_v_0", {24, 1}, trtmc::DType::kFloat32, true}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"logits", {1, 8}, trtmc::DType::kFloat32, false},
                {"present_k_0", {24, 1}, trtmc::DType::kFloat32, false},
                {"present_v_0", {24, 1}, trtmc::DType::kFloat32, false}};
    }
    bool has_input(const std::string& name) const override {
        return name == "input_ids" || name == "position" || name == "past_k_0" ||
               name == "past_v_0";
    }
    bool has_output(const std::string& name) const override {
        return (name == "logits" && mode_ != "missing-logits") || name == "present_k_0" ||
               name == "present_v_0";
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        if (mode_ == "fp16-cache" && name == "past_k_0")
            return trtmc::DType::kFloat16;
        return name == "position" || name == "input_ids" ? trtmc::DType::kInt32
                                                         : trtmc::DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "position" || name == "input_ids")
            return {1};
        return name == "logits" ? std::vector<int64_t>{1, 8} : std::vector<int64_t>{24, 1};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 2; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::string mode_;
    std::array<float, 24> keys_{}, values_{};
    std::array<float, 8> logits_{};
};

class Backend final : public trtmc::IBackend {
  public:
    const char* name() const override { return "hyperclovax_test"; }
    std::unique_ptr<trtmc::ITrtModule> create_module(const void* data, std::size_t size,
                                                     const trtmc::ModuleCreateOptions&) override {
        std::string_view plan(static_cast<const char*>(data), size);
        if (plan != "decoder" && plan != "fp16-cache" && plan != "missing-logits")
            throw std::runtime_error("unexpected HyperCLOVAX fixture plan");
        return std::make_unique<Engine>(std::string(plan));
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

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace {
using namespace trtmc;

// Emit the normalized red plane as the engine's 2x2 prediction so the public
// consumers exercise the real family's RGB preprocessing and output resampling.
class DepthModule final : public ITrtModule {
  public:
    TensorMap forward(const TensorMap& inputs) override {
        const auto& image = inputs.at("pixel_values");
        if (image.shape != std::vector<int64_t>{1, 3, 2, 2} || image.dtype != DType::kFloat32)
            throw std::runtime_error("unexpected depth engine input");
        std::copy_n(static_cast<const float*>(image.data), 4, values_.begin());
        values_[2] += 2.0F;
        values_[3] += 2.0F;
        return {{"predicted_depth", {values_.data(), {1, 1, 2, 2}, DType::kFloat32}}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return true; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::array<float, 4> values_{};
};

class Backend final : public IBackend {
  public:
    const char* name() const override { return "depth_fixture"; }
    std::unique_ptr<ITrtModule> create_module(const void* data, std::size_t size,
                                              const ModuleCreateOptions&) override {
        if (size != 1 || std::memcmp(data, "D", 1) != 0)
            throw std::runtime_error("unexpected fixture plan");
        return std::make_unique<DepthModule>();
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, std::size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::logic_error("depth does not use external bindings");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, std::size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::logic_error("depth does not use dual profiles");
    }
};
} // namespace
extern "C" trtmc::IBackend* trtmc_create_backend() {
    return new Backend;
}
extern "C" void trtmc_destroy_backend(trtmc::IBackend* backend) {
    delete backend;
}

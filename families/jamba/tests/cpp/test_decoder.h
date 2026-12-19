/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace trtmc::jamba::test {
class Decoder final : public trtmc::ITrtModule {
  public:
    explicit Decoder(std::int32_t capacity = 24) : capacity_(capacity), cache_(capacity) {}

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        const auto token = *static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        const auto position = *static_cast<const std::int32_t*>(inputs.at("position").data);
        const auto& past = inputs.at("past_k_0");
        if (past.shape != std::vector<std::int64_t>{capacity_, 1} || position < 0 ||
            position >= capacity_)
            throw std::runtime_error("incorrect KV profile");
        const auto* previous = static_cast<const float*>(past.data);
        if (position == 0 &&
            !std::all_of(previous, previous + capacity_, [](float v) { return v == 0; }))
            throw std::runtime_error("KV cache leaked between requests");
        if (position > 0 && previous[position - 1] != position)
            throw std::runtime_error("KV output did not feed the next step");
        const auto& ssm = inputs.at("past_ssm_0");
        if (ssm.shape != std::vector<std::int64_t>{2, 1})
            throw std::runtime_error("incorrect recurrent state shape");
        const auto* state = static_cast<const float*>(ssm.data);
        if (state[0] != position || state[1] != -position)
            throw std::runtime_error("recurrent state was not reset or advanced");
        ssm_ = {static_cast<float>(position + 1), static_cast<float>(-position - 1)};
        std::copy_n(previous, capacity_, cache_.begin());
        cache_[position] = static_cast<float>(position + 1);
        logits_.fill(0);
        logits_.at(repeat ? token : (token + 1) % 8) = 1.0F;
        ++steps;
        return {{"logits", {logits_.data(), {1, 8}, trtmc::DType::kFloat32}},
                {"present_k_0", {cache_.data(), {capacity_, 1}, trtmc::DType::kFloat32}},
                {"present_ssm_0", {ssm_.data(), {2, 1}, trtmc::DType::kFloat32}}};
    }
    int steps{0};
    bool repeat{false};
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
    bool has_input(const std::string& name) const override { return name == "input_ids"; }
    bool has_output(const std::string& name) const override { return name == "logits"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::int32_t capacity_;
    std::vector<float> cache_;
    std::array<float, 8> logits_{};
    std::array<float, 2> ssm_{};
};
} // namespace trtmc::jamba::test

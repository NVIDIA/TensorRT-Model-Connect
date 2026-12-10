/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kolors/runtime/pipeline.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

constexpr std::int64_t kHiddenSize = 4;
constexpr std::int32_t kMaxSequenceLength = 64;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class RecordingModule final : public trtmc::ITrtModule {
  public:
    explicit RecordingModule(int& executions) : executions_(executions) {}

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++executions_;
        const auto& tokens = inputs.at("input_ids");
        const auto& positions = inputs.at("position_ids");
        require(positions.shape == tokens.shape && positions.data != nullptr &&
                    positions.dtype == trtmc::DType::kInt32,
                "Kolors positions must match the token input shape and use int32");
        const auto* ids = static_cast<const std::int32_t*>(positions.data);
        for (std::size_t index = 0; index < positions.numel(); ++index)
            require(ids[index] == static_cast<std::int32_t>(index),
                    "each Kolors request must start at position zero");
        return {{"last_hidden_state",
                 {output_.data(), {1, tokens.shape.at(1), kHiddenSize}, trtmc::DType::kFloat32}}};
    }

    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 2; }
    bool input_is_dynamic(const std::string&) const override { return true; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    int& executions_;
    std::array<float, kMaxSequenceLength * kHiddenSize> output_{};
};

void test_validation_and_engine_reuse() {
    int loads = 0;
    int executions = 0;
    trtmc::kolors::Pipeline pipeline(
        [&]() {
            ++loads;
            return std::make_unique<RecordingModule>(executions);
        },
        {kHiddenSize, 8, kMaxSequenceLength});
    const std::int32_t negative[] = {-1};
    const std::int32_t out_of_vocabulary[] = {8};
    const std::array<std::int32_t, kMaxSequenceLength + 1> too_long{};
    const auto reject = [&](const trtmc::internal::TextToTokenFeaturesRequest& request) {
        try {
            pipeline.run(request, {});
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("expected Kolors to reject the input");
    };
    reject({std::string_view{"no tokenizer"}});
    reject({trtmc::Span<const std::int32_t>{}});
    reject({trtmc::Span<const std::int32_t>{negative, 1}});
    reject({trtmc::Span<const std::int32_t>{out_of_vocabulary, 1}});
    reject({trtmc::Span<const std::int32_t>{too_long.data(), too_long.size()}});
    require(loads == 0, "invalid Kolors input loaded the engine");

    const std::array<std::int32_t, kMaxSequenceLength> valid{};
    for (const std::size_t length :
         {std::size_t{5}, std::size_t{kMaxSequenceLength}, std::size_t{5}}) {
        const auto result =
            pipeline.run({trtmc::Span<const std::int32_t>{valid.data(), length}}, {});
        require(result.features.rows == length && result.features.columns == kHiddenSize,
                "Kolors must return one feature row per supplied token");
        require(loads == 1, "Kolors must reuse the engine for subsequent requests");
    }
    require(executions == 3, "each valid Kolors request must run the engine");
}

} // namespace

int main() {
    try {
        test_validation_and_engine_reuse();
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}

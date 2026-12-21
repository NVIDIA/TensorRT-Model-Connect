/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deformable_detr/runtime/pipeline.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

class DetectorEngine final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& input) override {
        if (input.at("pixel_values").shape != std::vector<std::int64_t>{1, 3, 4, 8})
            throw std::runtime_error("unexpected resized input");
        return {{"logits", {logits.data(), {1, 1, 2}, trtmc::DType::kFloat32}},
                {"boxes", {boxes.data(), {1, 1, 4}, trtmc::DType::kFloat32}}};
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
    bool has_input(const std::string& name) const override { return name == "pixel_values"; }
    bool has_output(const std::string& name) const override {
        return name == "boxes" || name == "logits";
    }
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
    std::array<float, 2> logits{-5.0F, 5.0F};
    std::array<float, 4> boxes{0.5F, 0.5F, 0.5F, 0.5F};
};

} // namespace

int main() {
    trtmc::DeformableDetrRuntimeConfig settings;
    settings.resize_shortest_edge = 4;
    settings.resize_longest_edge = 8;
    settings.num_queries = 1;
    settings.num_labels = 2;
    trtmc::DeformableDetrObjectDetectionPipeline model(std::make_unique<DetectorEngine>(),
                                                       settings);
    using Task = trtmc::internal::IImageToBoxes;
    const auto bindings = model.task_bindings();
    if (model.task() != Task::kTask || bindings.size() != 1 ||
        bindings.front().key.id != Task::kTask || bindings.front().key.major != 1 ||
        bindings.front().key.minor != 0 || !bindings.front().fields.empty())
        return 1;
    auto* task = static_cast<Task*>(bindings.front().implementation);
    if (task != static_cast<Task*>(&model))
        return 1;
    std::array<float, 2 * 4 * 3> pixels{};
    trtmc::internal::ImageToBoxesRequest request{
        {pixels.data(), sizeof(pixels), 2, 4, 3, trtmc::internal::ImageFormat::Float32}};
    auto invalid = request;
    invalid.image.byte_size = 1;
    try {
        task->run(invalid, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    for (const float invalid_value : {std::numeric_limits<float>::quiet_NaN(),
                                      std::numeric_limits<float>::infinity(), -0.01F, 1.01F}) {
        pixels[0] = invalid_value;
        try {
            task->run(request, {});
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    pixels[0] = 0.0F;
    const auto result = task->run(request, {});
    if (result.image_height != 2 || result.image_width != 4 || result.boxes.size() != 1)
        return 1;
    const auto& box = result.boxes.front();
    return box.class_id == 1 && std::abs(box.score - 0.993307F) < 1e-5F && box.x_min == 1.0F &&
                   box.x_max == 3.0F && box.y_min == 0.5F && box.y_max == 1.5F
               ? 0
               : 1;
}

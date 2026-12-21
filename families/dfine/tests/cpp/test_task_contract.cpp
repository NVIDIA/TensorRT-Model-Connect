/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dfine/runtime/pipeline.h"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

class Engine final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto& image = inputs.at("pixel_values");
        require(image.shape == std::vector<std::int64_t>{1, 3, 640, 640} &&
                    image.dtype == trtmc::DType::kFloat32 &&
                    static_cast<const float*>(image.data)[0] == 128.0F / 255,
                "D-FINE must resize and quantize the RGB input before inference");
        return {{"logits", {scores, {1, 3, 2}, trtmc::DType::kFloat32}},
                {"pred_boxes", {boxes, {1, 3, 4}, trtmc::DType::kFloat32}}};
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
        return name == "pred_boxes" || name == "logits";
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

    int calls{0};

  private:
    // Both positive labels belong to the same query. The third highest
    // logit is zero and its score of 0.5 must be excluded.
    float scores[6]{4, 3, 0, -1, -2, -3};
    float boxes[12]{0, 0.5F, 0.5F, 1, 0.5F, 0.5F, 1, 1, 0.5F, 0.5F, 1, 1};
};

void check_detections(const trtmc::ObjectDetectionResult& result) {
    require(result.image_width == 4 && result.image_height == 2 && result.boxes.size() == 2,
            "unexpected D-FINE result dimensions or detection count");
    for (int i = 0; i < 2; ++i) {
        const auto& b = result.boxes[i];
        require(b.class_id == i && std::abs(b.score - 1.F / (1.F + std::exp(i - 4.F))) < 1e-6F,
                "independent sigmoid class scores must be returned in descending order");
        require(b.x_min == -1 && b.x_max == 1 && b.y_min == 0 && b.y_max == 2,
                "detections must retain unclipped original-image coordinates");
    }
}

void test_contract() {
    auto engine = std::make_unique<Engine>();
    auto* observed = engine.get();
    trtmc::dfine::Pipeline model(std::move(engine), 3, 2);
    const auto bindings = model.task_bindings();
    require(std::string_view(model.task()) == "image_to_boxes" && bindings.size() == 1,
            "D-FINE must expose image_to_boxes");
    const auto& binding = bindings.front();
    require(binding.key.id == model.task() && binding.key.major == 1 && binding.key.minor == 0 &&
                binding.fields.empty() &&
                binding.implementation == static_cast<trtmc::internal::IImageToBoxes*>(&model),
            "invalid v1.0 binding or configuration fields");
    auto& task = *static_cast<trtmc::internal::IImageToBoxes*>(binding.implementation);
    std::vector<float> pixels(2 * 4 * 3, 0.5F);
    trtmc::internal::ImageToBoxesRequest request = {{pixels.data(), pixels.size() * sizeof(float),
                                                     2, 4, 3,
                                                     trtmc::internal::ImageFormat::Float32}};
    check_detections(task.run(request, {}));
    pixels[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        task.run(request, {});
        throw std::runtime_error("D-FINE accepted a nonfinite pixel");
    } catch (const std::invalid_argument&) {
    }
    require(observed->calls == 1, "rejected RGB input must not reach the engine");
    pixels[0] = 0.5F;
    check_detections(task.run(request, {}));
    require(observed->calls == 2, "valid inference must recover after rejection");
}

} // namespace

int main() {
    try {
        test_contract();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

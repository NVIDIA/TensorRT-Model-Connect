/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lw_detr/runtime/box_decode.h"
#include "families/lw_detr/runtime/image_preprocess.h"
#include "families/lw_detr/runtime/pipeline.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Exception, typename Fn>
void require_throws(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

trtmc::Span<const float> as_span(const std::vector<float>& values) {
    return {values.data(), values.size()};
}

class StubTrtModule final : public trtmc::ITrtModule {
  public:
    StubTrtModule(std::int32_t h, std::int32_t w, std::int32_t queries, std::int32_t classes,
                  std::vector<float> logits, std::vector<float> boxes, std::int32_t profiles = 0)
        : h_(h), w_(w), queries_(queries), classes_(classes), logits_(std::move(logits)),
          boxes_(std::move(boxes)), profiles_(profiles) {}

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        const auto it = inputs.find("pixel_values");
        require(it != inputs.end(), "StubTrtModule expected pixel_values");
        require(it->second.shape == std::vector<std::int64_t>{1, 3, h_, w_},
                "StubTrtModule expected static input shape");
        last_input_.assign(static_cast<const float*>(it->second.data),
                           static_cast<const float*>(it->second.data) + it->second.numel());
        return {
            {"logits", {logits_.data(), {1, queries_, classes_}, trtmc::DType::kFloat32}},
            {"pred_boxes", {boxes_.data(), {1, queries_, 4}, trtmc::DType::kFloat32}},
        };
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
    std::vector<trtmc::TensorInfo> input_info() const override {
        return {{"pixel_values", {1, 3, h_, w_}, trtmc::DType::kFloat32}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {
            {"logits", {1, queries_, classes_}, trtmc::DType::kFloat32},
            {"pred_boxes", {1, queries_, 4}, trtmc::DType::kFloat32},
        };
    }
    bool has_input(const std::string& name) const override { return name == "pixel_values"; }
    bool has_output(const std::string& name) const override {
        return name == "logits" || name == "pred_boxes";
    }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (name == "pixel_values")
            return {1, 3, h_, w_};
        if (name == "logits")
            return {1, queries_, classes_};
        if (name == "pred_boxes")
            return {1, queries_, 4};
        return {};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string& name, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return name == "pixel_values" ? std::vector<std::int64_t>{1, 3, h_, w_}
                                      : std::vector<std::int64_t>{};
    }
    std::int32_t optimization_profile_count() const override { return profiles_; }

    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string& name) const override {
        return name == "pixel_values" ? 4 : -1;
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
    const std::vector<float>& last_input() const { return last_input_; }

  private:
    std::int32_t h_;
    std::int32_t w_;
    std::int32_t queries_;
    std::int32_t classes_;
    std::vector<float> logits_;
    std::vector<float> boxes_;
    std::int32_t profiles_;
    std::vector<float> last_input_;
};

void test_decode_boxes_basics_and_out_of_unit_centers() {
    const std::vector<float> logits{-5.F, 2.F, -5.F, 0.F, -1.F, -2.F, -5.F, -5.F, 3.F};
    const std::vector<float> boxes{-0.05F, 0.5F, 0.2F, 0.4F, 0.5F, 0.5F,
                                   0.1F,   0.1F, 0.5F, 0.5F, 0.5F, 0.25F};
    const auto decoded =
        trtmc::lw_detr::decode_boxes(as_span(logits), as_span(boxes), 3, 3, 200, 100, 0.5F, 100);
    require(decoded.size() == 2, "strict > 0.5 keeps exactly 2 boxes");
    require(decoded[0].class_id == 2, "highest score first");
    require(std::fabs(decoded[0].x_min - 25.F) < 1e-4F, "top box x_min");
    require(std::fabs(decoded[0].x_max - 75.F) < 1e-4F, "top box x_max");
    require(std::fabs(decoded[0].y_min - 75.F) < 1e-4F, "top box y_min");
    require(std::fabs(decoded[0].y_max - 125.F) < 1e-4F, "top box y_max");

    require(decoded[1].class_id == 1, "second highest score");
    require(std::fabs(decoded[1].x_min - (-15.F)) < 1e-4F, "negative center cx permitted");
    require(std::fabs(decoded[1].x_max - 5.F) < 1e-4F, "x_max for negative center");
}

void test_decode_boxes_top_k_and_tie_break() {
    // 150 passing scores (queries=50, classes=3): assign each query q unique coordinates
    // (x_min = q, x_max = q + 2 for width=100) and distinct top-3 classes, then assert the
    // complete 100-entry (query, class, score) order including cutoff ties.
    constexpr std::int32_t kQueries = 50;
    constexpr std::int32_t kClasses = 3;
    std::vector<float> logits(static_cast<std::size_t>(kQueries * kClasses), 2.F);
    logits[149] = 4.F; // query 49, class 2
    logits[4] = 3.5F;  // query 1, class 1
    logits[99] = 3.F;  // query 33, class 0

    std::vector<float> boxes(static_cast<std::size_t>(kQueries * 4), 0.F);
    for (std::int32_t q = 0; q < kQueries; ++q) {
        const auto base = static_cast<std::size_t>(q) * 4U;
        boxes[base + 0U] = (static_cast<float>(q) + 1.F) / 100.F;
        boxes[base + 1U] = 0.5F;
        boxes[base + 2U] = 0.02F;
        boxes[base + 3U] = 0.02F;
    }

    const auto decoded = trtmc::lw_detr::decode_boxes(as_span(logits), as_span(boxes), kQueries,
                                                      kClasses, 100, 100, 0.5F, 100);
    require(decoded.size() == 100, "top_k caps dense passing detections at 100");

    std::vector<std::size_t> expected_indices{149, 4, 99};
    for (std::size_t idx = 0; expected_indices.size() < 100; ++idx) {
        if (idx == 149 || idx == 4 || idx == 99)
            continue;
        expected_indices.push_back(idx);
    }
    require(expected_indices.back() == 97, "cutoff tie ends at flat index 97");

    for (std::size_t rank = 0; rank < expected_indices.size(); ++rank) {
        const std::size_t flat = expected_indices[rank];
        const auto expected_query = static_cast<std::int32_t>(flat / kClasses);
        const auto expected_class = static_cast<std::int32_t>(flat % kClasses);
        const double logit = static_cast<double>(logits[flat]);
        const float expected_score = static_cast<float>(1.0 / (1.0 + std::exp(-logit)));
        require(decoded[rank].class_id == expected_class, "rank class_id matches expected order");
        require(std::fabs(decoded[rank].x_min - static_cast<float>(expected_query)) < 1e-4F,
                "rank query x_min matches expected query identity");
        require(std::fabs(decoded[rank].x_max - static_cast<float>(expected_query + 2)) < 1e-4F,
                "rank query x_max matches expected query identity");
        require(std::fabs(decoded[rank].score - expected_score) < 1e-6F,
                "rank score matches expected sigmoid");
    }
}

void test_decode_boxes_rejects_invalid_inputs() {
    const std::vector<float> logits{1.F, 1.F};
    const std::vector<float> good_boxes{0.5F, 0.5F, 0.2F, 0.2F};
    const std::vector<float> neg_width{0.5F, 0.5F, -0.1F, 0.2F};
    const std::vector<float> nan_logits{std::numeric_limits<float>::quiet_NaN(), 1.F};
    const std::vector<float> huge_box{1e38F, 0.5F, 1e38F, 0.2F};

    require_throws<std::invalid_argument>(
        [&] { trtmc::lw_detr::decode_boxes(as_span(logits), as_span(neg_width), 1, 2, 100, 100); },
        "negative box width must fail");
    require_throws<std::invalid_argument>(
        [&] {
            trtmc::lw_detr::decode_boxes(as_span(nan_logits), as_span(good_boxes), 1, 2, 100, 100);
        },
        "NaN logits must fail");
    require_throws<std::invalid_argument>(
        [&] { trtmc::lw_detr::decode_boxes(as_span(logits), as_span(huge_box), 1, 2, 1000, 1000); },
        "overflowing pixel box must fail");
}

void test_preprocess_and_pipeline_contract() {
    trtmc::lw_detr::PreprocessConfig cfg;
    cfg.input_image_h = 4;
    cfg.input_image_w = 4;
    cfg.image_mean = {0.5F, 0.25F, 0.0F};
    cfg.image_std = {0.5F, 0.5F, 1.0F};

    std::vector<float> same_size(4 * 4 * 3, 0.5F);
    const auto normalized = trtmc::lw_detr::preprocess_image(same_size.data(), 4, 4, cfg);
    require(normalized.size() == 3 * 16, "CHW output size");
    require(std::fabs(normalized[0] - 0.F) < 1e-6F, "channel 0 normalization");
    require(std::fabs(normalized[16] - 0.5F) < 1e-6F, "channel 1 normalization");
    require(std::fabs(normalized[32] - 0.5F) < 1e-6F, "channel 2 normalization");

    // Nonuniform RGB 2x2 image resized to 4x4: top-left=(1,0,0), top-right=(0,1,0),
    // bottom-left=(0,0,1), bottom-right=(1,1,1)
    std::vector<float> small{
        1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F, 1.F, 1.F, 1.F,
    };
    const auto resized = trtmc::lw_detr::preprocess_image(small.data(), 2, 2, cfg);
    require(resized.size() == 3 * 16, "resized CHW output size");
    require(std::fabs(resized[0] - 1.F) < 1e-4F, "resized top-left R");
    require(std::fabs(resized[16] - (-0.5F)) < 1e-4F, "resized top-left G");
    require(std::fabs(resized[32] - 0.F) < 1e-4F, "resized top-left B");
    // Interior bilinear pixel (row=0, col=1): src x = 0.25 -> R=0.75 (norm 0.5), G=0.25 (norm 0.0)
    require(std::fabs(resized[1] - 0.5F) < 1e-4F, "resized interior (0,1) bilinear R");
    require(std::fabs(resized[17] - 0.F) < 1e-4F, "resized interior (0,1) bilinear G");
    require(std::fabs(resized[15] - 1.F) < 1e-4F, "resized bottom-right R");
    require(std::fabs(resized[31] - 1.5F) < 1e-4F, "resized bottom-right G");
    require(std::fabs(resized[47] - 1.F) < 1e-4F, "resized bottom-right B");

    small[0] = 1.1F;
    require_throws<std::invalid_argument>(
        [&] { trtmc::lw_detr::preprocess_image(small.data(), 2, 2, cfg); }, "pixels > 1 must fail");

    auto stub = std::make_unique<StubTrtModule>(4, 4, 1, 2, std::vector<float>{-2.F, 4.F},
                                                std::vector<float>{0.5F, 0.5F, 0.5F, 0.5F});
    const auto* stub_ptr = stub.get();
    trtmc::lw_detr::Pipeline pipeline(std::move(stub), cfg, 1, 2, 0.5F, 100);
    const auto bindings = pipeline.task_bindings();
    require(bindings.size() == 1 && bindings[0].key.id == "image_to_boxes" &&
                bindings[0].key.major == 1 && bindings[0].key.minor == 0,
            "binds image_to_boxes v1.0");
    require(std::string(pipeline.task()) == "image_to_boxes", "primary task matches");

    trtmc::internal::ImageToBoxesRequest req{};
    req.image.data = same_size.data();
    req.image.byte_size = same_size.size() * sizeof(float);
    req.image.height = 4;
    req.image.width = 4;
    req.image.channels = 3;
    req.image.format = trtmc::internal::ImageFormat::Float32;

    const auto out = pipeline.run(req, {});
    require(out.image_height == 4 && out.image_width == 4, "preserves original size");
    require(out.boxes.size() == 1 && out.boxes[0].class_id == 1, "decodes expected box");
    require(stub_ptr->last_input() == normalized, "engine receives exact normalized CHW pixels");

    const trtmc::internal::ConfigEntry unexpected[] = {
        {"unexpected", trtmc::internal::ConfigValue{std::string_view{"1"}}},
    };
    const trtmc::internal::ConfigView bad_cfg{unexpected, 1};
    require_throws<trtmc::internal::ConfigError>([&] { pipeline.run(req, bad_cfg); },
                                                 "non-empty config must throw ConfigError");
}

} // namespace

int main() {
    test_decode_boxes_basics_and_out_of_unit_centers();
    test_decode_boxes_top_k_and_tie_break();
    test_decode_boxes_rejects_invalid_inputs();
    test_preprocess_and_pipeline_contract();
    std::cout << "test_lw_detr_decode PASSED\n";
    return 0;
}

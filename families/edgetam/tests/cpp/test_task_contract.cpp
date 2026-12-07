/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/edgetam/runtime/image_ops.h"
#include "families/edgetam/runtime/pipeline.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc;
using namespace trtmc::edgetam;

int g_failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++g_failures;
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "FAIL (expected throw): " << message << '\n';
    ++g_failures;
}

class FakeTrtModule final : public ITrtModule {
  public:
    struct Spec {
        DType dtype;
        std::vector<std::int64_t> shape;
    };
    std::map<std::string, Spec> inputs;
    std::map<std::string, Spec> outputs;
    std::map<std::string, std::vector<std::int64_t>> min_shapes;
    std::map<std::string, std::vector<std::int64_t>> max_shapes;
    int32_t profiles{1};
    bool healthy{true};

    std::vector<float> last_coords;
    std::vector<std::int32_t> last_labels;
    float last_first_pixel{0.0F};
    std::vector<std::vector<float>> storage;
    bool inject_nan_iou{false};
    bool inject_nan_mask{false};

    TensorMap forward(const TensorMap& in) override {
        storage.clear();
        if (in.count("pixel_values")) {
            const auto& pv = in.at("pixel_values");
            last_first_pixel = static_cast<const float*>(pv.data)[0];
        }
        if (in.count("point_coords")) {
            const auto& c = in.at("point_coords");
            const auto* ptr = static_cast<const float*>(c.data);
            last_coords.assign(ptr, ptr + static_cast<std::size_t>(c.shape[1] * 2));
        }
        if (in.count("point_labels")) {
            const auto& l = in.at("point_labels");
            const auto* ptr = static_cast<const std::int32_t*>(l.data);
            last_labels.assign(ptr, ptr + static_cast<std::size_t>(l.shape[1]));
        }
        TensorMap out;
        for (const auto& [name, spec] : outputs) {
            std::size_t count = 1;
            for (const auto d : spec.shape)
                count *= static_cast<std::size_t>(d);
            storage.emplace_back(count, 0.25F);
            if (name == "iou_scores") {
                storage.back() = {0.1F, 0.5F, 0.9F};
                if (inject_nan_iou)
                    storage.back()[1] = std::numeric_limits<float>::quiet_NaN();
            } else if (name == "pred_masks" && inject_nan_mask) {
                storage.back()[0] = std::numeric_limits<float>::infinity();
            }
            Tensor t;
            t.data = storage.back().data();
            t.shape = spec.shape;
            t.dtype = spec.dtype;
            out.emplace(name, t);
        }
        return out;
    }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::runtime_error("unused");
    }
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
    bool has_input(const std::string& name) const override { return inputs.count(name) > 0; }
    bool has_output(const std::string& name) const override { return outputs.count(name) > 0; }
    DType tensor_dtype(const std::string& name) const override {
        if (inputs.count(name))
            return inputs.at(name).dtype;
        return outputs.at(name).dtype;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (inputs.count(name))
            return inputs.at(name).shape;
        return outputs.at(name).shape;
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t,
                                             ProfileShapeSelector selector) const override {
        if (selector == ProfileShapeSelector::kMin)
            return min_shapes.at(name);
        return max_shapes.at(name);
    }
    int32_t optimization_profile_count() const override { return profiles; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        return static_cast<int32_t>(tensor_shape(name).size());
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return healthy; }
    void keep_alive(std::shared_ptr<void>) override {}
};

std::unique_ptr<FakeTrtModule> make_vision() {
    auto m = std::make_unique<FakeTrtModule>();
    m->inputs["pixel_values"] = {DType::kFloat32, {1, 3, 1024, 1024}};
    m->outputs["image_embeddings_0"] = {DType::kFloat32, {1, 32, 256, 256}};
    m->outputs["image_embeddings_1"] = {DType::kFloat32, {1, 64, 128, 128}};
    m->outputs["image_embeddings_2"] = {DType::kFloat32, {1, 256, 64, 64}};
    return m;
}

std::unique_ptr<FakeTrtModule> make_decoder(int32_t max_pts = 64) {
    auto m = std::make_unique<FakeTrtModule>();
    m->inputs["image_embeddings_0"] = {DType::kFloat32, {1, 32, 256, 256}};
    m->inputs["image_embeddings_1"] = {DType::kFloat32, {1, 64, 128, 128}};
    m->inputs["image_embeddings_2"] = {DType::kFloat32, {1, 256, 64, 64}};
    m->inputs["point_coords"] = {DType::kFloat32, {1, -1, 2}};
    m->inputs["point_labels"] = {DType::kInt32, {1, -1}};
    m->min_shapes["point_coords"] = {1, 1, 2};
    m->max_shapes["point_coords"] = {1, max_pts, 2};
    m->min_shapes["point_labels"] = {1, 1};
    m->max_shapes["point_labels"] = {1, max_pts};
    m->outputs["pred_masks"] = {DType::kFloat32, {1, 3, 256, 256}};
    m->outputs["iou_scores"] = {DType::kFloat32, {1, 3}};
    m->outputs["object_score_logits"] = {DType::kFloat32, {1, 1}};
    return m;
}

std::vector<char> to_bytes(const std::string& s) {
    return {s.begin(), s.end()};
}

RuntimeMetadata valid_metadata() {
    return parse_runtime_json(to_bytes(R"({
        "image_size": 1024,
        "low_res_mask_size": 256,
        "num_multimask_outputs": 3,
        "max_prompt_points": 64,
        "point_pad_value": -10,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225]
    })"));
}

void test_metadata_validation() {
    const auto meta = valid_metadata();
    check(meta.preprocess.image_size == 1024, "valid image_size");
    check(meta.max_prompt_points == 64, "valid max_prompt_points");

    // Duplicate key rejected
    expect_throws(
        [] {
            parse_runtime_json(to_bytes(R"({
                "image_size": 1024, "image_size": 1024,
                "low_res_mask_size": 256, "num_multimask_outputs": 3,
                "max_prompt_points": 64, "point_pad_value": -10,
                "rescale_factor": 0.00392156862745098,
                "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]
            })"));
        },
        "duplicate key must be rejected");

    // Fractional integer rejected
    expect_throws(
        [] {
            parse_runtime_json(to_bytes(R"({
                "image_size": 1024.5,
                "low_res_mask_size": 256, "num_multimask_outputs": 3,
                "max_prompt_points": 64, "point_pad_value": -10,
                "rescale_factor": 0.00392156862745098,
                "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]
            })"));
        },
        "fractional image_size must be rejected");

    // Unsigned 64-bit integer that wraps to -10 in int64_t must be rejected
    expect_throws(
        [] {
            parse_runtime_json(to_bytes(R"({
                "image_size": 1024, "low_res_mask_size": 256, "num_multimask_outputs": 3,
                "max_prompt_points": 64, "point_pad_value": 18446744073709551606,
                "rescale_factor": 0.00392156862745098,
                "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]
            })"));
        },
        "wrapping uint64 point_pad_value must be rejected");

    // Zero std rejected
    expect_throws(
        [] {
            parse_runtime_json(to_bytes(R"({
                "image_size": 1024, "low_res_mask_size": 256, "num_multimask_outputs": 3,
                "max_prompt_points": 64, "point_pad_value": -10,
                "rescale_factor": 0.00392156862745098,
                "image_mean": [0.485, 0.456, 0.406], "image_std": [0.0, 0.224, 0.225]
            })"));
        },
        "zero std must be rejected");

    // Underflowing rescale_factor reciprocal overflow rejected
    expect_throws(
        [] {
            parse_runtime_json(to_bytes(R"({
                "image_size": 1024, "low_res_mask_size": 256, "num_multimask_outputs": 3,
                "max_prompt_points": 64, "point_pad_value": -10,
                "rescale_factor": 1e-45,
                "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]
            })"));
        },
        "overflowing reciprocal must be rejected");
}

void test_pipeline_execution_and_validation() {
    auto ve = make_vision();
    auto* ve_raw = ve.get();
    auto dec = make_decoder(64);
    auto* dec_raw = dec.get();
    EdgeTamPipeline pipe(std::move(ve), std::move(dec), valid_metadata(), "image_points_to_masks");

    check(std::string(pipe.task()) == "image_points_to_masks", "primary task matches bundle");
    check(pipe.task_bindings().size() == 2, "binds both point and box tasks");

    std::vector<std::uint8_t> img_u8(20 * 40 * 3, 128);
    internal::ImageView view{img_u8.data(), img_u8.size(), 20, 40, 3, internal::ImageFormat::UInt8};

    // Float32 input must preserve 0.5F without uint8 quantization to 128/255.
    std::vector<float> img_f32(20 * 40 * 3, 0.5F);
    internal::ImageView f32_view{
        img_f32.data(), img_f32.size() * sizeof(float), 20, 40, 3, internal::ImageFormat::Float32};
    internal::PointPrompt f32_pt{{10.0F, 5.0F}, true};
    (void)pipe.run(internal::ImagePointsToMasksRequest{f32_view, {&f32_pt, 1}}, {});
    const float expected_red_half = (0.5F - 0.485F) / 0.229F;
    check(std::abs(ve_raw->last_first_pixel - expected_red_half) < 1e-5F,
          "float32 preprocessing preserves exact 0.5F without byte quantization");

    // Point prompt scales (10, 5) -> (256, 256) and appends trailing pad (-1)
    internal::PointPrompt pts[2] = {{{10.0F, 5.0F}, true}, {{30.0F, 15.0F}, false}};
    auto res = pipe.run(internal::ImagePointsToMasksRequest{view, {pts, 2}}, {});
    check(res.count == 3 && res.height == 20 && res.width == 40, "point result geometry");
    check(res.predicted_iou.size() == 3 && std::abs(res.predicted_iou[2] - 0.9F) < 1e-6F,
          "predicted_iou returned");
    check(res.low_res_logits.size() == 3 * 256 * 256 && res.low_res_height == 256 &&
              res.low_res_width == 256,
          "low_res_logits populated");
    check(dec_raw->last_labels == std::vector<std::int32_t>({1, 0, -1}),
          "point labels include trailing -1 pad");
    check(std::abs(dec_raw->last_coords[0] - 256.0F) < 1e-4F &&
              std::abs(dec_raw->last_coords[1] - 256.0F) < 1e-4F,
          "point coordinates scaled to 1024x1024");

    // Box prompt maps to labels {2, 3, -1}
    auto box_res = pipe.run(internal::ImageBoxToMasksRequest{view, {4.0F, 2.0F, 20.0F, 10.0F}}, {});
    check(box_res.count == 3 && box_res.height == 20 && box_res.width == 40, "box result geometry");
    check(dec_raw->last_labels == std::vector<std::int32_t>({2, 3, -1}),
          "box labels use corner tokens 2, 3 and pad -1");
    check(std::abs(dec_raw->last_coords[0] - 102.4F) < 1e-3F &&
              std::abs(dec_raw->last_coords[3] - 512.0F) < 1e-3F,
          "box coordinates scaled to 1024x1024");

    // Rejections
    expect_throws([&] { (void)pipe.run(internal::ImagePointsToMasksRequest{view, {}}, {}); },
                  "empty points rejected");
    internal::PointPrompt bad_pt{{std::numeric_limits<float>::quiet_NaN(), 1.0F}, true};
    expect_throws(
        [&] { (void)pipe.run(internal::ImagePointsToMasksRequest{view, {&bad_pt, 1}}, {}); },
        "NaN point rejected");
    expect_throws(
        [&] {
            (void)pipe.run(internal::ImageBoxToMasksRequest{view, {20.0F, 2.0F, 10.0F, 10.0F}}, {});
        },
        "inverted box rejected");

    // NaN output rejected
    dec_raw->inject_nan_iou = true;
    expect_throws([&] { (void)pipe.run(internal::ImagePointsToMasksRequest{view, {pts, 1}}, {}); },
                  "NaN IoU rejected");
    dec_raw->inject_nan_iou = false;
    dec_raw->inject_nan_mask = true;
    expect_throws([&] { (void)pipe.run(internal::ImagePointsToMasksRequest{view, {pts, 1}}, {}); },
                  "Inf mask logit rejected");
    dec_raw->inject_nan_mask = false;

    // Profile mismatch rejected at load
    expect_throws(
        [] {
            auto bad_dec = make_decoder(32);
            EdgeTamPipeline bad(make_vision(), std::move(bad_dec), valid_metadata(),
                                "image_points_to_masks");
        },
        "profile max mismatch rejected at load");
}

} // namespace

int main() {
    test_metadata_validation();
    test_pipeline_execution_and_validation();
    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    return 0;
}

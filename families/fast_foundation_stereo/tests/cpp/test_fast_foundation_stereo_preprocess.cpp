/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fast_foundation_stereo/runtime/stereo_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

class FakeTrtModule final : public trtmc::ITrtModule {
  public:
    FakeTrtModule(bool has_disparity, trtmc::DType disparity_dtype,
                  std::vector<int64_t> disparity_shape)
        : has_disparity_(has_disparity), disparity_dtype_(disparity_dtype),
          disparity_shape_(std::move(disparity_shape)) {}

    trtmc::TensorMap forward(const trtmc::TensorMap&) override { return {}; }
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
    std::vector<trtmc::TensorInfo> images{
        {"left", {1, 3, 704, 704}, trtmc::DType::kFloat32, true},
        {"right", {1, 3, 704, 704}, trtmc::DType::kFloat32, true}};
    bool has_input(const std::string& name) const override {
        return std::any_of(images.begin(), images.end(),
                           [&](const auto& i) { return i.is_input && i.name == name; });
    }
    bool has_output(const std::string& name) const override {
        return name == "disp" && has_disparity_;
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        for (const auto& image : images)
            if (image.name == name)
                return image.dtype;
        return disparity_dtype_;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        for (const auto& image : images)
            if (image.name == name)
                return image.shape;
        return disparity_shape_;
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string& name, void* pointer,
                       const std::vector<int64_t>&) override {
        bind_external(name, pointer);
    }
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool has_disparity_;
    trtmc::DType disparity_dtype_;
    std::vector<int64_t> disparity_shape_;
};

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

void check_close(float actual, float expected, const char* name) {
    if (std::fabs(actual - expected) > 1.0e-6F) {
        std::cerr << "FAIL: " << name << " actual=" << actual << " expected=" << expected << '\n';
        ++failures;
    }
}

void test_preprocess_matches_rgb_chw_replication_contract() {
    constexpr int32_t height = 700;
    constexpr int32_t width = 700;
    std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3, 0.0F);
    pixels[0] = 0.25F;
    pixels[1] = 0.5F;
    pixels[2] = 1.0F;
    const auto last = pixels.size() - 3;
    pixels[last] = 0.75F;
    pixels[last + 1] = 0.125F;
    pixels[last + 2] = 0.625F;

    std::vector<float> output;
    trtmc::prepare_fast_foundation_stereo_image(pixels.data(), height, width, output);
    check(output.size() == static_cast<std::size_t>(3) * 704 * 704,
          "stereo preprocess output size");
    if (output.size() != static_cast<std::size_t>(3) * 704 * 704)
        return;

    // Top-left padding replicates source pixel (0,0), then HWC becomes CHW.
    check_close(output[0], 0.25F * 255.0F, "stereo red top-left replicate");
    check_close(output[704 * 704], 0.5F * 255.0F, "stereo green top-left replicate");
    check_close(output[2 * 704 * 704], 255.0F, "stereo blue top-left replicate");

    const auto bottom_right = static_cast<std::size_t>(704) * 704 - 1;
    check_close(output[bottom_right], 0.75F * 255.0F, "stereo red bottom-right replicate");
    check_close(output[704 * 704 + bottom_right], 0.125F * 255.0F,
                "stereo green bottom-right replicate");
}

void test_preprocess_is_bitwise_equivalent_to_reference() {
    constexpr int32_t height = 700;
    constexpr int32_t width = 700;
    constexpr int32_t engine_height = 704;
    constexpr int32_t engine_width = 704;
    constexpr int32_t pad_top = 2;
    constexpr int32_t pad_left = 2;
    std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3);
    for (std::size_t index = 0; index < pixels.size(); ++index) {
        pixels[index] = static_cast<float>((index * 17 + 5) % 1021) / 1021.0F;
    }

    std::vector<float> expected(static_cast<std::size_t>(3) * engine_height * engine_width);
    for (int32_t channel = 0; channel < 3; ++channel) {
        for (int32_t y = 0; y < engine_height; ++y) {
            const int32_t source_y = std::clamp(y - pad_top, 0, height - 1);
            for (int32_t x = 0; x < engine_width; ++x) {
                const int32_t source_x = std::clamp(x - pad_left, 0, width - 1);
                const auto source_index =
                    (static_cast<std::size_t>(source_y) * width + source_x) * 3 + channel;
                const auto output_index =
                    (static_cast<std::size_t>(channel) * engine_height + y) * engine_width + x;
                expected[output_index] = pixels[source_index] * 255.0F;
            }
        }
    }

    std::vector<float> actual;
    trtmc::prepare_fast_foundation_stereo_image(pixels.data(), height, width, actual);
    check(actual.size() == expected.size(), "stereo preprocess bitwise reference size");
    if (actual.size() == expected.size()) {
        check(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)) == 0,
              "stereo preprocess bitwise reference values");
    }
}

void test_preprocess_rejects_invalid_input() {
    std::vector<float> output;
    bool null_threw = false;
    try {
        trtmc::prepare_fast_foundation_stereo_image(nullptr, 700, 700, output);
    } catch (const std::invalid_argument&) {
        null_threw = true;
    }
    check(null_threw, "stereo preprocess rejects null image");

    float pixel = 0.0F;
    bool shape_threw = false;
    try {
        trtmc::prepare_fast_foundation_stereo_image(&pixel, 699, 700, output);
    } catch (const std::invalid_argument&) {
        shape_threw = true;
    }
    check(shape_threw, "stereo preprocess rejects wrong shape");
}

bool pipeline_construction_throws(bool has_disparity, trtmc::DType disparity_dtype,
                                  std::vector<int64_t> disparity_shape) {
    auto feature =
        std::make_unique<FakeTrtModule>(false, trtmc::DType::kFloat32, std::vector<int64_t>{});
    auto post =
        std::make_unique<FakeTrtModule>(has_disparity, disparity_dtype, std::move(disparity_shape));
    try {
        trtmc::FastFoundationStereoPipeline pipeline(std::move(feature), std::move(post), "test");
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

void test_pipeline_validates_disparity_engine_contract() {
    const std::vector<int64_t> expected_shape{1, 1, 704, 704};
    check(!pipeline_construction_throws(true, trtmc::DType::kFloat32, expected_shape),
          "stereo pipeline accepts exact disparity contract");
    check(pipeline_construction_throws(false, trtmc::DType::kFloat32, expected_shape),
          "stereo pipeline rejects missing disparity output");
    check(pipeline_construction_throws(true, trtmc::DType::kFloat16, expected_shape),
          "stereo pipeline rejects disparity dtype mismatch");
    check(pipeline_construction_throws(true, trtmc::DType::kFloat32, {1, 704, 704}),
          "stereo pipeline rejects disparity shape mismatch");
}

void test_feature_upload_requires_exact_engine_inputs() {
    using namespace trtmc;
    for (const std::size_t side : {0U, 1U}) {
        const auto rejected = [side](auto invalidate) {
            auto feature =
                std::make_unique<FakeTrtModule>(false, DType::kFloat32, std::vector<int64_t>{});
            invalidate(feature->images.at(side));
            auto post = std::make_unique<FakeTrtModule>(true, DType::kFloat32,
                                                        std::vector<int64_t>{1, 1, 704, 704});
            try {
                FastFoundationStereoPipeline model(std::move(feature), std::move(post), "test");
            } catch (const std::runtime_error&) {
                return true;
            }
            return false;
        };
        check(rejected([](TensorInfo& i) { i.is_input = false; }), "refuse upload to an output");
        check(rejected([](TensorInfo& i) { i.dtype = DType::kFloat16; }),
              "refuse upload into a half-sized element");
        check(rejected([](TensorInfo& i) { i.shape.back() = 700; }),
              "refuse upload to a smaller engine input");
    }
}

void test_semantic_task_rejects_invalid_pairs_before_cuda() {
    using namespace trtmc;
    using namespace trtmc::internal;
    auto feature = std::make_unique<FakeTrtModule>(false, DType::kFloat32, std::vector<int64_t>{});
    auto post = std::make_unique<FakeTrtModule>(true, DType::kFloat32,
                                                std::vector<int64_t>{1, 1, 704, 704});
    FastFoundationStereoPipeline model(std::move(feature), std::move(post), "test");
    const auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings.at(0).key.id == IStereoImagesToDisparity::kTask &&
              bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
              bindings[0].fields.empty(),
          "one stereo disparity v1.0 binding");
    auto& task = *static_cast<IStereoImagesToDisparity*>(bindings.at(0).implementation);
    std::vector<float> pixels(700 * 700 * 3, 0.5F);
    const ImageView image{pixels.data(),       pixels.size() * sizeof(float), 700, 700, 3,
                          ImageFormat::Float32};
    const auto rejects = [&](StereoImagesToDisparityRequest pair, ConfigView options) {
        try {
            (void)task.run(pair, options);
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    auto invalid = image;
    invalid.height = 699;
    check(rejects({image, invalid}, {}), "reject mismatched right view before GPU work");
    invalid = image;
    --invalid.byte_size;
    check(rejects({invalid, image}, {}), "reject truncated left image");
    pixels.back() = std::numeric_limits<float>::quiet_NaN();
    check(rejects({image, image}, {}), "reject nonfinite input");
    pixels.back() = 0.5F;
    const ConfigEntry option[] = {{"max_disparity", std::int64_t{12}}};
    check(rejects({image, image}, option), "no per-request disparity override");
}

void test_original_left_grid_disparity() {
    std::vector<float> padded(704 * 704, -500.0F);
    for (int y = 0; y < 700; ++y)
        for (int x = 0; x < 700; ++x)
            padded[(y + 2) * 704 + x + 2] = float(y * 700 + x) / 4.0F - 1.0F;
    auto result = trtmc::crop_fast_foundation_stereo_output({padded.data(), padded.size()});
    const auto& map = result.disparity;
    check(map.rows == 700 && map.columns == 700 && map.values.size() == 700 * 700,
          "one disparity per original left-image pixel");
    bool accurate = true;
    for (std::size_t i = 0; i < map.values.size(); ++i)
        accurate &= map.values[i] == std::max(0.0F, static_cast<float>(i) / 4.0F - 1.0F);
    check(accurate, "discard the two-pixel border and retain nonnegative subpixel disparity");
}

} // namespace

int main() {
    test_preprocess_matches_rgb_chw_replication_contract();
    test_preprocess_is_bitwise_equivalent_to_reference();
    test_preprocess_rejects_invalid_input();
    test_pipeline_validates_disparity_engine_contract();
    test_feature_upload_requires_exact_engine_inputs();
    test_semantic_task_rejects_invalid_pairs_before_cuda();
    test_original_left_grid_disparity();
    if (failures == 0)
        std::cout << "All Fast Foundation Stereo preprocess tests passed\n";
    return failures == 0 ? 0 : 1;
}

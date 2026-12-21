/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dinov3/runtime/pipeline.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++g_failures;
    }
}

class FakeDinov3Module final : public trtmc::ITrtModule {
  public:
    explicit FakeDinov3Module(bool include_pooler = true, bool expose_device_outputs = false,
                              bool dynamic_input = false)
        : include_pooler_(include_pooler), expose_device_outputs_(expose_device_outputs),
          dynamic_input_(dynamic_input) {}

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++forward_calls;
        const auto input = inputs.find("pixel_values");
        if (input != inputs.end() && input->second.data != nullptr) {
            input_shape = input->second.shape;
            input_dtype = input->second.dtype;
            const auto* values = static_cast<const float*>(input->second.data);
            input_values.assign(values, values + input->second.numel());
        }
        trtmc::TensorMap outputs{
            {"last_hidden_state", {hidden_.data(), result_shape, trtmc::DType::kFloat32}}};
        if (include_pooler_)
            outputs.emplace("pooler_output",
                            trtmc::Tensor{pooler_.data(), {1, 2}, trtmc::DType::kFloat32});
        return outputs;
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override { ++forward_async_calls; }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override {
        return {{"pixel_values", {1, 3, 1, 1}, trtmc::DType::kFloat32, true}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {
            {"last_hidden_state", {1, 3, 2}, trtmc::DType::kFloat32, false},
            {"pooler_output", {1, 2}, trtmc::DType::kFloat32, false},
        };
    }
    bool has_input(const std::string& name) const override { return name == "pixel_values"; }
    bool has_output(const std::string& name) const override {
        return name == "last_hidden_state" || (include_pooler_ && name == "pooler_output");
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        require_known_name(name);
        return trtmc::DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        require_known_name(name);
        if (name == "pixel_values")
            return engine_input_shape;
        return name == "pooler_output" ? std::vector<int64_t>{1, 2} : std::vector<int64_t>{1, 3, 2};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {1, 3, 1, 1};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& name) const override {
        require_known_name(name);
        if (!expose_device_outputs_)
            return nullptr;
        if (name == "last_hidden_state")
            return const_cast<float*>(hidden_.data());
        if (name == "pooler_output" && include_pooler_)
            return const_cast<float*>(pooler_.data());
        return nullptr;
    }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string& name, void* pointer,
                       const std::vector<int64_t>&) override {
        bind_external(name, pointer);
    }
    int32_t input_rank(const std::string& name) const override {
        return name == "pixel_values" ? 4 : 0;
    }
    bool input_is_dynamic(const std::string& name) const override {
        return name == "pixel_values" && dynamic_input_;
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    std::vector<int64_t> input_shape;
    std::vector<int64_t> engine_input_shape{1, 3, 1, 1};
    std::vector<int64_t> result_shape{1, 3, 2};
    std::vector<float> input_values;
    trtmc::DType input_dtype{trtmc::DType::kInt8};
    int forward_calls{0};
    int forward_async_calls{0};

  private:
    void require_known_name(const std::string& name) const {
        if (!has_input(name) && !has_output(name))
            throw std::runtime_error("unexpected tensor introspection: " + name);
    }

    bool include_pooler_{true};
    bool expose_device_outputs_{false};
    bool dynamic_input_{false};
    std::vector<float> hidden_{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    std::vector<float> pooler_{7.0F, 8.0F};
};

class PlainTask final : public trtmc::ITask {
  public:
    const char* task() const noexcept override { return "plain"; }
};

trtmc::Dinov3PreprocessConfig identity_config() {
    trtmc::Dinov3PreprocessConfig config;
    config.input_image_h = 1;
    config.input_image_w = 1;
    config.image_mean = {0.0F, 0.0F, 0.0F};
    config.image_std = {1.0F, 1.0F, 1.0F};
    return config;
}

void test_pipeline_returns_both_named_outputs_with_shapes() {
    auto module = std::make_unique<FakeDinov3Module>();
    auto* module_ptr = module.get();
    trtmc::Dinov3ImageFeaturePipeline pipeline(std::move(module), identity_config(),
                                               "facebook/dinov3-vits16-pretrain-lvd1689m");
    auto* extractor = dynamic_cast<trtmc::IImageFeatureExtractor*>(&pipeline);
    check(extractor != nullptr, "DINOv3 exposes the image-feature capability");
    if (extractor == nullptr)
        return;
    const std::vector<float> image{0.25F, 0.5F, 0.75F};
    const auto result = extractor->extract_image_features(image.data(), 1, 1);

    check(result.last_hidden_state_shape == std::vector<int64_t>({1, 3, 2}),
          "DINOv3 last_hidden_state shape");
    check(result.last_hidden_state == std::vector<float>({1, 2, 3, 4, 5, 6}),
          "DINOv3 last_hidden_state data");
    check(result.pooler_output_shape == std::vector<int64_t>({1, 2}), "DINOv3 pooler_output shape");
    check(result.pooler_output == std::vector<float>({7, 8}), "DINOv3 pooler_output data");
    check(module_ptr->input_shape == std::vector<int64_t>({1, 3, 1, 1}),
          "DINOv3 engine receives NCHW input");
    check(module_ptr->input_dtype == trtmc::DType::kFloat32,
          "DINOv3 engine receives float32 input");
    check(module_ptr->input_values == image, "DINOv3 engine receives channel-first values");
    check(std::string(pipeline.task()) == trtmc::IImageFeatureExtractor::kTask,
          "DINOv3 image-feature task");
}

void test_pipeline_requires_pooler_output() {
    trtmc::Dinov3ImageFeaturePipeline pipeline(std::make_unique<FakeDinov3Module>(false),
                                               identity_config());
    const std::vector<float> image(3, 0.0F);
    bool threw = false;
    try {
        (void)pipeline.extract_image_features(image.data(), 1, 1);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "DINOv3 missing pooler_output rejected");
}

void test_dynamic_engine_uses_runtime_shape_fallback() {
    auto module = std::make_unique<FakeDinov3Module>(true, true, true);
    auto* module_ptr = module.get();
    trtmc::Dinov3ImageFeaturePipeline pipeline(std::move(module), identity_config());
    const std::vector<float> image{0.25F, 0.5F, 0.75F};
    const auto result = pipeline.extract_image_features(image.data(), 1, 1);

    check(module_ptr->forward_calls == 1, "DINOv3 dynamic engine uses synchronous fallback");
    check(module_ptr->forward_async_calls == 0, "DINOv3 dynamic engine skips direct output path");
    check(result.pooler_output == std::vector<float>({7, 8}),
          "DINOv3 dynamic fallback preserves explicit pooler output");
}

void test_image_feature_capability_is_opt_in() {
    PlainTask pipeline;
    trtmc::ITask* base = &pipeline;
    check(dynamic_cast<trtmc::IImageFeatureExtractor*>(base) == nullptr,
          "ordinary pipelines do not expose image-feature extraction");
}

void test_pipeline_rejects_invalid_module() {
    bool threw = false;
    try {
        trtmc::Dinov3ImageFeaturePipeline pipeline(nullptr);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "DINOv3 null module rejected");
}

void test_bound_features() {
    using Role = trtmc::internal::ImageFeatureTokenRole;
    using Task = trtmc::internal::IImageToTokenAndPooledFeatures;
    for (const auto layout : {trtmc::Dinov3FeatureLayout{1, 1, 1, Role::Class},
                              trtmc::Dinov3FeatureLayout{1, 2, 0, Role::GlobalPooled}}) {
        auto engine = std::make_unique<FakeDinov3Module>();
        auto* spy = engine.get();
        auto prep = identity_config();
        prep.input_image_w = static_cast<int32_t>(layout.grid_columns);
        spy->engine_input_shape.back() = prep.input_image_w;
        trtmc::Dinov3ImageFeaturePipeline pipeline(std::move(engine), prep, "", layout);
        auto bindings = pipeline.task_bindings();
        check(bindings.size() == 1 && bindings[0].key.id == Task::kTask &&
                  bindings[0].key.major == 1 && bindings[0].key.minor == 0,
              "semantic feature binding");
        auto& task = *static_cast<Task*>(bindings[0].implementation);
        const std::uint8_t pixels[] = {0, 128, 255};
        const trtmc::internal::ImageView rgb{
            pixels, sizeof(pixels), 1, 1, 3, trtmc::internal::ImageFormat::UInt8};
        auto reject = [&](trtmc::internal::ImageView invalid,
                          trtmc::internal::ConfigView options = {}) {
            bool rejected = false;
            try {
                (void)task.run({invalid}, options);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected && spy->forward_calls == 0, "invalid image must not execute an engine");
        };
        auto malformed = rgb;
        malformed.byte_size--;
        reject(malformed);
        malformed = rgb;
        malformed.channels = 0;
        reject(malformed);
        alignas(float) std::uint8_t storage[sizeof(float) * 3 + 1]{};
        reject({storage + 1, sizeof(float) * 3, 1, 1, 3, trtmc::internal::ImageFormat::Float32});
        const float bad[] = {0, std::numeric_limits<float>::quiet_NaN(), 1};
        reject({bad, sizeof(bad), 1, 1, 3, trtmc::internal::ImageFormat::Float32});
        const trtmc::internal::ConfigEntry unknown{"unused", std::int64_t{1}};
        reject(rgb, {&unknown, 1});
        const auto features = task.run({rgb}, {});
        check(spy->forward_calls == 1 &&
                  features.tokens.features.values == std::vector<float>({1, 2, 3, 4, 5, 6}) &&
                  features.tokens.features.rows == 3 && features.tokens.features.columns == 2 &&
                  features.pooled.values == std::vector<float>({7, 8}),
              "one evaluation preserves complete separate outputs");
        const auto& meta = features.tokens.tokens;
        check(meta.size() == 3 && meta[0].role == layout.global_role &&
                  features.tokens.grid_columns == layout.grid_columns &&
                  features.pooled.normalization == "none",
              "feature roles and pooling normalization");
        if (layout.global_role == Role::Class) {
            check(meta[1].role == Role::Register && meta[2].role == Role::Patch &&
                      meta[2].x_max == 1 && features.pooled.pooling == "class_token",
                  "ViT class/register ordering");
        } else {
            check(meta[1].role == Role::Patch && meta[1].grid_column == 0 &&
                      meta[1].x_max == 0.5F && meta[2].grid_column == 1 && meta[2].x_min == 0.5F &&
                      features.pooled.pooling == "global_average",
                  "ConvNeXt pooled row and rectangular grid");
        }
        const float normalized[] = {0, 128 / 255.F, 1};
        const auto first_input = spy->input_values;
        const auto repeated = task.run(
            {{normalized, sizeof(normalized), 1, 1, 3, trtmc::internal::ImageFormat::Float32}}, {});
        check(spy->input_values == first_input &&
                  repeated.tokens.features.values == features.tokens.features.values &&
                  spy->forward_calls == 2,
              "byte and normalized inputs reach identical features");
        spy->result_shape = {1, INT32_MAX, 2};
        bool rejected = false;
        try {
            (void)task.run({rgb}, {});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "inconsistent output geometry rejected before accessing feature rows");
        spy->result_shape = {1, 3, 2};
        check(task.run({rgb}, {}).pooled.values == features.pooled.values,
              "valid features after malformed engine output");
    }
    auto inconsistent = identity_config();
    inconsistent.input_image_w = INT32_MAX;
    bool rejected = false;
    try {
        trtmc::Dinov3ImageFeaturePipeline mismatched(
            std::make_unique<FakeDinov3Module>(), inconsistent, "",
            trtmc::Dinov3FeatureLayout{1, 1, 1, Role::Class});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "preprocessing size must match the engine before allocating resampled pixels");
}
} // namespace

int main() {
    test_pipeline_returns_both_named_outputs_with_shapes();
    test_bound_features();
    test_pipeline_requires_pooler_output();
    test_dynamic_engine_uses_runtime_shape_fallback();
    test_image_feature_capability_is_opt_in();
    test_pipeline_rejects_invalid_module();

    if (g_failures != 0) {
        std::cerr << g_failures << " DINOv3 pipeline test(s) failed\n";
        return 1;
    }
    return 0;
}

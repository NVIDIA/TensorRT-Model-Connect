/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ijepa/runtime/pipeline.h"

#include <cmath>
#include <cstdint>
#include <iostream>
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

class FakeTrtModule final : public trtmc::ITrtModule {
  public:
    std::vector<trtmc::TensorInfo> inputs;
    std::vector<trtmc::TensorInfo> outputs;
    std::vector<float> fake_output;

    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        trtmc::Tensor out;
        out.data = fake_output.data();
        out.shape = outputs.at(0).shape;
        out.dtype = outputs.at(0).dtype;
        return {{outputs.at(0).name, out}};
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
    std::vector<trtmc::TensorInfo> input_info() const override { return inputs; }
    std::vector<trtmc::TensorInfo> output_info() const override { return outputs; }
    bool has_input(const std::string& name) const override {
        for (const auto& info : inputs) {
            if (info.name == name)
                return true;
        }
        return false;
    }
    bool has_output(const std::string& name) const override {
        for (const auto& info : outputs) {
            if (info.name == name)
                return true;
        }
        return false;
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        for (const auto& info : inputs) {
            if (info.name == name)
                return info.dtype;
        }
        for (const auto& info : outputs) {
            if (info.name == name)
                return info.dtype;
        }
        throw std::runtime_error("unknown tensor: " + name);
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        for (const auto& info : inputs) {
            if (info.name == name)
                return info.shape;
        }
        for (const auto& info : outputs) {
            if (info.name == name)
                return info.shape;
        }
        throw std::runtime_error("unknown tensor: " + name);
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};

trtmc::ijepa::RuntimeConfig tiny_config() {
    trtmc::ijepa::RuntimeConfig cfg;
    cfg.preprocess.input_image_h = 8;
    cfg.preprocess.input_image_w = 8;
    cfg.patch_h = 4;
    cfg.patch_w = 4;
    cfg.grid_rows = 2;
    cfg.grid_cols = 2;
    cfg.hidden_size = 6;
    cfg.resample = 2;
    return cfg;
}

std::unique_ptr<FakeTrtModule> make_engine(std::int64_t hidden_size,
                                           trtmc::DType out_dtype = trtmc::DType::kFloat32,
                                           std::int64_t in_h = 8) {
    auto engine = std::make_unique<FakeTrtModule>();
    engine->inputs.push_back({"pixel_values", {1, 3, in_h, 8}, trtmc::DType::kFloat32});
    engine->outputs.push_back({"last_hidden_state", {4, hidden_size}, out_dtype});
    engine->fake_output.resize(static_cast<std::size_t>(4 * hidden_size), 2.0F);
    return engine;
}

void test_load_rejects_mismatched_engine_io() {
    bool threw = false;
    try {
        trtmc::ijepa::Pipeline pipeline(make_engine(8), tiny_config(),
                                        "image_to_token_and_pooled_features");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "mismatched hidden_size is rejected at load");

    threw = false;
    try {
        trtmc::ijepa::Pipeline pipeline(make_engine(6, trtmc::DType::kFloat16), tiny_config(),
                                        "image_to_token_and_pooled_features");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "wrong output dtype is rejected at load");

    threw = false;
    try {
        trtmc::ijepa::Pipeline pipeline(make_engine(6, trtmc::DType::kFloat32, 16), tiny_config(),
                                        "image_to_token_and_pooled_features");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "wrong input shape is rejected at load");

    auto extra_out = make_engine(6);
    extra_out->outputs.push_back({"extra", {4, 6}, trtmc::DType::kFloat32});
    threw = false;
    try {
        trtmc::ijepa::Pipeline pipeline(std::move(extra_out), tiny_config(),
                                        "image_to_token_and_pooled_features");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "unexpected extra output is rejected at load");
}

void test_valid_pipeline_serves_all_three_tasks() {
    auto engine = make_engine(6);
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 6; ++c)
            engine->fake_output[r * 6 + c] = static_cast<float>(r + 1);
    }
    trtmc::ijepa::Pipeline pipeline(std::move(engine), tiny_config(),
                                    "image_to_token_and_pooled_features");
    check(pipeline.task_bindings().size() == 3, "pipeline binds all three feature tasks");

    std::vector<float> pixels(8U * 8U * 3U, 0.5F);
    trtmc::internal::ImageView view{};
    view.data = pixels.data();
    view.byte_size = pixels.size() * sizeof(float);
    view.height = 8;
    view.width = 8;
    view.channels = 3;
    view.format = trtmc::internal::ImageFormat::Float32;

    const auto joint =
        pipeline.run(trtmc::internal::ImageToTokenAndPooledFeaturesRequest{view}, {});
    const auto tokens = pipeline.run(trtmc::internal::ImageToTokenFeaturesRequest{view}, {});
    const auto pooled = pipeline.run(trtmc::internal::ImageToPooledFeaturesRequest{view}, {});

    check(joint.tokens.features.rows == 4 && joint.tokens.features.columns == 6,
          "joint task returns 4x6 tokens");
    check(joint.tokens.features.values == tokens.features.values,
          "token-only task matches joint tokens");
    check(joint.pooled.values == pooled.values && pooled.values.size() == 6,
          "pooled-only task matches joint pooled vector");
    check(std::abs(pooled.values[0] - 2.5F) < 1e-6F, "mean pooling averages rows 1..4 to 2.5");
    check(pooled.pooling == "mean" && pooled.normalization == "none",
          "pooling and normalization metadata are exact");
}

void test_runtime_json_rejects_duplicate_keys() {
    const std::string valid_json =
        R"({"input_image_h":224,"input_image_w":224,"patch_h":14,"patch_w":14,)"
        R"("grid_rows":16,"grid_cols":16,"hidden_size":1280,"resample":2,)"
        R"("image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],)"
        R"("rescale_factor":0.00392156862745098})";
    const auto parsed = trtmc::ijepa::parse_runtime_config(valid_json.data(), valid_json.size());
    check(parsed.hidden_size == 1280 && parsed.grid_rows == 16 && parsed.resample == 2,
          "valid runtime.json parses cleanly");

    const std::string dup_json =
        R"({"input_image_h":224,"input_image_h":224,"input_image_w":224,"patch_h":14,"patch_w":14,)"
        R"("grid_rows":16,"grid_cols":16,"hidden_size":1280,"resample":2,)"
        R"("image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],)"
        R"("rescale_factor":0.00392156862745098})";
    bool threw = false;
    try {
        (void)trtmc::ijepa::parse_runtime_config(dup_json.data(), dup_json.size());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "runtime.json with a duplicate key is rejected");
}

} // namespace

int main() {
    test_runtime_json_rejects_duplicate_keys();
    test_load_rejects_mismatched_engine_io();
    test_valid_pipeline_serves_all_three_tasks();
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ijepa pipeline: all checks passed\n";
    return 0;
}

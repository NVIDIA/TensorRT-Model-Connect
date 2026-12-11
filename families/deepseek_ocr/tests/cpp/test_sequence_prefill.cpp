/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_ocr/runtime/kv_cache.h"
#include "families/deepseek_ocr/runtime/pipeline.h"
#include "families/deepseek_ocr/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

struct CountingTextStats {
    std::int32_t calls{0};
    std::unordered_map<std::string, std::vector<std::int64_t>> shapes;
    std::unordered_map<std::string, std::vector<std::int64_t>> bound_shapes;
    std::unordered_map<std::string, std::vector<float>> float_values;
};

class CountingTextModule final : public trtmc::ITrtModule {
  public:
    CountingTextModule(std::shared_ptr<CountingTextStats> stats, bool prefill, cudaStream_t stream)
        : stats_(std::move(stats)), prefill_(prefill), stream_(stream),
          present_k_(prefill ? trtmc::DeviceTensor::zeros({8, 4}, trtmc::DType::kFloat32, stream)
                             : trtmc::DeviceTensor{}),
          present_v_(prefill ? trtmc::DeviceTensor::zeros({8, 4}, trtmc::DType::kFloat32, stream)
                             : trtmc::DeviceTensor{}) {}

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++stats_->calls;
        stats_->shapes.clear();
        stats_->float_values.clear();
        for (const auto& [name, tensor] : inputs) {
            stats_->shapes[name] = tensor.shape;
            if (tensor.dtype == trtmc::DType::kFloat32) {
                const auto* begin = static_cast<const float*>(tensor.data);
                stats_->float_values[name] =
                    std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(tensor.numel()));
            }
        }
        return {{"logits", trtmc::Tensor{logits_.data(), {1, 4}, trtmc::DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap& inputs) override { (void)forward(inputs); }
    void sync() override {}
    cudaStream_t stream() const override { return stream_; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return prefill_ ? 0 : 1; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override {
        return name == "token_id" || name == "position_id" || name == "attention_mask" ||
               name == "input_embed" || name == "use_input_embed" || name == "deepstack_active" ||
               name == "deepstack_embed_0" || name == "cache_k_0" || name == "cache_v_0";
    }
    bool has_output(const std::string& name) const override {
        return name == "logits" || name == "present_k_0" || name == "present_v_0";
    }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (name == "cache_k_0" || name == "cache_v_0")
            return {8, 4};
        return {};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return prefill_ ? 2 : 1; }
    void* device_ptr(const std::string& name) const override {
        if (name == "present_k_0")
            return const_cast<void*>(present_k_.data());
        if (name == "present_v_0")
            return const_cast<void*>(present_v_.data());
        return nullptr;
    }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string& name, void*,
                       const std::vector<std::int64_t>& shape) override {
        stats_->bound_shapes[name] = shape;
    }
    std::int32_t input_rank(const std::string& name) const override {
        return name == "token_id" || name == "position_id" ? 1 : 2;
    }
    bool input_is_dynamic(const std::string&) const override { return prefill_; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return !prefill_ || (present_k_.ok() && present_v_.ok()); }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::shared_ptr<CountingTextStats> stats_;
    bool prefill_{false};
    cudaStream_t stream_{nullptr};
    mutable trtmc::DeviceTensor present_k_;
    mutable trtmc::DeviceTensor present_v_;
    std::vector<float> logits_{0.1F, 0.2F, 0.9F, 0.3F};
};

class FakeSequenceVisionModule final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        return {{"image_features", trtmc::Tensor{features_.data(), {1, 4}, trtmc::DType::kFloat32}},
                {"deepstack_features_0",
                 trtmc::Tensor{deepstack_.data(), {1, 4}, trtmc::DType::kFloat32}}};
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
        return {{"pixel_values", {3, 4, 4}, trtmc::DType::kFloat32, true}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"image_features", {1, 4}, trtmc::DType::kFloat32, false}};
    }
    bool has_input(const std::string& name) const override { return name == "pixel_values"; }
    bool has_output(const std::string& name) const override {
        return name == "image_features" || name == "deepstack_features_0";
    }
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
    std::int32_t input_rank(const std::string&) const override { return 3; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::vector<float> features_{10.0F, 11.0F, 12.0F, 13.0F};
    std::vector<float> deepstack_{20.0F, 21.0F, 22.0F, 23.0F};
};

class FixedTokenizer final : public trtmc::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string&) const override { return {1, 2, 3}; }
    std::string decode(const std::vector<std::int32_t>&) const override { return "out"; }
    std::int32_t id_for_token(std::string_view) const override { return 0; }
    std::string token_for_id(std::int32_t) const override { return ""; }
};

void test_sequence_prefill_uses_one_text_launch(cudaStream_t stream) {
    auto decode_stats = std::make_shared<CountingTextStats>();
    auto prefill_stats = std::make_shared<CountingTextStats>();
    auto decoder = std::make_unique<CountingTextModule>(decode_stats, false, stream);
    auto prefill = std::make_unique<CountingTextModule>(prefill_stats, true, stream);
    auto vision = std::make_unique<FakeSequenceVisionModule>();
    auto cache = std::make_unique<trtmc::DeepseekOcrKvCache>(1, 8, 4, stream);

    trtmc::DeepseekOcrConfig config;
    config.vocab_size = 4;
    config.id_eos = 2;
    config.image_token_id = 1;
    config.vision_output_dim = 4;
    config.num_layers = 1;
    config.prefill_max_length = 8;

    trtmc::DeepseekOcrPreprocessConfig preprocess;
    preprocess.preprocessor_type = "simple_chw";
    preprocess.fixed_image_size = 4;
    preprocess.in_channels = 3;

    auto tokenizer = std::make_shared<FixedTokenizer>();
    trtmc::DeepseekOcrPipeline pipeline(std::move(decoder), std::move(vision), std::move(cache),
                                        config, preprocess, stream, tokenizer, "",
                                        std::move(prefill));

    float pixels[2 * 2 * 3] = {0.5F, 0.5F, 0.5F, 0.4F, 0.4F, 0.4F,
                               0.3F, 0.3F, 0.3F, 0.2F, 0.2F, 0.2F};
    const std::array<trtmc::internal::ConfigEntry, 2> cfg_entries{{
        {"max_new_tokens", std::int64_t{1}},
        {"eos_token_id", std::int64_t{2}},
    }};
    const std::array<trtmc::internal::ImagesTextPart, 2> parts{{
        trtmc::internal::TextPartView{"test"},
        trtmc::internal::ImageView{pixels, 2, 2, 3, 2 * 2 * 3},
    }};
    const trtmc::internal::ImagesTextMessage message{
        trtmc::internal::MessageRole::User,
        {parts.data(), parts.size()},
    };
    const trtmc::internal::ImagesTextToTextRequest request{{&message, 1}};
    const auto result = pipeline.run(request, {cfg_entries.data(), cfg_entries.size()});

    check(result.token_ids == std::vector<std::int32_t>{2},
          "sequence prefill: output remains correct");
    check(prefill_stats->calls == 1, "sequence prefill: one prefill launch");
    check(decode_stats->calls == 0, "sequence prefill: no prompt-linear decode launches");
    check(prefill_stats->shapes["token_id"] == std::vector<std::int64_t>{3},
          "sequence prefill: token shape");
    check(prefill_stats->shapes["input_embed"] == std::vector<std::int64_t>({3, 4}),
          "sequence prefill: input embed shape");
    check(prefill_stats->shapes["use_input_embed"] == std::vector<std::int64_t>({3, 1}),
          "sequence prefill: embed selector shape");
    check(prefill_stats->shapes["deepstack_embed_0"] == std::vector<std::int64_t>({3, 4}),
          "sequence prefill: deepstack embed shape");
    check(prefill_stats->shapes["deepstack_active"] == std::vector<std::int64_t>({3, 1}),
          "sequence prefill: deepstack selector shape");
    check(prefill_stats->float_values["use_input_embed"] == std::vector<float>({1.0F, 0.0F, 0.0F}),
          "sequence prefill: image embedding selected by position");
    check(prefill_stats->float_values["deepstack_active"] == std::vector<float>({1.0F, 0.0F, 0.0F}),
          "sequence prefill: deepstack selected by position");
    check(prefill_stats->bound_shapes["cache_k_0"] == std::vector<std::int64_t>({8, 4}),
          "sequence prefill: dynamic K cache binds at full profile length");
    check(prefill_stats->bound_shapes["cache_v_0"] == std::vector<std::int64_t>({8, 4}),
          "sequence prefill: dynamic V cache binds at full profile length");
}

} // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1)
        return 77;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess)
        return 77;
    { test_sequence_prefill_uses_one_text_launch(stream); }
    cudaStreamDestroy(stream);
    return failures == 0 ? 0 : 1;
}

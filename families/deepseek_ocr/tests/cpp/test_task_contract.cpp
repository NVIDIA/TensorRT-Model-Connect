/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_ocr/runtime/inference_state.h"
#include "families/deepseek_ocr/runtime/pipeline.h"
#include "families/deepseek_ocr/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

template <typename Exception, typename Fn>
void check_throws(Fn&& fn, const char* name) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << name << " (unexpected exception: " << e.what() << ")\n";
        ++failures;
        return;
    }
    std::cerr << "FAIL: " << name << " (expected exception not thrown)\n";
    ++failures;
}

class FakeTextModule final : public trtmc::ITrtModule {
  public:
    explicit FakeTextModule(std::int32_t vocab_size = 8) : vocab_size_(vocab_size) {}

    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        ++calls_;
        logits_.assign(static_cast<std::size_t>(vocab_size_), -10.0F);
        // Emit token 5 on first decode step, then EOS token 2.
        const std::int32_t next_token = (calls_ == 1) ? 5 : 2;
        logits_[static_cast<std::size_t>(next_token)] = 10.0F;
        return {
            {"logits", trtmc::Tensor{logits_.data(), {1, vocab_size_}, trtmc::DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap& inputs) override { (void)forward(inputs); }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override {
        return name == "token_id" || name == "position_id" || name == "attention_mask";
    }
    bool has_output(const std::string& name) const override { return name == "logits"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t input_rank(const std::string&) const override { return 0; }
    bool is_output_device_only(const std::string&) const override { return false; }
    bool ok() const override { return true; }

    void reset_calls() { calls_ = 0; }

  private:
    std::int32_t vocab_size_;
    std::int32_t calls_{0};
    std::vector<float> logits_;
};

class FakeVisionModule final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        features_.assign(8, 0.25F);
        return {
            {"image_embeds", trtmc::Tensor{features_.data(), {1, 2, 4}, trtmc::DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap& inputs) override { (void)forward(inputs); }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override { return name == "pixel_values"; }
    bool has_output(const std::string& name) const override { return name == "image_embeds"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (name == "pixel_values")
            return {1, 3, 4, 4};
        if (name == "image_embeds")
            return {1, 2, 4};
        return {};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t input_rank(const std::string&) const override { return 4; }
    bool is_output_device_only(const std::string&) const override { return false; }
    bool ok() const override { return true; }

  private:
    std::vector<float> features_;
};

class FakeInferenceState final : public trtmc::DeepseekOcrInferenceState {
  public:
    void reset() override { pos_ = 0; }
    void bind_to(trtmc::ITrtModule&) override {}
    void prepare_step(trtmc::TensorMap&, std::int32_t) override {}
    void advance(std::int32_t n_tokens) override { pos_ += n_tokens; }
    std::int32_t position() const override { return pos_; }
    std::int32_t max_length() const override { return 16; }
    std::int32_t num_layers() const override { return 1; }
    bool needs_attention_mask() const override { return false; }
    std::size_t device_memory_bytes() const override { return 0; }
    const char* state_type() const override { return "FakeState"; }
    bool ok() const override { return true; }

  private:
    std::int32_t pos_{0};
};

class FakeTokenizer final : public trtmc::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string&) const override { return {1, 3}; }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string out;
        for (const auto id : ids)
            out += (id == 5) ? "ok" : "<eos>";
        return out;
    }
    std::int32_t id_for_token(std::string_view) const override { return 3; }
    std::string token_for_id(std::int32_t) const override { return "tok"; }
};

trtmc::DeepseekOcrPipeline make_pipeline(bool with_vision = true) {
    trtmc::DeepseekOcrConfig config;
    config.vocab_size = 8;
    config.id_eos = 2;
    config.image_token_id = 3;
    config.vision_output_dim = 4;

    trtmc::DeepseekOcrPreprocessConfig preprocess;
    preprocess.preprocessor_type = "simple_chw";
    preprocess.fixed_image_size = 4;
    preprocess.in_channels = 3;

    return trtmc::DeepseekOcrPipeline(std::make_unique<FakeTextModule>(),
                                      with_vision ? std::make_unique<FakeVisionModule>() : nullptr,
                                      std::make_unique<FakeInferenceState>(), config, preprocess,
                                      nullptr, std::make_shared<FakeTokenizer>(),
                                      "deepseek-ocr-test");
}

} // namespace

int main() {
    auto pipeline = make_pipeline();

    check(std::string_view(pipeline.task()) == "images_text_to_text",
          "pipeline task is images_text_to_text");
    const auto bindings = pipeline.task_bindings();
    check(bindings.size() == 1, "pipeline binds exactly one task");
    check(bindings[0].descriptor.name == "images_text_to_text",
          "task binding advertises images_text_to_text");
    check(bindings[0].config_fields.size() == 7, "task binding exposes 7 config fields");

    // Valid image + text request.
    std::vector<float> pixels(2 * 2 * 3, 0.5F);
    const std::array<trtmc::internal::ImagesTextPart, 2> valid_parts{{
        trtmc::internal::TextPartView{"Extract text"},
        trtmc::internal::ImageView{pixels.data(), 2, 2, 3, pixels.size()},
    }};
    const trtmc::internal::ImagesTextMessage valid_msg{
        trtmc::internal::MessageRole::User,
        {valid_parts.data(), valid_parts.size()},
    };
    const trtmc::internal::ImagesTextToTextRequest valid_req{{&valid_msg, 1}};
    const auto result = pipeline.run(valid_req, {});
    check(result.token_ids == std::vector<std::int32_t>({5, 2}), "valid VL run generates tokens");
    check(result.text == "ok<eos>", "valid VL run decodes text");

    // Text-only request.
    const std::array<trtmc::internal::ImagesTextPart, 1> text_only_parts{{
        trtmc::internal::TextPartView{"Hello"},
    }};
    const trtmc::internal::ImagesTextMessage text_only_msg{
        trtmc::internal::MessageRole::User,
        {text_only_parts.data(), text_only_parts.size()},
    };
    const auto text_res = pipeline.run({{&text_only_msg, 1}}, {});
    check(!text_res.token_ids.empty(), "text-only run generates tokens");

    // Config validation: out-of-range int64_t and non-finite float must throw ConfigError.
    const std::array<trtmc::internal::ConfigEntry, 1> bad_max_tokens{{
        {"max_new_tokens", static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1},
    }};
    check_throws<trtmc::internal::ConfigError>(
        [&] { (void)pipeline.run(valid_req, {bad_max_tokens.data(), bad_max_tokens.size()}); },
        "max_new_tokens > INT32_MAX throws ConfigError");

    const std::array<trtmc::internal::ConfigEntry, 1> bad_top_p{{
        {"top_p", 1.5},
    }};
    check_throws<trtmc::internal::ConfigError>(
        [&] { (void)pipeline.run(valid_req, {bad_top_p.data(), bad_top_p.size()}); },
        "top_p > 1.0 throws ConfigError");

    // Invalid request: empty prompt without image.
    const std::array<trtmc::internal::ImagesTextPart, 1> empty_parts{{
        trtmc::internal::TextPartView{""},
    }};
    const trtmc::internal::ImagesTextMessage empty_msg{
        trtmc::internal::MessageRole::User,
        {empty_parts.data(), empty_parts.size()},
    };
    check_throws<std::invalid_argument>([&] { (void)pipeline.run({{&empty_msg, 1}}, {}); },
                                        "empty prompt without image throws invalid_argument");

    // Invalid request: multiple images.
    const std::array<trtmc::internal::ImagesTextPart, 2> two_images{{
        trtmc::internal::ImageView{pixels.data(), 2, 2, 3, pixels.size()},
        trtmc::internal::ImageView{pixels.data(), 2, 2, 3, pixels.size()},
    }};
    const trtmc::internal::ImagesTextMessage two_img_msg{
        trtmc::internal::MessageRole::User,
        {two_images.data(), two_images.size()},
    };
    check_throws<std::invalid_argument>([&] { (void)pipeline.run({{&two_img_msg, 1}}, {}); },
                                        "multiple images throws invalid_argument");

    // Invalid request: bad pixel_count.
    const std::array<trtmc::internal::ImagesTextPart, 1> bad_img_parts{{
        trtmc::internal::ImageView{pixels.data(), 2, 2, 3, 1},
    }};
    const trtmc::internal::ImagesTextMessage bad_img_msg{
        trtmc::internal::MessageRole::User,
        {bad_img_parts.data(), bad_img_parts.size()},
    };
    check_throws<std::invalid_argument>([&] { (void)pipeline.run({{&bad_img_msg, 1}}, {}); },
                                        "pixel_count mismatch throws invalid_argument");

    // Invalid request: non-user role.
    const trtmc::internal::ImagesTextMessage system_msg{
        trtmc::internal::MessageRole::System,
        {text_only_parts.data(), text_only_parts.size()},
    };
    check_throws<std::invalid_argument>([&] { (void)pipeline.run({{&system_msg, 1}}, {}); },
                                        "non-user role throws invalid_argument");

    // Image request when vision encoder is absent must throw runtime_error.
    auto text_only_pipeline = make_pipeline(false);
    check_throws<std::runtime_error>([&] { (void)text_only_pipeline.run(valid_req, {}); },
                                     "image request without vision encoder throws runtime_error");

    return failures == 0 ? 0 : 1;
}

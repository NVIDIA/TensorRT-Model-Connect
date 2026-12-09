/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/instructblip/runtime/pipeline.h"

#include <array>
#include <cstring>
#include <iostream>

extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* dest, int value, size_t count,
                                                 cudaStream_t stream) {
    if (stream || !dest)
        return cudaErrorInvalidValue;
    std::memset(dest, value, count);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dest, const void* src, size_t count,
                                                 cudaMemcpyKind kind, cudaStream_t stream) {
    if (stream || !dest || !src ||
        (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice))
        return cudaErrorInvalidValue;
    std::memmove(dest, src, count);
    return cudaSuccess;
}
namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
class Tokenizer final : public trtmc::instructblip::ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string& prompt) const override {
        check(prompt == "color", "instruction did not reach both tokenizers");
        return {2, 1};
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        return ids == std::vector<int32_t>{2, 1} ? "blue" : "";
    }
    int32_t id_for_token(std::string_view) const override { return 9; }
    std::string token_for_id(int32_t) const override { return {}; }
};
class Module final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        throw std::logic_error("unexpected host forward");
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap& inputs) override {
        if (inputs.count("pixel_values")) {
            check(inputs.at("pixel_values").shape == std::vector<std::int64_t>{1, 3, 2, 2} &&
                      inputs.at("source_mask").shape == std::vector<std::int64_t>{4} &&
                      inputs.at("qformer_ids").shape == std::vector<std::int64_t>{4},
                  "invalid encoder inputs");
            cross_[0] = 7;
            ++encodes;
        } else {
            check(bound_k_ && bound_v_ && *bound_k_ == 7 && *bound_v_ == 7,
                  "missing cross-attention state");
            const auto pos = *static_cast<const int32_t*>(inputs.at("position").data);
            logits_.fill(-1);
            logits_[pos == 0 ? 2 : 1] = 1;
        }
    }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        return name == "logits" ? std::vector<int64_t>{1, 3} : std::vector<int64_t>{4, 1};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& name) const override {
        if (name == "logits")
            return const_cast<float*>(logits_.data());
        if (name.rfind("cross_", 0) == 0)
            return const_cast<float*>(cross_.data());
        return const_cast<float*>(present_.data());
    }
    void bind_external(const std::string& name, void* ptr) override {
        if (name == "cross_k_0")
            bound_k_ = static_cast<const float*>(ptr);
        if (name == "cross_v_0")
            bound_v_ = static_cast<const float*>(ptr);
    }
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int encodes{0};

  private:
    std::array<float, 4> cross_{}, present_{};
    std::array<float, 3> logits_{};
    const float* bound_k_{nullptr};
    const float* bound_v_{nullptr};
};

} // namespace

int main() {
    try {
        using namespace trtmc::internal;
        trtmc::instructblip::Config config;
        config.preprocessing.input_image_h = config.preprocessing.input_image_w = 2;
        config.source_capacity = config.qformer_capacity = config.decoder_capacity = 4;
        config.num_queries = config.num_layers = config.kv_width = 1;
        config.vocab_size = 3;
        auto enc = std::make_unique<Module>();
        const auto* counter = enc.get();
        trtmc::instructblip::Pipeline model(std::move(enc), std::make_unique<Module>(),
                                            std::make_unique<Tokenizer>(),
                                            std::make_unique<Tokenizer>(), config);
        const auto bindings = model.task_bindings();
        check(bindings.size() == 1 && bindings[0].key.id == IImagesTextToText::kTask,
              "wrong binding");
        auto& task = *static_cast<IImagesTextToText*>(bindings[0].implementation);
        std::array<float, 12> rgb{};
        const ImageView image{rgb.data(), sizeof(rgb), 2, 2, 3, ImageFormat::Float32};
        const std::array<ImagesTextPart, 2> parts{image, TextPartView{"color"}};
        const ImagesTextMessage message{MessageRole::User, {parts.data(), parts.size()}};
        const ImagesTextToTextRequest input{{&message, 1}, {}};
        const ConfigEntry too_long{"max_new_tokens", std::int64_t{5}};
        try {
            (void)task.run(input, {&too_long, 1});
            return 1;
        } catch (const ConfigError&) {
        }
        check(counter->encodes == 0, "invalid budget reached encoder");
        const auto result = task.run(input, {});
        check(counter->encodes == 1 && result.text == "blue" &&
                  result.token_ids == std::vector<int32_t>{2, 1},
              "decoded output or EOS lost");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

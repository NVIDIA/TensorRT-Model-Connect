/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/instructblip/runtime/pipeline.h"

#include <array>
#include <cstring>
#include <iostream>
#include <limits>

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
        check(config_get<std::int64_t>({}, bindings[0].fields, "max_new_tokens") ==
                  config.decoder_capacity,
              "the server must see the small bundle's token capacity");
        auto& task = *static_cast<IImagesTextToText*>(bindings[0].implementation);
        std::array<float, 12> rgb{};
        const ImageView image{rgb.data(), sizeof(rgb), 2, 2, 3, ImageFormat::Float32};
        std::array<ImagesTextPart, 2> parts{image, TextPartView{"color"}};
        ImagesTextMessage message{MessageRole::User, {parts.data(), parts.size()}};
        const ImagesTextToTextRequest input{{&message, 1}, {}};
        const auto expect_rejection = [&](ConfigView options) {
            bool rejected = false;
            try {
                (void)task.run(input, options);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected && counter->encodes == 0, "invalid request reached the encoder");
        };
        for (const auto& bad :
             {ConfigEntry{"temperature", -0.1}, ConfigEntry{"top_p", 1.1},
              ConfigEntry{"min_p", -0.1}, ConfigEntry{"seed", std::int64_t{INT32_MAX} + 1}})
            expect_rejection({&bad, 1});
        const std::string bad_mode(65536, 'x');
        const ConfigEntry mode{"generation_mode", std::string_view{bad_mode}};
        expect_rejection({&mode, 1});
        // At capacity four the explicit legacy fallback of 32 must fail;
        // the omitted budget below uses the capacity and succeeds.
        for (const std::int64_t limit : {5, 0, -1}) {
            const ConfigEntry budget{"max_new_tokens", limit};
            expect_rejection({&budget, 1});
        }
        std::swap(parts[0], parts[1]);
        expect_rejection({});
        std::swap(parts[0], parts[1]);
        message.role = MessageRole::Assistant;
        expect_rejection({});
        message.role = MessageRole::User;
        auto unaligned = image;
        unaligned.data = reinterpret_cast<const unsigned char*>(rgb.data()) + 1;
        parts[0] = unaligned;
        expect_rejection({});
        parts[0] = image;
        rgb[0] = std::numeric_limits<float>::quiet_NaN();
        expect_rejection({});
        rgb[0] = 1.01F;
        expect_rejection({});
        rgb[0] = 0.5F;
        const auto result = task.run(input, {});
        check(counter->encodes == 1 && result.text == "blue" &&
                  result.token_ids == std::vector<int32_t>{2, 1},
              "decoded output or EOS lost");
        const ConfigEntry server[] = {
            {"max_new_tokens", std::int64_t{4}}, {"temperature", 1.0}, {"top_k", std::int64_t{1}}};
        check(task.run(input, server).token_ids == result.token_ids,
              "vision server defaults must preserve greedy generation");
        const ConfigEntry greedy[] = {
            {"seed", std::int64_t{42}}, {"temperature", 0.0}, {"top_p", 0.9}, {"min_p", 0.1}};
        check(task.run(input, greedy).token_ids == result.token_ids,
              "greedy generation must be deterministic");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

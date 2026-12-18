/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deplot/runtime/pipeline.h"

#include <array>
#include <iostream>
#include <limits>

// The CPU encoder returns host-backed state and issues no CUDA work.
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
    return stream == nullptr ? cudaSuccess : cudaErrorInvalidValue;
}

namespace {
using namespace trtmc::internal;
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class Tokenizer final : public trtmc::deplot::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string&) const override {
        throw std::logic_error("unexpected encode");
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        return ids == std::vector<std::int32_t>{2, 1} ? "A | 12" : "partial";
    }
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};

class Module final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        check(bound_k_ && bound_v_ && *bound_k_ == 7 && *bound_v_ == 7,
              "missing encoder cross-attention state");
        const auto pos = *static_cast<const std::int32_t*>(inputs.at("position").data);
        const auto token = *static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        const auto* past = static_cast<const float*>(inputs.at("past_k_0").data);
        check((pos == 0 && token == 0 && past[0] == 0) || (pos == 1 && token == 2 && past[0] == 1),
              "decoder start, output feedback or KV reset was incorrect");
        present_[0] = 1;
        logits_.fill(-1);
        logits_[pos == 0 ? 2 : 1] = 1;
        return {{"logits", {logits_.data(), {1, 3}, trtmc::DType::kFloat32}},
                {"present_k_0", {present_.data(), {4, 1}, trtmc::DType::kFloat32}},
                {"present_v_0", {present_.data(), {4, 1}, trtmc::DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap& inputs) override {
        check(inputs.at("flattened_patches").shape == std::vector<std::int64_t>{4, 5} &&
                  inputs.at("source_mask").shape == std::vector<std::int64_t>{4},
              "deplot did not use its chart patch preprocessor");
        cross_[0] = 7;
        ++encodes;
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
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {4, 1}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override {
        return const_cast<float*>(cross_.data());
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

template <class E, class F>
void rejects(F f) {
    try {
        f();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("accepted invalid chart Task request");
}
void test() {
    trtmc::deplot::Config c;
    c.preprocessing = {4, 1, 1, 1, {0, 0, 0}};
    c.fixed_prompt = "Generate underlying data table of the figure below:";
    c.decoder_capacity = 4;
    c.num_layers = 1;
    c.kv_width = 1;
    c.vocab_size = 3;
    auto encoder = std::make_unique<Module>();
    auto* observed = encoder.get();
    trtmc::deplot::Pipeline model(std::move(encoder), std::make_unique<Module>(),
                                  std::make_unique<Tokenizer>(), c);
    const auto tables = model.task_bindings();
    using Task = IImagesTextToText;
    check(model.task() == Task::kTask && tables.size() == 1 && tables[0].key.id == Task::kTask &&
              tables[0].key.major == 1 && tables[0].key.minor == 0 &&
              tables[0].implementation == static_cast<Task*>(&model),
          "deplot must expose images_text_to_text v1.0");
    check(config_get<std::int64_t>({}, tables[0].fields, "max_new_tokens") == c.decoder_capacity,
          "the server must see the small bundle's token capacity");
    auto& task = *static_cast<Task*>(tables[0].implementation);
    std::array<float, 12> pixels{};
    pixels[0] = 1;
    const ImageView chart{pixels.data(), sizeof(pixels), 2, 2, 3, ImageFormat::Float32};
    auto run = [&](trtmc::Span<const ImagesTextPart> parts, ConfigView cfg = {}) {
        ImagesTextMessage message{MessageRole::User, parts};
        return task.run({{&message, 1}}, cfg);
    };
    const ImagesTextPart canonical[]{chart, TextPartView{c.fixed_prompt}};
    const ImagesTextPart default_question[]{chart, TextPartView{""}};
    check(run(canonical).text == "A | 12" &&
              run(default_question).token_ids == std::vector<std::int32_t>{2, 1},
          "fixed question and empty question must agree");
    const ConfigEntry stop{"eos_token_id", std::int64_t{2}};
    check(run(canonical, {&stop, 1}).token_ids == std::vector<std::int32_t>{2},
          "EOS override must stop decoding");
    constexpr std::int64_t lo = std::numeric_limits<std::int32_t>::min();
    constexpr std::int64_t hi = std::numeric_limits<std::int32_t>::max();
    for (const std::int64_t seed : {lo, std::int64_t{0}, std::int64_t{42}, hi}) {
        const ConfigEntry entry{"seed", seed};
        check(run(canonical, {&entry, 1}).text == "A | 12", "valid seeds preserve greedy output");
    }
    const ConfigEntry sentinels[] = {{"max_new_tokens", lo}, {"eos_token_id", lo}};
    check(run(canonical, sentinels).text == "A | 12",
          "representable negative sentinels use bundle defaults");
    const auto calls = observed->encodes;
    for (const auto key : {"seed", "max_new_tokens", "eos_token_id"}) {
        for (const auto value : {lo - 1, hi + 1}) {
            const ConfigEntry entry{key, value};
            rejects<ConfigError>([&] { run(canonical, {&entry, 1}); });
        }
    }

    const ImagesTextPart twice[]{chart, chart}, bad_text[]{TextPartView{"other"}, chart};
    rejects<std::invalid_argument>([&] { run(twice); });
    rejects<std::invalid_argument>([&] { run(bad_text); });
    auto unaligned = chart;
    unaligned.data = reinterpret_cast<const unsigned char*>(pixels.data()) + 1;
    const ImagesTextPart bad_alignment[]{unaligned, TextPartView{c.fixed_prompt}};
    rejects<std::invalid_argument>([&] { run(bad_alignment); });
    const ConfigEntry overflow{"max_new_tokens", std::int64_t{5}};
    rejects<ConfigError>([&] { run(canonical, {&overflow, 1}); });
    const ConfigEntry top_k{"top_k", std::int64_t{2}};
    rejects<ConfigError>([&] { run(canonical, {&top_k, 1}); });
    pixels[0] = -0.1F;
    rejects<std::invalid_argument>([&] { run(canonical); });
    pixels[0] = 1;
    check(observed->encodes == calls && run(default_question).text == "A | 12",
          "invalid input must permit recovery");
}
} // namespace
int main() {
    try {
        test();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}

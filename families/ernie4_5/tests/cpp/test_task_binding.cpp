/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie4_5/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace {
class Tokens final : public trtmc::ernie4_5::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& text) const override {
        if (text.size() > 256 * 1024)
            throw std::runtime_error("oversized prefix reached tokenization");
        return text.empty() ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{1, 4};
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string text;
        for (auto id : ids)
            text += std::to_string(id);
        return text;
    }
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};

class Decoder final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        const auto token = *static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        const auto position = *static_cast<const std::int32_t*>(inputs.at("position").data);
        const auto& past = inputs.at("past_k_0");
        if (past.shape != std::vector<std::int64_t>{24, 1} || position < 0 || position >= 24)
            throw std::runtime_error("incorrect KV profile");
        const auto* previous = static_cast<const float*>(past.data);
        if (position == 0 && !std::all_of(previous, previous + 24, [](float v) { return v == 0; }))
            throw std::runtime_error("KV cache leaked between requests");
        if (position > 0 && previous[position - 1] != position)
            throw std::runtime_error("KV output did not feed the next step");
        std::copy_n(previous, 24, cache_.begin());
        cache_[position] = static_cast<float>(position + 1);
        logits_.fill(0);
        logits_.at(repeat ? token : (token + 1) % 8) = 1.0F;
        ++steps;
        return {{"logits", {logits_.data(), {1, 8}, trtmc::DType::kFloat32}},
                {"present_k_0", {cache_.data(), {24, 1}, trtmc::DType::kFloat32}},
                {"present_v_0", {cache_.data(), {24, 1}, trtmc::DType::kFloat32}}};
    }
    int steps{0};
    bool repeat{false};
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
    bool has_input(const std::string& name) const override { return name == "input_ids"; }
    bool has_output(const std::string& name) const override { return name == "logits"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::array<float, 24> cache_{};
    std::array<float, 8> logits_{};
};

void check(bool pass) {
    if (!pass)
        throw std::runtime_error("ERNIE continuation contract failed");
}
} // namespace

int main() {
    using namespace trtmc;
    using namespace trtmc::internal;
    auto engine = std::make_unique<Decoder>();
    auto* observed = engine.get();
    ernie4_5::Pipeline model(std::move(engine), std::make_unique<Tokens>(), {8, 1, 1, 24, 1, 6});
    const auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings[0].key.id == "text_continuation" &&
          bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
          bindings[0].implementation == static_cast<ITextContinuation*>(&model));
    auto& task = *static_cast<ITextContinuation*>(bindings[0].implementation);
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, {});
        throw std::runtime_error("oversized text reached the model");
    } catch (const std::invalid_argument&) {
    }
    const TextContinuationRequest prompt{std::string_view("prompt")};
    const auto result = task.run(prompt, {});
    check(result.token_ids == std::vector<std::int32_t>{5, 6} && result.text == "56" &&
          observed->steps == 3);
    const std::int32_t raw_ids[] = {1, 4};
    const ConfigEntry limit[] = {{"max_new_tokens", std::int64_t{1}}};
    check(task.run({Span<const std::int32_t>{raw_ids}}, limit).text == "5");
    const ConfigEntry eos[] = {{"eos_token_id", std::int64_t{2}}};
    check(task.run({std::string_view{}}, eos).text == "2");
    observed->repeat = true;
    const auto default_length = task.run(prompt, {}).token_ids;
    check(default_length == std::vector<std::int32_t>(16, 4));
    const ConfigEntry default_sentinel[] = {{"max_new_tokens", std::int64_t{0}}};
    check(task.run(prompt, default_sentinel).token_ids == default_length);
    observed->repeat = false;
    for (std::int64_t seed : {INT32_MIN, 0, 42, INT32_MAX}) {
        const ConfigEntry config[] = {
            {"seed", seed}, {"temperature", 0.0}, {"top_k", std::int64_t{1}}};
        check(task.run(prompt, config).token_ids == result.token_ids);
    }
    const auto steps = observed->steps;
    for (const auto seed : {std::int64_t{INT32_MIN} - 1, std::int64_t{INT32_MAX} + 1}) {
        const ConfigEntry config[] = {{"seed", seed}};
        try {
            (void)task.run(prompt, config);
            return 1;
        } catch (const ConfigError&) {
        }
    }
    try {
        const ConfigEntry invalid[] = {{"top_k", std::int64_t{2}}};
        (void)task.run(prompt, invalid);
        return 1;
    } catch (const ConfigError&) {
    }
    try {
        const std::int32_t invalid_ids[] = {8};
        (void)task.run({Span<const std::int32_t>{invalid_ids}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    try {
        const ConfigEntry invalid[] = {{"max_new_tokens", std::int64_t{24}}};
        (void)task.run(prompt, invalid);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    alignas(std::int32_t) unsigned char bytes[sizeof(std::int32_t) + 1]{};
    try {
        (void)task.run(
            {Span<const std::int32_t>{reinterpret_cast<const std::int32_t*>(bytes + 1), 1}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    for (const auto* key : {"max_new_tokens", "eos_token_id"}) {
        const ConfigEntry invalid[] = {{key, std::int64_t{INT32_MIN} - 1}};
        try {
            (void)task.run(prompt, invalid);
            return 1;
        } catch (const ConfigError&) {
        }
    }
    check(observed->steps == steps && task.run(prompt, {}).token_ids == result.token_ids);
}

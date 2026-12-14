/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/minicpm3/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using trtmc::internal::ConfigEntry;
using trtmc::internal::ITextContinuation;

void require(bool value, const char* what) {
    if (!value)
        throw std::runtime_error(what);
}

class Tokenizer final : public trtmc::minicpm3::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& s) const override {
        if (s.empty())
            return {};
        require(s == "native", "token IDs must bypass tokenization");
        return {1, 4};
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string out;
        for (auto id : ids)
            out += std::to_string(id);
        return out;
    }
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};

class Decoder final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto id = *static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        const auto pos = *static_cast<const std::int32_t*>(inputs.at("position").data);
        const auto& keys = inputs.at("past_k_0");
        const auto& values = inputs.at("past_v_0");
        require(keys.shape == std::vector<std::int64_t>{20, 2} &&
                    values.shape == std::vector<std::int64_t>{20, 3} && pos >= 0 && pos < 20,
                "cache shapes and absolute positions must follow bundle geometry");
        std::copy_n(static_cast<const float*>(keys.data), key_.size(), key_.begin());
        std::copy_n(static_cast<const float*>(values.data), value_.size(), value_.begin());
        require(key_[2 * pos] == 0 && value_[3 * pos] == 0, "every request needs a fresh cache");
        if (pos)
            require(key_[2 * (pos - 1)] > 0 && value_[3 * (pos - 1)] == key_[2 * (pos - 1)],
                    "the preceding token must reach the next invocation through both caches");
        key_[2 * pos] = value_[3 * pos] = static_cast<float>(id + 1);
        logits_.fill(-8);
        const auto next = id == 1 ? 4 : id == 4 ? 5 : id == 6 ? 6 : 3;
        logits_[next] = 8;
        return {{"present_k_0", {key_.data(), {20, 2}, trtmc::DType::kFloat32}},
                {"present_v_0", {value_.data(), {20, 3}, trtmc::DType::kFloat32}},
                {"logits", {logits_.data(), {1, 7}, trtmc::DType::kFloat32}}};
    }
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
    bool has_input(const std::string& name) const override {
        return name == "input_ids" || name == "position" || name == "past_k_0" ||
               name == "past_v_0";
    }
    bool has_output(const std::string& name) const override {
        return name == "present_k_0" || name == "present_v_0" || name == "logits";
    }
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

    int calls{0};

  private:
    std::array<float, 40> key_{};
    std::array<float, 60> value_{};
    std::array<float, 7> logits_{};
};

template <class E, class F>
void rejects(F call) {
    try {
        call();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("invalid MiniCPM3 request was accepted");
}

void test() {
    auto module = std::make_unique<Decoder>();
    auto* engine = module.get();
    trtmc::minicpm3::Pipeline model(std::move(module), std::make_unique<Tokenizer>(),
                                    {7, 1, 2, 3, 20, 1, {3, 5}});
    const auto bindings = model.task_bindings();
    require(std::string_view(model.task()) == ITextContinuation::kTask && bindings.size() == 1,
            "MiniCPM3 must advertise one text continuation Task");
    const auto& binding = bindings.front();
    require(binding.key.id == model.task() && binding.key.major == 1 && binding.key.minor == 0 &&
                binding.implementation == static_cast<ITextContinuation*>(&model),
            "invalid v1.0 binding");
    auto& task = *static_cast<ITextContinuation*>(binding.implementation);
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, {});
        throw std::runtime_error("oversized text reached the model");
    } catch (const std::invalid_argument&) {
    }
    auto run_ids = [&](const std::vector<std::int32_t>& ids, trtmc::internal::ConfigView cfg = {}) {
        return task.run({trtmc::Span<const std::int32_t>{ids.data(), ids.size()}}, cfg);
    };
    require(task.run({std::string_view{"native"}}, {}).text == "5", "second bundle EOS");
    require(run_ids({2}).text == "3", "first bundle EOS");
    require(run_ids({}).text == "45", "empty input must start with BOS");
    require(run_ids({6}).token_ids == std::vector<std::int32_t>(16, 6), "default length limit");
    const ConfigEntry zero{"max_new_tokens", std::int64_t{0}};
    require(run_ids({6}, {&zero, 1}).token_ids.size() == 16, "legacy default sentinel");
    const ConfigEntry eos{"eos_token_id", std::int64_t{3}};
    require(run_ids({4}, {&eos, 1}).text == "53", "explicit EOS must replace the whole EOS list");

    const ConfigEntry raw[] = {{"temperature", 0.6},
                               {"top_p", 0.8},
                               {"min_p", 0.1},
                               {"seed", std::int64_t{42}},
                               {"stop_on_boxed_answer", false},
                               {"generation_mode", std::string_view{"raw"}}};
    require(run_ids({4}, raw).text == "5", "valid controls must retain deterministic argmax");
    const auto expected = run_ids({1}).token_ids;
    for (std::int64_t seed : {INT32_MIN, 0, 42, INT32_MAX}) {
        const ConfigEntry config[] = {
            {"seed", seed}, {"temperature", 0.0}, {"top_k", std::int64_t{1}}};
        require(run_ids({1}, config).token_ids == expected, "seeds must preserve greedy tokens");
    }
    const auto calls = engine->calls;
    const ConfigEntry boxed{"stop_on_boxed_answer", true};
    rejects<trtmc::internal::ConfigError>([&] { run_ids({4}, {&boxed, 1}); });

    for (const auto seed : {std::int64_t{INT32_MIN} - 1, std::int64_t{INT32_MAX} + 1}) {
        const ConfigEntry config[] = {{"seed", seed}};
        rejects<trtmc::internal::ConfigError>([&] { run_ids({1}, config); });
    }
    const ConfigEntry bad_k{"top_k", std::int64_t{2}};
    rejects<trtmc::internal::ConfigError>([&] { run_ids({1}, {&bad_k, 1}); });
    rejects<trtmc::internal::ConfigError>([&] { run_ids({1, 2, 3, 4, 5}); });
    rejects<std::invalid_argument>([&] { run_ids({7}); });
    const ConfigEntry bad_cutoff{"top_p", 1.1};
    rejects<trtmc::internal::ConfigError>([&] { run_ids({1}, {&bad_cutoff, 1}); });
    rejects<std::invalid_argument>(
        [&] { task.run({trtmc::Span<const std::int32_t>{nullptr, 1}}, {}); });
    alignas(std::int32_t) unsigned char unaligned[sizeof(std::int32_t) + 1]{};
    rejects<std::invalid_argument>([&] {
        task.run({trtmc::Span<const std::int32_t>{
                     reinterpret_cast<const std::int32_t*>(unaligned + 1), 1}},
                 {});
    });
    require(engine->calls == calls, "invalid requests reached the decoder");
    require(run_ids({1, 4}).text == "5", "token input and recovery must match text generation");
}
} // namespace

int main() {
    try {
        test();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

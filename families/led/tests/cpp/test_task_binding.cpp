/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/led/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace {
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("LED conditional generation contract failed");
}

class Tokens final : public trtmc::led::ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string& text) const override {
        return {0, text == "first" ? 3 : 4, 2};
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string text;
        for (const auto id : ids)
            text += std::to_string(id);
        return text;
    }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};

class Engine final : public trtmc::ITrtModule {
  public:
    explicit Engine(bool is_encoder) : is_encoder_(is_encoder) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto mask = static_cast<const float*>(inputs.at("attention_mask").data);
        check(mask[0] == 0 && mask[1] == 0 && mask[2] == 0 && mask[3] < -10000);
        const auto ids = static_cast<const int32_t*>(inputs.at("input_ids").data);
        if (is_encoder_) {
            check(ids[0] == 0 && ids[2] == 2 && ids[3] == 1);
            memory_[1] = static_cast<float>(ids[1]);
            return {{"encoder_output", {memory_.data(), {4, 1}, trtmc::DType::kFloat32}}};
        }
        const auto position = *static_cast<const int32_t*>(inputs.at("position").data);
        check(position >= 0 && position < 3);
        check(position != 0 || ids[0] == 2);
        const auto k = static_cast<const float*>(inputs.at("past_k_0").data);
        const auto v = static_cast<const float*>(inputs.at("past_v_0").data);
        check(k[0] == position && v[0] == -position);
        key_[0] = static_cast<float>(position + 1);
        value_[0] = -key_[0];
        logits_.fill(-1.0F);
        const auto memory = static_cast<const float*>(inputs.at("encoder_output").data);
        const auto next = position == 0 ? static_cast<int>(memory[1]) : 5;
        check(next >= 0 && next < 6);
        logits_[next] = 1.0F;
        return {{"present_k_0", {key_.data(), {3, 1}, trtmc::DType::kFloat32}},
                {"present_v_0", {value_.data(), {3, 1}, trtmc::DType::kFloat32}},
                {"logits", {logits_.data(), {1, 6}, trtmc::DType::kFloat32}}};
    }
    int calls{0};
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
    bool is_encoder_;
    std::array<float, 4> memory_{};
    std::array<float, 3> key_{}, value_{};
    std::array<float, 6> logits_{};
};
} // namespace

int main() {
    using namespace trtmc;
    using namespace trtmc::internal;
    auto encoder = std::make_unique<Engine>(true);
    auto* observed = encoder.get();
    led::Pipeline model(std::move(encoder), std::make_unique<Engine>(false),
                        std::make_unique<Tokens>(), {1, 6, 1, 4, 3, 2, 5, 1});
    const auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings[0].key.id == IConditionalTextGeneration::kTask &&
          bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
          bindings[0].implementation == static_cast<IConditionalTextGeneration*>(&model));
    auto& task = *static_cast<IConditionalTextGeneration*>(bindings[0].implementation);
    const ConditionalTextGenerationRequest first{std::string_view("first")};
    const auto original = task.run(first, {});
    check(original.text == "35" && original.token_ids == std::vector<int32_t>{3, 5});
    const int32_t source[] = {0, 4, 2};
    const ConditionalTextGenerationRequest second{Span<const int32_t>{source}};
    check(task.run(second, {}).text == "45");
    const ConfigEntry forced[] = {{"forced_bos_token_id", std::int64_t{4}},
                                  {"eos_token_id", std::int64_t{4}}};
    check(task.run(first, forced).text == "4");
    const ConfigEntry capped[] = {{"eos_token_id", std::int64_t{2}},
                                  {"max_new_tokens", std::int64_t{0}}};
    check(task.run(first, capped).text == "355");
    for (std::int64_t seed : {INT32_MIN, 0, 42, INT32_MAX}) {
        const ConfigEntry greedy[] = {
            {"seed", seed}, {"temperature", 0.0}, {"min_p", 0.1}, {"top_k", std::int64_t{1}}};
        check(task.run(first, greedy).token_ids == original.token_ids);
    }
    const auto before = observed->calls;
    for (const ConfigEntry bad :
         {ConfigEntry{"top_k", std::int64_t{2}}, ConfigEntry{"seed", std::int64_t{INT64_MAX}},
          ConfigEntry{"forced_bos_token_id", std::int64_t{6}},
          ConfigEntry{"max_new_tokens", std::int64_t{4}}}) {
        try {
            (void)task.run(first, {&bad, 1});
            return 1;
        } catch (const ConfigError&) {
        }
    }
    const int32_t invalid[] = {0, 6, 2};
    try {
        (void)task.run({Span<const int32_t>{invalid}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    check(observed->calls == before && task.run(first, {}).text == original.text);
}

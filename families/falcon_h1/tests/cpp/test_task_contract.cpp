/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/falcon_h1/runtime/pipeline.h"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
namespace fm = trtmc::falcon_h1;
class Tokenizer final : public fm::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& text) const override {
        if (text.size() > 256 * 1024)
            throw std::runtime_error("oversized prefix reached tokenization");
        return text.empty() ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{2, 3};
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string text;
        for (auto id : ids)
            text.push_back(static_cast<char>('0' + id));
        return text;
    }
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};

class Decoder final : public trtmc::ITrtModule {
  public:
    int calls{};
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto token = *static_cast<std::int32_t*>(inputs.at("input_ids").data);
        const auto conv = *static_cast<float*>(inputs.at("past_conv").data);
        const auto ssm = *static_cast<float*>(inputs.at("past_ssm").data);
        const auto position = *static_cast<std::int32_t*>(inputs.at("position").data);
        if (conv != position || ssm != position)
            throw std::runtime_error("state and position disagree");
        const auto predicted = (token + static_cast<int>(conv + ssm) + 1) % 8;
        logits_.fill(0);
        logits_[predicted] = 1;
        next_conv_[0] = conv + 1;
        next_ssm_[0] = ssm + 1;
        trtmc::TensorMap outputs;
        for (const auto& [name, data] :
             std::array<std::pair<std::string, float*>, 3>{{{"logits", logits_.data()},
                                                            {"present_conv", next_conv_.data()},
                                                            {"present_ssm", next_ssm_.data()}}}) {
            auto& tensor = outputs[name];
            tensor.data = data;
            tensor.dtype = trtmc::DType::kFloat32;
            tensor.shape = tensor_shape(name);
        }
        return outputs;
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
    std::vector<trtmc::TensorInfo> input_info() const override {
        return std::vector<trtmc::TensorInfo>(3);
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return std::vector<trtmc::TensorInfo>(3);
    }
    bool has_input(const std::string& name) const override {
        return name == "input_ids" || name == "past_conv" || name == "past_ssm";
    }
    bool has_output(const std::string& name) const override {
        return name == "logits" || name == "present_conv" || name == "present_ssm";
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return name == "input_ids" ? trtmc::DType::kInt32 : trtmc::DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "input_ids")
            return {1};
        if (name == "logits")
            return {1, 8};
        return {1, 2};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::array<float, 8> logits_{};
    std::array<float, 2> next_conv_{};
    std::array<float, 2> next_ssm_{};
};

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void exercise() {
    auto module = std::make_unique<Decoder>();
    auto* decoder = module.get();
    fm::Pipeline model(
        std::move(module), std::make_unique<Tokenizer>(),
        {8,
         24,
         1,
         {7, 6},
         {{"past_conv", "present_conv", {1, 2}}, {"past_ssm", "present_ssm", {1, 2}}}});
    auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings[0].key.id == "text_continuation" &&
              bindings[0].key.major == 1 && bindings[0].key.minor == 0,
          "unexpected binding");
    auto& task = *static_cast<trtmc::internal::ITextContinuation*>(bindings[0].implementation);
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, {});
        throw std::runtime_error("oversized text reached the model");
    } catch (const std::invalid_argument&) {
    }
    trtmc::internal::ConfigEntry options[] = {{"max_new_tokens", std::int64_t{3}},
                                              {"eos_token_id", std::int64_t{6}}};
    check(*trtmc::internal::config_get<std::int64_t>({}, bindings[0].fields, "max_new_tokens") ==
              16,
          "default budget must remain sixteen");
    const auto text = task.run({std::string_view{"prefix"}}, {options, 2});
    check(text.token_ids == std::vector<std::int32_t>{6} && text.text == "6",
          "recurrent prefix or EOS changed");
    const auto default_stop = task.run({std::string_view{"prefix"}}, {});
    check(default_stop.token_ids == std::vector<std::int32_t>{6},
          "second checkpoint EOS was ignored");
    trtmc::internal::ConfigEntry override_eos{"eos_token_id", std::int64_t{3}};
    const auto overridden = task.run({std::string_view{"prefix"}}, {&override_eos, 1});
    check(overridden.token_ids == std::vector<std::int32_t>{6, 3},
          "explicit EOS must replace checkpoint stop list");
    const trtmc::internal::TextContinuationRequest empty{trtmc::Span<const std::int32_t>{}};
    const auto default_ids = task.run(empty, {}).token_ids;
    check(!default_ids.empty(), "default budget produced no tokens");
    for (const std::int64_t budget : {std::int64_t{0}, std::int64_t{-2}, std::int64_t{INT32_MIN}}) {
        const trtmc::internal::ConfigEntry fallback{"max_new_tokens", budget};
        check(task.run(empty, {&fallback, 1}).token_ids == default_ids,
              "nonpositive budget must select the default");
    }
    const trtmc::internal::ConfigEntry greedy[] = {{"temperature", 0.6},
                                                   {"top_p", 0.8},
                                                   {"min_p", 0.1},
                                                   {"eos_token_id", std::int64_t{INT32_MIN}}};
    check(task.run({std::string_view{"prefix"}}, greedy).token_ids == default_stop.token_ids,
          "greedy options must preserve the bundle stop list");
    const auto before = decoder->calls;
    alignas(std::int32_t) unsigned char bytes[sizeof(std::int32_t) + 1]{};
    const std::int32_t invalid[] = {-1};
    for (auto ids : {trtmc::Span<const std::int32_t>{nullptr, 1},
                     {reinterpret_cast<const std::int32_t*>(bytes + 1), 1},
                     {invalid, 1},
                     {invalid, 100}}) {
        try {
            (void)task.run({ids}, {options, 2});
            throw std::runtime_error("invalid prefix accepted");
        } catch (const std::invalid_argument&) {
        }
    }
    for (trtmc::internal::ConfigEntry field :
         {trtmc::internal::ConfigEntry{"top_k", std::int64_t{2}},
          {"eos_token_id", std::int64_t{8}},
          {"eos_token_id", std::int64_t{INT32_MIN} - 1},
          {"temperature", -0.5},
          {"top_p", 1.2},
          {"min_p", -0.1},
          {"seed", std::numeric_limits<std::int64_t>::max()},
          {"max_new_tokens", std::int64_t{INT32_MIN} - 1},
          {"max_new_tokens", std::int64_t{INT32_MAX} + 1},
          {"generation_mode", std::string_view{"chat"}},
          {"max_new_tokens", std::int64_t{24}}}) {
        try {
            (void)task.run({std::string_view{"prefix"}}, {&field, 1});
            throw std::runtime_error("invalid config accepted");
        } catch (const trtmc::internal::ConfigError&) {
        }
    }
    check(decoder->calls == before, "rejected request ran decoder");
    const std::int32_t valid[] = {2, 3};
    const auto recovered = task.run({trtmc::Span<const std::int32_t>{valid, 2}}, {options, 2});
    check(recovered.token_ids == text.token_ids && recovered.text == text.text,
          "raw IDs or same-model recovery failed");
    const auto bos = task.run({trtmc::Span<const std::int32_t>{}}, {options, 1});
    check(bos.token_ids == std::vector<std::int32_t>{2, 5, 2},
          "empty prefix must start at BOS and retain recurrent state");
}
} // namespace
int main() {
    try {
        exercise();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

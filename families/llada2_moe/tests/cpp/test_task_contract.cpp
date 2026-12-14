/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llada2_moe/runtime/pipeline.h"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace trtmc;
using namespace trtmc::llada2_moe;
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
BpeTokenizer tokenizer() {
    nlohmann::json vocab = nlohmann::json::object();
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool literal =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int cp = literal ? byte : 256 + extra++;
        std::string token;
        icu::UnicodeString(static_cast<UChar32>(cp)).toUTF8String(token);
        vocab[token] = byte;
    }
    const auto split = nlohmann::json{{"type", "Split"},
                                      {"behavior", "Isolated"},
                                      {"invert", false},
                                      {"pattern", {{"Regex", ".+"}}}};
    const auto bytes =
        nlohmann::json{{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}};
    const auto eos = nlohmann::json{
        {"id", 156892},        {"content", "<eos>"}, {"special", true}, {"single_word", false},
        {"normalized", false}, {"lstrip", false},    {"rstrip", false}};
    auto mask = eos;
    mask["content"] = "<mask>";
    mask["id"] = 156895;
    return BpeTokenizer(
        {{"model",
          {{"type", "BPE"},
           {"unk_token", nullptr},
           {"byte_fallback", false},
           {"vocab", vocab},
           {"merges", nlohmann::json::array()}}},
         {"normalizer", {{"type", "NFC"}}},
         {"added_tokens", nlohmann::json::array({eos, mask})},
         {"pre_tokenizer", {{"pretokenizers", nlohmann::json::array({split, bytes})}}}});
}
class Engine final : public ITrtModule {
  public:
    explicit Engine(int stage) : stage_(stage) {}
    int calls{};
    TensorMap forward(const TensorMap& input) override {
        ++calls;
        if (stage_ == 0) {
            const auto& ids = input.at("input_ids");
            check(ids.shape == std::vector<int64_t>({1, 8}) &&
                      static_cast<const int32_t*>(ids.data)[0] == 120,
                  "raw prefix was changed");
            return {{"hidden", {hidden_.data(), {1, 8, 2048}, DType::kFloat32}}};
        }
        if (stage_ == 1) {
            check(input.at("attention_bias").shape == std::vector<int64_t>({1, 1, 8, 8}),
                  "missing block attention");
            return {{"next_hidden", {hidden_.data(), {1, 8, 2048}, DType::kFloat32}}};
        }
        return {{"tokens", {tokens_.data(), {1, 8, 1}, DType::kInt32}},
                {"confidence", {scores_.data(), {1, 8, 1}, DType::kFloat32}}};
    }
    void forward_async(const TensorMap&) override {
        throw std::logic_error("unexpected async path");
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return {}; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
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
    int stage_;
    std::array<float, 8 * 2048> hidden_{};
    std::array<int32_t, 8> tokens_{120, 65, 156892, 65, 65, 65, 65, 65};
    std::array<float, 8> scores_{1, 1, 1, 1, 1, 1, 1, 1};
};
void exercise() {
    Modules engines;
    for (int i = 0; i < 3; ++i)
        engines.push_back(std::make_unique<Engine>(i));
    const auto& first = static_cast<const Engine&>(*engines[0]);
    Pipeline model(std::move(engines), tokenizer(), "text_continuation");
    const auto bound = model.task_bindings();
    check(bound.size() == 1 && bound[0].key.id == "text_continuation" && bound[0].key.major == 1 &&
              bound[0].key.minor == 0,
          "missing semantic task");
    auto& task = *static_cast<internal::ITextContinuation*>(bound[0].implementation);
    const internal::ConfigEntry quality[] = {{"max_new_tokens", int64_t{3}},
                                             {"generation_mode", std::string_view{"quality"}}};
    const internal::ConfigEntry speed[] = {{"max_new_tokens", int64_t{3}},
                                           {"generation_mode", std::string_view{"speed"}},
                                           {"threshold", .5}};
    const auto direct = task.run({std::string_view{"x"}}, quality);
    check(direct.token_ids == std::vector<int32_t>({65, 156892}) && direct.text == "A",
          "quality lost EOS or modified the prefix");
    const int32_t prefix[] = {120};
    const auto calls = first.calls;
    auto reject = [&](const internal::TextContinuationRequest& req, internal::ConfigView config) {
        try {
            (void)task.run(req, config);
        } catch (const std::invalid_argument&) {
            check(first.calls == calls, "invalid request reached the engines");
            return;
        }
        throw std::runtime_error("invalid request accepted");
    };
    const int32_t masked[] = {120, 156895};
    reject({Span<const int32_t>{masked}}, quality);
    reject({std::string_view{"x<mask>"}}, quality);
    const int32_t invalid[] = {157184};
    reject({Span<const int32_t>{invalid}}, quality);
    for (const internal::ConfigEntry bad :
         {internal::ConfigEntry{"threshold", std::numeric_limits<double>::max()},
          {"max_new_tokens", int64_t{0}},
          {"block_length", int64_t{7}},
          {"generation_mode", std::string_view{"ar"}}}) {
        try {
            (void)task.run({std::string_view{"x"}}, {&bad, 1});
            throw std::runtime_error("invalid settings accepted");
        } catch (const internal::ConfigError&) {
            check(first.calls == calls, "invalid config reached the engines");
        }
    }
    const internal::ConfigEntry chat{"use_chat_template", true};
    reject({Span<const int32_t>{prefix}}, {&chat, 1});
    const auto recovered = task.run({Span<const int32_t>{prefix}}, speed);
    check(recovered.token_ids == direct.token_ids && recovered.text == direct.text,
          "speed or recovery failed");
}
} // namespace
int main() {
    try {
        exercise();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

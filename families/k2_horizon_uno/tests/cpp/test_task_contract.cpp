/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/k2_horizon_uno/runtime/chat_template.h"
#include "families/k2_horizon_uno/runtime/pipeline.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <unordered_map>
namespace {
using namespace trtmc;
constexpr int32_t capacity = 32, vocabulary = 250624;
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
class Tokens final : public ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string& text) const override {
        if (text.size() > 256 * 1024)
            throw std::runtime_error("oversized prefix reached tokenization");
        last = text;
        return text.empty() ? std::vector<int32_t>{} : std::vector<int32_t>{2, 3};
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string s;
        for (auto id : ids)
            s += std::to_string(id);
        return s;
    }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
    mutable std::string last;
};
class Module final : public ITrtModule {
  public:
    explicit Module(bool lora) : lora_(lora) {}
    int calls{}, resets{};
    bool bad_output{};
    std::vector<int32_t> starts;
    TensorMap forward(const TensorMap& inputs) override {
        const auto& ids = inputs.at("token_id");
        const auto rows = static_cast<int32_t>(ids.shape.at(0));
        check(rows > 0 && rows <= 8, "invalid speculative row count");
        const auto& mask = inputs.at("lora_mask");
        check(mask.shape == std::vector<int64_t>{lora_ ? rows : 0}, "wrong LoRA mask profile");
        if (lora_) {
            const auto* bits = static_cast<const float*>(mask.data);
            check(bits && bits[0] == 0 &&
                      std::all_of(bits + 1, bits + rows, [](float x) { return x == 1.F; }),
                  "draft-mask rows changed");
        }
        const auto* tokens = static_cast<const int32_t*>(ids.data);
        const auto begin = *static_cast<const int32_t*>(inputs.at("cache_write_indices").data);
        starts.push_back(begin);
        ++calls;
        check(*static_cast<const int32_t*>(inputs.at("key_value_lengths").data) == begin + rows,
              "wrong visible cache length");
        logits_.assign(static_cast<size_t>(rows) * vocabulary, -1.F);
        for (int32_t i = 0; i < rows; ++i)
            logits_[static_cast<size_t>(i) * vocabulary + (tokens[i] + 1) % vocabulary] = 5.F;
        return {{"logits",
                 {bad_output ? nullptr : logits_.data(), {rows, vocabulary}, DType::kFloat32}}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap& inputs) override { (void)forward(inputs); }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return lora_ ? 0 : 1; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& n) const override {
        return n == "cache_write_indices" || n == "key_value_lengths" || n == "position_id" ||
               n == "token_id" || n == "lora_mask" || n.rfind("cache_", 0) == 0;
    }
    bool has_output(const std::string& n) const override {
        return n == "logits" || n.rfind("present_", 0) == 0;
    }
    DType tensor_dtype(const std::string& n) const override {
        if (n == "logits" || n == "lora_mask")
            return DType::kFloat32;
        if (n == "position_id" || n == "token_id" || n == "cache_write_indices" ||
            n == "key_value_lengths")
            return DType::kInt32;
        return DType::kBFloat16;
    }
    std::vector<int64_t> tensor_shape(const std::string& n) const override {
        if (n == "cache_write_indices" || n == "key_value_lengths")
            return {1};
        return {1, 8, capacity, 128};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {8};
    }
    int32_t optimization_profile_count() const override { return 2; }
    void* device_ptr(const std::string& n) const override {
        auto key = n.rfind("present_", 0) == 0 ? "cache_" + n.substr(8) : n;
        return bindings_.at(key);
    }
    void bind_external(const std::string& n, void* p) override { bindings_[n] = p; }
    void bind_external(const std::string& n, void* p, const std::vector<int64_t>&) override {
        bind_external(n, p);
    }
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string& n) const override {
        return n == "position_id" || n == "token_id" || n == "lora_mask";
    }
    void reset_execution_context() override { ++resets; }
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool lora_;
    std::vector<float> logits_;
    std::unordered_map<std::string, void*> bindings_;
};
template <typename F>
void reject(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Uno accepted invalid input or configuration");
}
} // namespace
int main() {
    try {
        auto base = std::make_unique<Module>(false), draft = std::make_unique<Module>(true);
        auto* b = base.get();
        auto* l = draft.get();
        K2HorizonUnoKvCacheNames names;
        for (int i = 0; i < 36; ++i) {
            auto suffix = std::to_string(i);
            names.cache_k.push_back("cache_k_" + suffix);
            names.cache_v.push_back("cache_v_" + suffix);
            names.present_k.push_back("present_k_" + suffix);
            names.present_v.push_back("present_v_" + suffix);
        }
        auto storage = std::make_unique<K2HorizonUnoKvCache>(capacity, nullptr, names);
        storage->bind_to(*base);
        storage->bind_to(*draft);
        auto tokenizer = std::make_shared<Tokens>();
        K2HorizonUnoTextGenerationPipeline model(
            std::move(draft), std::move(base), std::move(storage), tokenizer, "text_continuation");
        auto tasks = model.task_bindings();
        check(tasks.size() == 1 && tasks[0].key.id == internal::ITextContinuation::kTask,
              "unbound Uno continuation");
        auto& api = *static_cast<internal::ITextContinuation*>(tasks[0].implementation);
        const int32_t ids[] = {2, 3};
        const internal::TextContinuationRequest prefix{Span<const int32_t>{ids}};
        const internal::ConfigEntry spec[] = {
            {"max_new_tokens", int64_t{4}},
            {"generation_mode", std::string_view{"linear_spec_lora"}},
            {"block_length", int64_t{3}},
            {"use_chat_template", true}};
        const std::string oversized(256 * 1024 + 1, 'x');
        try {
            (void)api.run({std::string_view{oversized}}, spec);
            throw std::runtime_error("oversized raw prefix was accepted");
        } catch (const std::invalid_argument&) {
        }
        auto out = api.run({std::string_view{"question"}}, spec);
        check(out.token_ids == std::vector<int32_t>{4, 5, 6, 7} && out.text == "4567" &&
                  tokenizer->last ==
                      k2_horizon_uno_apply_chat_template(kK2HorizonUnoPublisherChatTemplateFormat,
                                                         "question", "high") &&
                  l->calls > 0,
              "wrong publisher chat or speculative commit");
        const internal::ConfigEntry ar[] = {{"max_new_tokens", int64_t{4}},
                                            {"generation_mode", std::string_view{"AR"}},
                                            {"block_length", int64_t{1}}};
        int drafts = l->calls;
        check(api.run(prefix, ar).token_ids == out.token_ids && l->calls == drafts,
              "base autoregression used draft rows or changed IDs");
        const internal::ConfigEntry stop[] = {{"max_new_tokens", int64_t{4}},
                                              {"eos_token_id", int64_t{5}},
                                              {"generation_mode", std::string_view{"ar"}}};
        check(api.run(prefix, stop).token_ids == std::vector<int32_t>{4, 5},
              "raw custom EOS ignored");
        int calls = l->calls + b->calls;
        const internal::ConfigEntry none{"max_new_tokens", int64_t{0}};
        const auto empty = api.run({Span<const int32_t>{}}, {&none, 1});
        check(empty.token_ids.empty() && empty.setup_ms == 0 && empty.prefill_ms == 0 &&
                  empty.decode_ms == 0,
              "zero budget did work");
        for (internal::ConfigEntry wrong : {internal::ConfigEntry{"max_new_tokens", int64_t{-1}},
                                            {"max_new_tokens", int64_t{INT32_MAX} + 1},
                                            {"seed", int64_t{1}},
                                            {"block_length", int64_t{9}},
                                            {"min_p", 0.2},
                                            {"top_k", int64_t{2}},
                                            {"repetition_penalty", 1.1},
                                            {"use_chat_template", true}})
            if (wrong.name == "max_new_tokens") {
                reject([&] { (void)api.run(prefix, {&wrong, 1}); });
            } else {
                const internal::ConfigEntry options[] = {{"max_new_tokens", int64_t{4}}, wrong};
                reject([&] { (void)api.run(prefix, options); });
            }
        alignas(int32_t) unsigned char misaligned[8]{};
        const int32_t bad = -1;
        const internal::ConfigEntry one{"max_new_tokens", int64_t{1}};
        for (auto x : {Span<const int32_t>{nullptr, 1},
                       {reinterpret_cast<const int32_t*>(misaligned + 1), 1},
                       {&bad, 1},
                       {ids, capacity + 1}})
            reject([&] { (void)api.run({x}, {&one, 1}); });
        check(l->calls + b->calls == calls, "invalid inputs reached engines");
        const internal::ConfigEntry permitted[] = {
            {"max_new_tokens", int64_t{4}},
            {"temperature", 0.0},
            {"top_k", int64_t{6}},
            {"top_p", 0.5},
            {"generation_mode", std::string_view{"autoregressive"}}};
        check(api.run(prefix, permitted).token_ids == out.token_ids,
              "previously accepted greedy controls changed token selection");
        b->bad_output = true;
        bool bad_output_rejected = false;
        try {
            (void)api.run(prefix, ar);
        } catch (const std::runtime_error&) {
            bad_output_rejected = true;
        }
        check(bad_output_rejected, "missing engine logits were accepted");
        b->bad_output = false;
        check(api.run(prefix, ar).token_ids == out.token_ids && b->resets > 0 && l->resets > 0,
              "valid Uno call did not recover");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

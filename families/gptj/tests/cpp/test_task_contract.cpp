/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/gptj/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
namespace {
using namespace trtmc;
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
class Tokens final : public gptj::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& x) const override {
        return x.empty() ? std::vector<int32_t>{} : std::vector<int32_t>{2, 3};
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string out;
        for (auto id : ids)
            out += std::to_string(id);
        return out;
    }
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};
class Module final : public ITrtModule {
  public:
    int calls{};
    std::vector<int32_t> observed;
    TensorMap forward(const TensorMap& in) override {
        ++calls;
        const auto token = *static_cast<const int32_t*>(in.at("input_ids").data);
        const auto position = *static_cast<const int32_t*>(in.at("position").data);
        const auto* previous = static_cast<const float*>(in.at("past_k_0").data);
        const auto* values = static_cast<const float*>(in.at("past_v_0").data);
        if (position == 0) {
            observed.clear();
            check(previous[0] == 0 && values[0] == 0, "GPT-J did not start with a fresh cache");
        }
        check(static_cast<size_t>(position) == observed.size(), "wrong GPT-J decode position");
        if (position > 0)
            check(previous[position - 1] == observed.back() &&
                      values[position - 1] == -observed.back(),
                  "previous token KV was lost");
        observed.push_back(token);
        std::copy_n(previous, 32, k.begin());
        std::copy_n(values, 32, v.begin());
        k[position] = token;
        v[position] = -token;
        logits.fill(-5);
        logits[(token + 1) % 8] = 5;
        return {{"present_k_0", {k.data(), {32, 1}, DType::kFloat32}},
                {"present_v_0", {v.data(), {32, 1}, DType::kFloat32}},
                {"logits", {logits.data(), {1, 8}, DType::kFloat32}}};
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
        return {{"input_ids", {1}, DType::kInt32, true},
                {"position", {1}, DType::kInt32, true},
                {"past_k_0", {32, 1}, DType::kFloat32, true},
                {"past_v_0", {32, 1}, DType::kFloat32, true}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"logits", {1, 8}, DType::kFloat32, false},
                {"present_k_0", {32, 1}, DType::kFloat32, false},
                {"present_v_0", {32, 1}, DType::kFloat32, false}};
    }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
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
    std::array<float, 32> k{}, v{};
    std::array<float, 8> logits{};
};
template <class F>
void reject(F op) {
    try {
        op();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("GPT-J accepted invalid input");
}
} // namespace
int main() {
    try {
        auto module = std::make_unique<Module>();
        const auto* calls = module.get();
        gptj::Config cfg;
        cfg.vocab_size = 8;
        cfg.num_layers = 1;
        cfg.kv_width = 1;
        cfg.max_sequence_length = 32;
        cfg.bos_token_id = 1;
        cfg.eos_token_id = 7;
        gptj::Pipeline model(std::move(module), std::make_unique<Tokens>(), cfg);
        const auto bound = model.task_bindings();
        check(bound.size() == 1 && bound.front().key.id == internal::ITextContinuation::kTask,
              "missing continuation Task");
        auto& task = *static_cast<internal::ITextContinuation*>(bound[0].implementation);
        const internal::ConfigEntry limit{"max_new_tokens", int64_t{2}};
        const int32_t valid[] = {2, 3};
        const auto out = task.run({std::string_view{"prompt"}}, {&limit, 1});
        check(out.token_ids == std::vector<int32_t>{4, 5} && out.text == "45" &&
                  calls->observed == std::vector<int32_t>{2, 3, 4},
              "wrong native continuation");
        check(task.run({Span<const int32_t>{valid}}, {&limit, 1}).token_ids == out.token_ids,
              "pretokenized prefix changed the continuation");
        const auto bos = task.run({Span<const int32_t>{}}, {&limit, 1});
        check(bos.token_ids == std::vector<int32_t>{2, 3} && calls->observed[0] == 1,
              "empty prefix omitted the checkpoint BOS");
        const internal::ConfigEntry eos{"eos_token_id", int64_t{4}};
        check(task.run({Span<const int32_t>{valid}}, {&eos, 1}).token_ids ==
                  std::vector<int32_t>{4},
              "EOS override was lost");
        const internal::ConfigEntry compatibility[] = {{"max_new_tokens", int64_t{2}},
                                                       {"temperature", 0.7},
                                                       {"top_p", 0.65},
                                                       {"min_p", 0.1},
                                                       {"seed", int64_t{17}}};
        check(task.run({Span<const int32_t>{valid}}, compatibility).token_ids == out.token_ids,
              "previously accepted controls changed greedy generation");
        const auto before = calls->calls;
        const int32_t bad = -1;
        alignas(int32_t) unsigned char bytes[8]{};
        for (auto ids : {Span<const int32_t>{nullptr, 1},
                         {&bad, 1},
                         {reinterpret_cast<const int32_t*>(bytes + 1), 1},
                         {valid, 33}})
            reject([&] { (void)task.run({ids}, {}); });
        for (internal::ConfigEntry entry :
             {internal::ConfigEntry{"max_new_tokens", int64_t{INT32_MAX} + 1},
              {"eos_token_id", int64_t{8}},
              {"top_k", int64_t{2}},
              {"use_chat_template", true},
              {"top_p", 1.0000000001},
              {"temperature", -1.0},
              {"repetition_penalty", 1.4}})
            reject([&] { (void)task.run({Span<const int32_t>{valid}}, {&entry, 1}); });
        check(calls->calls == before, "malformed inputs reached the engine");
        check(task.run({Span<const int32_t>{valid}}, {&limit, 1}).token_ids == out.token_ids,
              "same-model recovery failed");
        const internal::ConfigEntry fallback{"max_new_tokens", int64_t{-7}};
        check(task.run({Span<const int32_t>{valid}}, {&fallback, 1}).token_ids ==
                  task.run({Span<const int32_t>{valid}}, {}).token_ids,
              "nonpositive budget default was lost");
        auto bad_geometry = cfg;
        bad_geometry.max_sequence_length = 2000000000;
        reject([&] {
            gptj::Pipeline bad_model(std::make_unique<Module>(), std::make_unique<Tokens>(),
                                     bad_geometry);
        });
        cfg.num_layers = INT32_MAX;
        cfg.kv_width = INT32_MAX;
        cfg.max_sequence_length = INT32_MAX;
        reject([&] { cfg.validate(); });
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

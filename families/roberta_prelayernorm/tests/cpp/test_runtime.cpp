/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/roberta_prelayernorm/runtime/pipeline.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace trtmc;
using namespace trtmc::roberta_prelayernorm;
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("masked-token runtime contract failed");
}
class Tokenizer final : public ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string&) const override { return {4, 7, 7}; }
    std::string decode(const std::vector<int32_t>&) const override { return {}; }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};
class Engine final : public ITrtModule {
  public:
    int calls{0};
    std::vector<float> states;
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        const auto& ids = inputs.at("input_ids");
        const auto& mask = inputs.at("attention_mask");
        check(ids.dtype == DType::kInt32 && mask.dtype == DType::kInt32);
        check(ids.shape == std::vector<int64_t>{6} && mask.shape == ids.shape);
        const auto* id_data = static_cast<const int32_t*>(ids.data);
        const auto* mask_data = static_cast<const int32_t*>(mask.data);
        check(id_data[5] == 1 && mask_data[5] == 0);
        check(id_data[0] == 0 && id_data[4] == 2);
        for (int index = 0; index < 5; ++index)
            check(mask_data[index] == 1);
        states.resize(48);
        for (int index = 0; index < 48; ++index)
            states[index] = static_cast<float>(index);
        return {{"logits", {states.data(), {6, 8}, DType::kFloat32}}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::logic_error("unused");
    }
    void forward_device_async(const DeviceTensorMap&) override { throw std::logic_error("unused"); }
    void forward_async(const TensorMap&) override { throw std::logic_error("unused"); }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override {
        return {{"input_ids", {6}, DType::kInt32, true},
                {"attention_mask", {6}, DType::kInt32, true}};
    }
    std::vector<TensorInfo> output_info() const override {
        return {{"hidden_states", {6, 2}, DType::kFloat32, false}};
    }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {4}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {8};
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
};
} // namespace
int main() {
    auto engine = std::make_unique<Engine>();
    auto* observed = engine.get();
    Pipeline pipeline(std::move(engine), std::make_unique<Tokenizer>(),
                      {6, 8, 1, 0, 2, 7, "test-vocabulary"});
    auto result = pipeline.run({std::string_view("two masks")}, {});
    check(observed->calls == 1 && result.logits.rows == 2 && result.logits.columns == 8);
    check(result.positions[0].token_index == 2 && result.positions[1].token_index == 3);
    check(result.logits.values.front() == 16.0f && result.logits.values.back() == 31.0f);
    check(result.vocabulary_id == "test-vocabulary");
    for (const auto& ids :
         {std::vector<int32_t>{}, {0, 4, 2}, {0, 7, 1, 2}, {0, 7, 8, 2}, {0, 7, 4, 4, 4, 4, 2}}) {
        bool rejected = false;
        try {
            pipeline.run({Span<const int32_t>(ids.data(), ids.size())}, {});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected && observed->calls == 1);
    }
    const std::vector<int32_t> ids{0, 4, 7, 7, 2};
    auto repeated = pipeline.run({Span<const int32_t>(ids.data(), ids.size())}, {});
    check(repeated.logits.values == result.logits.values && observed->calls == 2);
    check(pipeline.task_bindings().size() == 1);
    std::cout << "masked-token framing, padding, row selection, and preflight passed\n";
}

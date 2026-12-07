/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ctrl/runtime/model.h"

#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

using namespace trtmc;

class TestModule final : public ITrtModule {
  public:
    TensorMap forward(const TensorMap&) override {
        ++calls;
        if (fail_next) {
            healthy = false;
            throw std::runtime_error("simulated stream synchronization failure");
        }
        return {{"logits", {null_logits ? nullptr : logits, logits_shape, DType::kFloat32}}};
    }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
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
    int32_t optimization_profile_count() const override { return 2; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return healthy; }
    void keep_alive(std::shared_ptr<void>) override {}

    float logits[2]{0.0F, 1.0F};
    std::vector<int64_t> logits_shape{1, 2};
    bool null_logits{false};
    int calls{0};
    bool fail_next{false};
    bool healthy{true};
};

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

enum class Mode { Prefill, Decode, Logits };

void check_execution(Mode mode) {
    auto prefill = std::make_unique<TestModule>();
    auto decode = std::make_unique<TestModule>();
    auto* pre = prefill.get();
    auto* dec = decode.get();
    ctrl::CtrlModel model(std::move(prefill), std::move(decode),
                          std::make_unique<ctrl::KvCache>(1, 1, 1, 4, nullptr),
                          std::make_unique<ctrl::Tokenizer>(
                              R"({"format":"ctrl-bpe-v1","vocab":{"<unk>":0,"x":1},"merges":[]})"),
                          ctrl::ModelConfig{2, {}});
    const internal::TextContinuationRequest request{std::string_view("x")};
    const internal::ConfigEntry one[]{{"max_new_tokens", std::int64_t{1}}};
    const internal::ConfigEntry two[]{{"max_new_tokens", std::int64_t{2}}};

    check(model.run(request, {one, 1}).token_ids == std::vector<std::int32_t>{1},
          "healthy model must accept a request");
    if (mode == Mode::Logits) {
        pre->logits_shape = {2, 1};
        bool wrong_shape_rejected = false;
        try {
            model.run(request, {one, 1});
        } catch (const std::runtime_error& error) {
            wrong_shape_rejected =
                std::string_view(error.what()) == "CTRL engine did not return one FP32 logits row";
        }
        check(wrong_shape_rejected, "a two-row tensor is not a single logits row");
        pre->logits_shape = {1, 2};
        pre->null_logits = true;
        bool null_rejected = false;
        try {
            model.run(request, {one, 1});
        } catch (const std::runtime_error& error) {
            null_rejected =
                std::string_view(error.what()) == "CTRL engine did not return one FP32 logits row";
        }
        check(null_rejected, "a logits row must have host storage");
        return;
    }
    auto* failing = mode == Mode::Decode ? dec : pre;
    failing->fail_next = true;
    try {
        model.run(request, {two, 1});
        throw std::logic_error("expected a synchronization failure");
    } catch (const std::runtime_error& error) {
        check(std::string_view(error.what()) == "simulated stream synchronization failure",
              "the selected profile must fail during execution");
    }
    check(!failing->ok(), "the failing profile must report an unusable stream");
    const int prefill_calls = pre->calls;
    const int decode_calls = dec->calls;
    bool refused = false;
    try {
        model.run(request, {one, 1});
    } catch (const std::runtime_error& error) {
        refused = std::string_view(error.what()) ==
                  "CTRL shared execution is unusable; recreate the model";
    }
    check(refused && pre->calls == prefill_calls && dec->calls == decode_calls,
          "a new request must be rejected without forwarding on either profile");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        check_execution(Mode::Decode);
        check_execution(Mode::Prefill);
        check_execution(Mode::Logits);
    } else {
        const std::string_view mode(argv[1]);
        check(mode == "decode" || mode == "prefill" || mode == "logits", "unknown test mode");
        check_execution(mode == "decode"    ? Mode::Decode
                        : mode == "prefill" ? Mode::Prefill
                                            : Mode::Logits);
    }
}

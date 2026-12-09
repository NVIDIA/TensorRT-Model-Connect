/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/granitemoeshared/runtime/pipeline.h"

#include <cuda_runtime_api.h>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
int synchronizations = 0;
bool fail_next_sync = false;
} // namespace

extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    ++synchronizations;
    if (!fail_next_sync)
        return cudaSuccess;
    fail_next_sync = false;
    return cudaErrorUnknown;
}

namespace {
using namespace trtmc;
using namespace trtmc::granitemoeshared;

class Module final : public ITrtModule {
  public:
    bool ready = true;
    int calls = 0;

    TensorMap forward(const TensorMap&) override {
        ++calls;
        throw std::runtime_error("injected prefill enqueue failure");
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
    bool ok() const override { return ready; }
    void keep_alive(std::shared_ptr<void>) override {}
};

template <typename Work>
void expect_error(Work work, std::string_view expected) {
    try {
        work();
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("expected runtime error was not raised");
}

void test_failed_profile_and_enqueue() {
    auto prefill = std::make_unique<Module>();
    auto decode = std::make_unique<Module>();
    auto* prefill_state = prefill.get();
    auto* decode_state = decode.get();
    // The injected forward fails before any present K/V output is processed.
    // A zero-layer cache keeps this failure injection independent of GPU allocation.
    auto cache = std::make_unique<KvCache>(0, 256, 2, nullptr, DType::kFloat32);
    auto tokenizer = Tokenizer::create(R"({
      "version":"1.0","truncation":null,"padding":null,"normalizer":null,
      "pre_tokenizer":{"type":"Sequence","pretokenizers":[
        {"type":"Digits","individual_digits":true},
        {"type":"ByteLevel","add_prefix_space":false,"use_regex":true}
      ]},
      "decoder":{"type":"ByteLevel"},"post_processor":null,
      "model":{"type":"BPE","byte_fallback":false,"ignore_merges":false,"fuse_unk":false,
               "unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,
               "vocab":{"a":0},"merges":[]},"added_tokens":[]
    })");
    Pipeline pipeline(std::move(prefill), std::move(decode), std::move(cache), std::move(tokenizer),
                      PipelineConfig{1, 1, 1, {0}});
    const internal::TextContinuationRequest request{std::string_view("a")};
    const auto run = [&] { pipeline.run(request, {}); };

    for (auto* profile : {prefill_state, decode_state}) {
        profile->ready = false;
        expect_error(run, "cannot reuse a failed engine context");
        profile->ready = true;
        if (prefill_state->calls != 0)
            throw std::runtime_error("an unhealthy profile reached prefill");
    }
    const int before = synchronizations;
    expect_error(run, "injected prefill enqueue failure");
    if (prefill_state->calls != 1 || synchronizations != before + 1)
        throw std::runtime_error("pipeline did not drain the failed prefill");
}

void test_initial_sync_failure_is_drained() {
    const int before = synchronizations;
    fail_next_sync = true;
    expect_error([] { KvCache cache(0, 2, 2, nullptr, DType::kFloat32); },
                 "KV cache initialisation failed");
    if (synchronizations != before + 2)
        throw std::runtime_error("cache construction did not drain the failed stream");
}
} // namespace

int main() {
    try {
        test_failed_profile_and_enqueue();
        test_initial_sync_failure_is_drained();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

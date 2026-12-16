/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/biogpt/runtime/pipeline.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

extern "C" cudaError_t CUDARTAPI cudaMallocHost(void** ptr, std::size_t size) {
    *ptr = std::malloc(size);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFreeHost(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* dst, int value, std::size_t size,
                                                 cudaStream_t stream) {
    if (!dst || !stream)
        return cudaErrorInvalidValue;
    std::memset(dst, value, size);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, std::size_t size,
                                                 cudaMemcpyKind kind, cudaStream_t stream) {
    if (!dst || !src || !stream ||
        (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyHostToDevice &&
         kind != cudaMemcpyDeviceToDevice))
        return cudaErrorInvalidValue;
    std::memcpy(dst, src, size);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
    return stream ? cudaSuccess : cudaErrorInvalidValue;
}

namespace {
using namespace trtmc;
namespace bio = trtmc::biogpt;
constexpr int32_t capacity = 140;
void check(bool condition, const char* why) {
    if (!condition)
        throw std::runtime_error(why);
}
class Tokenizer final : public bio::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& text) const override {
        if (text.empty())
            return {};
        if (text != "prefix")
            throw std::runtime_error("unexpected input passed to tokenizer");
        return {1, 2};
    }
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string out;
        for (auto id : ids)
            out += static_cast<char>('0' + id);
        return out;
    }
};

class Engine final : public ITrtModule {
  public:
    int calls{0};
    std::vector<int32_t> positions, tokens;
    bool fail_once{false};
    TensorMap forward(const TensorMap&) override {
        throw std::logic_error("expected native device path");
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {
        ++calls;
        check(position >= 0 && position < capacity, "bad position");
        if (!position) {
            for (const auto& cache : {&past_k, &past_v})
                check(std::all_of(cache->begin(), cache->end(), [](float x) { return x == 0.0F; }),
                      "cache not reset");
        } else {
            check(past_k[position - 1] == float(tokens.back() + 1) &&
                      past_v[position - 1] == float(position),
                  "cache row not advanced");
        }
        positions.push_back(position);
        tokens.push_back(token);
        if (fail_once) {
            fail_once = false;
            throw std::runtime_error("simulated decoder failure");
        }
        present_k[position] = float(token + 1);
        present_v[position] = float(position + 1);
        logits.fill(0);
        logits[token % 2 ? 2 : 3] = 1;
    }
    void forward_async(const TensorMap&) override { throw std::logic_error("unexpected path"); }
    void sync() override {}
    cudaStream_t stream() const override { return reinterpret_cast<cudaStream_t>(1); }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override {
        return name == "input_ids" || name == "position" || name.rfind("past_", 0) == 0;
    }
    bool has_output(const std::string& name) const override {
        return name == "logits" || name.rfind("present_", 0) == 0;
    }
    DType tensor_dtype(const std::string& name) const override {
        return name == "input_ids" || name == "position" ? DType::kInt32 : DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "logits")
            return {1, 8};
        if (name == "input_ids" || name == "position")
            return {1};
        return {capacity, 1};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& name) const override {
        if (name == "input_ids")
            return &token;
        if (name == "position")
            return &position;
        if (name == "logits")
            return logits.data();
        if (name == "past_k_0")
            return past_k.data();
        if (name == "past_v_0")
            return past_v.data();
        if (name == "present_k_0")
            return present_k.data();
        if (name == "present_v_0")
            return present_v.data();
        return nullptr;
    }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    mutable int32_t token{}, position{};
    mutable std::array<float, 8> logits{};
    mutable std::array<float, capacity> past_k{}, past_v{}, present_k{}, present_v{};
};

void validate() {
    auto engine = std::make_unique<Engine>();
    auto* decoder = engine.get();
    bio::Config geometry{8, 1, 1, capacity, 1, 7, "text_continuation"};
    bio::Pipeline model(std::move(engine), std::make_unique<Tokenizer>(), geometry);
    auto bindings = model.task_bindings();
    using Task = internal::ITextContinuation;
    check(model.task() == Task::kTask && bindings.size() == 1 &&
              bindings[0].key.id == Task::kTask && bindings[0].key.major == 1 &&
              bindings[0].key.minor == 0,
          "incorrect task discovery");
    auto& task = *static_cast<Task*>(bindings[0].implementation);
    const std::int32_t prefix[] = {1, 2};
    const auto ids = Span<const std::int32_t>{prefix};
    const auto first = task.run({std::string_view{"prefix"}}, {});
    check(first.token_ids.size() == 16 && first.text == "3232323232323232",
          "typed/CLI generation default");
    check(decoder->positions.front() == 0 && decoder->positions.back() == 16,
          "decoder cache positions do not correspond to the raw prompt and budget");
    auto& legacy = static_cast<ITextGeneration&>(model);
    check(legacy.generate("prefix").token_ids.size() == 128, "original direct default");
    const internal::ConfigEntry zero{"max_new_tokens", std::int64_t{0}};
    const internal::ConfigEntry neg{"max_new_tokens", std::int64_t{INT32_MIN}};
    check(task.run({ids}, {&zero, 1}).token_ids == first.token_ids &&
              task.run({ids}, {&neg, 1}).token_ids == first.token_ids,
          "signed default budget");
    const internal::ConfigEntry eos{"eos_token_id", std::int64_t{3}};
    check(task.run({ids}, {&eos, 1}).token_ids == std::vector<int32_t>{3}, "EOS replacement");
    const internal::ConfigEntry one{"max_new_tokens", std::int64_t{1}};
    check(task.run({Span<const int32_t>{}}, {&one, 1}).token_ids == std::vector<int32_t>{2} &&
              decoder->tokens.back() == 1,
          "empty prefix starts at BOS");
    const auto before = decoder->calls;
    const int32_t bad = 8;
    alignas(int32_t) unsigned char bytes[sizeof(int32_t) + 1]{};
    for (auto span : {Span<const int32_t>{&bad, 1},
                      {nullptr, 1},
                      {reinterpret_cast<const int32_t*>(bytes + 1), 1},
                      {prefix, capacity + 1}}) {
        bool rejected = false;
        try {
            (void)task.run({span}, {});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected && decoder->calls == before, "invalid storage reached the decoder");
    }
    const std::string long_text(64 * 1024 + 1, ' ');
    bool rejected = false;
    try {
        (void)task.run({long_text}, {});
    } catch (const internal::ConfigError&) {
        rejected = true;
    }
    check(rejected && decoder->calls == before, "byte limit");
    for (internal::ConfigEntry field :
         {internal::ConfigEntry{"max_new_tokens", std::int64_t{INT64_MAX}},
          {"max_new_tokens", std::int64_t{capacity}},
          {"eos_token_id", std::int64_t{8}},
          {"top_k", std::int64_t{2}},
          {"generation_mode", std::string_view{long_text}},
          {"use_chat_template", true},
          {"repetition_penalty", 1.1}}) {
        rejected = false;
        try {
            (void)task.run({ids}, {&field, 1});
        } catch (const internal::ConfigError&) {
            rejected = true;
        }
        check(rejected && decoder->calls == before, "invalid config reached decoder");
    }
    decoder->fail_once = true;
    rejected = false;
    try {
        (void)task.run({ids}, {});
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected && task.run({ids}, {}).token_ids == first.token_ids,
          "state recovery after drained failure");
}
} // namespace
int main() {
    try {
        validate();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

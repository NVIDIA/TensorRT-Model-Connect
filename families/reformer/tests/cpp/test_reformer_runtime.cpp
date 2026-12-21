/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/reformer/runtime/byte_codec.h"
#include "families/reformer/runtime/engine_contract.h"
#include "families/reformer/runtime/sampler.h"
#include "families/reformer/runtime/text_config.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc;
using namespace trtmc::reformer;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(std::string("Test failed: ") + message);
}

template <class Exc, class Fn>
void expect_throw(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const Exc&) {
        return;
    }
    throw std::runtime_error(std::string("Expected exception: ") + message);
}

class FakeTrtModule final : public ITrtModule {
  public:
    std::int32_t profile{0};
    std::int32_t profile_count{2};
    std::vector<TensorInfo> inputs;
    std::vector<TensorInfo> outputs;
    std::map<std::string, std::pair<std::vector<int64_t>, std::vector<int64_t>>> profile_bounds;

    TensorMap forward(const TensorMap&) override { return {}; }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return profile; }
    std::vector<TensorInfo> input_info() const override { return inputs; }
    std::vector<TensorInfo> output_info() const override { return outputs; }
    bool has_input(const std::string& name) const override {
        for (const auto& info : inputs) {
            if (info.name == name)
                return true;
        }
        return false;
    }
    bool has_output(const std::string& name) const override {
        for (const auto& info : outputs) {
            if (info.name == name)
                return true;
        }
        return false;
    }
    DType tensor_dtype(const std::string& name) const override {
        for (const auto& info : inputs) {
            if (info.name == name)
                return info.dtype;
        }
        for (const auto& info : outputs) {
            if (info.name == name)
                return info.dtype;
        }
        throw std::runtime_error("missing tensor: " + name);
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        for (const auto& info : inputs) {
            if (info.name == name)
                return info.shape;
        }
        for (const auto& info : outputs) {
            if (info.name == name)
                return info.shape;
        }
        throw std::runtime_error("missing tensor: " + name);
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t,
                                             ProfileShapeSelector selector) const override {
        const auto it = profile_bounds.find(name);
        if (it == profile_bounds.end())
            throw std::runtime_error("missing profile bounds: " + name);
        return selector == ProfileShapeSelector::kMin ? it->second.first : it->second.second;
    }
    int32_t optimization_profile_count() const override { return profile_count; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return true; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};

FakeTrtModule make_valid_module(const EngineShape& shape, std::int64_t max_tokens) {
    FakeTrtModule mod;
    mod.inputs = {
        {"token_id", {-1}, DType::kInt32},           {"position_id", {-1}, DType::kInt32},
        {"cache_write_indices", {1}, DType::kInt32}, {"key_value_lengths", {1}, DType::kInt32},
        {"key_positions", {-1}, DType::kInt32},
    };
    mod.outputs = {{"logits", {1, shape.vocab_size}, DType::kFloat32}};
    const std::vector<int64_t> cache{1, shape.num_heads, shape.max_cache_length, shape.head_dim};
    for (std::int32_t layer = 0; layer < shape.num_layers; ++layer) {
        const auto suffix = "_" + std::to_string(layer);
        mod.inputs.push_back({"cache_k" + suffix, cache, DType::kFloat32});
        mod.inputs.push_back({"cache_v" + suffix, cache, DType::kFloat32});
        mod.outputs.push_back({"present_k" + suffix, cache, DType::kFloat32});
        mod.outputs.push_back({"present_v" + suffix, cache, DType::kFloat32});
    }
    mod.profile_bounds["token_id"] = {{1}, {max_tokens}};
    mod.profile_bounds["position_id"] = {{1}, {max_tokens}};
    mod.profile_bounds["key_positions"] = {{1}, {shape.max_cache_length}};
    return mod;
}

void test_byte_codec() {
    ByteCodec codec(258, {2});
    const auto ids = codec.encode("Hi!", 16);
    check(ids == std::vector<std::int32_t>({74, 107, 35}), "ASCII byte+2 encoding");
    check(codec.decode(Span<const std::int32_t>(ids.data(), ids.size())) == "Hi!",
          "ASCII roundtrip");

    // Multi-byte UTF-8 round-trip (2-, 3-, and 4-byte code points).
    const std::string utf8 = "caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x9A\x80";
    const auto utf8_ids = codec.encode(utf8, 32);
    check(codec.decode(Span<const std::int32_t>(utf8_ids.data(), utf8_ids.size())) == utf8,
          "UTF-8 multi-byte roundtrip");

    // Pad (0), reserved (1), and EOS (2) are skipped during text decoding.
    const std::vector<std::int32_t> with_specials{0, 1, 67, 2, 68, 0};
    check(codec.decode(Span<const std::int32_t>(with_specials.data(), with_specials.size())) ==
              "AB",
          "skip pad/reserved/eos");

    // Truncated multi-byte UTF-8 and stray continuation bytes map to U+FFFD cleanly.
    const std::vector<std::int32_t> truncated{
        67,       0xC3 + 2, 68,       // truncated 2-byte before 'B'
        0xE2 + 2, 0x82 + 2, 69,       // truncated 3-byte (2-byte maximal subpart -> one U+FFFD)
        0x80 + 2,                     // stray continuation byte
        0xED + 2, 0xA0 + 2, 0x80 + 2, // UTF-16 surrogate (3 invalid bytes -> 3 U+FFFD)
        0xE0 + 2, 0x80 + 2, 0xAF + 2, // overlong 3-byte sequence (3 U+FFFD)
    };
    const std::string expected = std::string("A\xEF\xBF\xBD") + "B\xEF\xBF\xBD" + "C\xEF\xBF\xBD" +
                                 "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD" +
                                 "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD";
    check(codec.decode(Span<const std::int32_t>(truncated.data(), truncated.size())) == expected,
          "malformed UTF-8 maximal-subpart replacement");

    // Bounds & error checks.
    expect_throw<std::invalid_argument>([&] { codec.encode("abcd", 3); }, "exceeds max_tokens");
    ByteCodec tiny_codec(10, {});
    expect_throw<std::invalid_argument>([&] { tiny_codec.encode("A", 4); },
                                        "byte+2 exceeds tiny vocab");
    const std::vector<std::int32_t> bad_id{258};
    expect_throw<std::invalid_argument>(
        [&] { codec.decode(Span<const std::int32_t>(bad_id.data(), bad_id.size())); },
        "decode out-of-range id");
}

void test_sampler() {
    // Greedy tie-breaking picks smallest index.
    Sampler greedy(SamplingParams{0.0, 1, 1.0, 0.0, -1});
    check(greedy.sample({1.0f, 3.0f, 3.0f, 2.0f}) == 1, "greedy tie break");

    // NaN / Inf logits must throw.
    expect_throw<std::runtime_error>(
        [&] { greedy.sample({1.0f, std::numeric_limits<float>::quiet_NaN()}); },
        "reject NaN logit");
    expect_throw<std::runtime_error>(
        [&] { greedy.sample({1.0f, std::numeric_limits<float>::infinity()}); }, "reject Inf logit");

    // Seeded sampling repeats deterministically and top_k=0 covers the full vocabulary.
    std::vector<float> flat(258, 0.0f);
    SamplingParams full_vocab{1.0, 0, 1.0, 0.0, 1234};
    Sampler s1(full_vocab), s2(full_vocab);
    std::vector<std::int32_t> draws1, draws2;
    bool saw_high = false;
    for (int i = 0; i < 64; ++i) {
        const auto a = s1.sample(flat);
        const auto b = s2.sample(flat);
        check(a == b, "same seed repeats");
        if (a >= 128)
            saw_high = true;
        draws1.push_back(a);
        draws2.push_back(b);
    }
    check(saw_high, "top_k=0 reaches full vocabulary");

    Sampler s3(SamplingParams{1.0, 0, 1.0, 0.0, 1235});
    std::vector<std::int32_t> draws3;
    for (int i = 0; i < 64; ++i)
        draws3.push_back(s3.sample(flat));
    check(draws3 != draws1, "different seed diverges");

    // top_p=0 keeps only top token.
    Sampler top_p_zero(SamplingParams{1.0, 0, 0.0, 0.0, 7});
    check(top_p_zero.sample({0.1f, 0.5f, 0.2f}) == 1, "top_p=0 picks argmax");

    // top_p-only (default top_k=1) uses full vocabulary for nucleus sampling rather than argmax.
    std::vector<float> equal_four{1.0f, 1.0f, 1.0f, 1.0f, -100.0f};
    Sampler top_p_only(SamplingParams{1.0, 1, 0.9, 0.0, 99});
    bool saw_non_argmax_top_p = false;
    for (int i = 0; i < 32; ++i) {
        const auto pick = top_p_only.sample(equal_four);
        check(pick >= 0 && pick < 4, "top_p-only stays within nucleus");
        if (pick != 0)
            saw_non_argmax_top_p = true;
    }
    check(saw_non_argmax_top_p, "top_p-only with default top_k=1 samples beyond argmax");

    // min_p-only (default top_k=1) also uses full vocabulary rather than collapsing to argmax.
    Sampler min_p_only(SamplingParams{1.0, 1, 1.0, 0.1, 101});
    bool saw_non_argmax_min_p = false;
    for (int i = 0; i < 32; ++i) {
        const auto pick = min_p_only.sample(equal_four);
        check(pick >= 0 && pick < 4, "min_p-only stays within support");
        if (pick != 0)
            saw_non_argmax_min_p = true;
    }
    check(saw_non_argmax_min_p, "min_p-only with default top_k=1 samples beyond argmax");

    // Explicit top_k > 1 still caps candidates before top_p.
    Sampler explicit_top_k(SamplingParams{1.0, 2, 0.99, 0.0, 77});
    for (int i = 0; i < 32; ++i) {
        const auto pick = explicit_top_k.sample(equal_four);
        check(pick == 0 || pick == 1, "explicit top_k=2 restricts candidates");
    }
}

void test_text_config() {
    const internal::ConfigView empty{};
    const auto cfg = parse_text_config(empty, 256);
    check(cfg.max_new_tokens == 64 && cfg.sampling.top_k == 1, "default text config");

    const internal::ConfigEntry bad_max{"max_new_tokens", std::int64_t{0}};
    expect_throw<internal::ConfigError>(
        [&] { parse_text_config(Span<const internal::ConfigEntry>(&bad_max, 1), 256); },
        "max_new_tokens=0");
    const internal::ConfigEntry over_cap{"max_new_tokens", std::int64_t{257}};
    expect_throw<internal::ConfigError>(
        [&] { parse_text_config(Span<const internal::ConfigEntry>(&over_cap, 1), 256); },
        "max_new_tokens > capacity");
    const internal::ConfigEntry neg_temp{"temperature", -0.1};
    expect_throw<internal::ConfigError>(
        [&] { parse_text_config(Span<const internal::ConfigEntry>(&neg_temp, 1), 256); },
        "negative temperature");
    const internal::ConfigEntry nan_top_p{"top_p", std::numeric_limits<double>::quiet_NaN()};
    expect_throw<internal::ConfigError>(
        [&] { parse_text_config(Span<const internal::ConfigEntry>(&nan_top_p, 1), 256); },
        "NaN top_p");
}

void test_engine_contract() {
    const EngineShape shape{258, 3, 2, 16, 16};
    auto mod = make_valid_module(shape, 16);
    validate_engine(shape, mod, 16);

    auto wrong_profiles = mod;
    wrong_profiles.profile_count = 1;
    expect_throw<std::runtime_error>([&] { validate_engine(shape, wrong_profiles, 16); },
                                     "single profile rejected");

    auto wrong_bounds = mod;
    wrong_bounds.profile_bounds["token_id"] = {{1}, {8}};
    expect_throw<std::runtime_error>([&] { validate_engine(shape, wrong_bounds, 16); },
                                     "max_tokens mismatch rejected");

    auto wrong_logits = mod;
    wrong_logits.outputs[0].shape = {1, 257};
    expect_throw<std::runtime_error>([&] { validate_engine(shape, wrong_logits, 16); },
                                     "logits vocab mismatch rejected");
}

} // namespace

int main() {
    try {
        test_byte_codec();
        test_sampler();
        test_text_config();
        test_engine_contract();
        std::cout << "test_reformer_runtime: all tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

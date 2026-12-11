/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unicode/unistr.h>
namespace {
using namespace trtmc;
using namespace trtmc::colqwen2;
void check(bool ok, const char* text) {
    if (!ok)
        throw std::runtime_error(text);
}
nlohmann::json tokenizer_fixture() {
    nlohmann::json vocab = nlohmann::json::object(), added = nlohmann::json::array();
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        std::string symbol;
        icu::UnicodeString(static_cast<UChar32>(direct ? byte : 256 + extra++))
            .toUTF8String(symbol);
        vocab[symbol] = byte;
    }
    const std::vector<std::pair<std::string, int>> markers = {
        {"<|im_start|>", 151644},     {"<|im_end|>", 151645},     {"<|endoftext|>", 151643},
        {"<|vision_start|>", 151652}, {"<|vision_end|>", 151653}, {"<|image_pad|>", 151655}};
    for (const auto& [name, id] : markers)
        added.push_back({{"id", id},
                         {"content", name},
                         {"single_word", false},
                         {"normalized", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"special", true}});
    return {{"model",
             {{"type", "BPE"},
              {"unk_token", nullptr},
              {"byte_fallback", false},
              {"ignore_merges", false},
              {"vocab", vocab},
              {"merges", nlohmann::json::array()}}},
            {"normalizer", {{"type", "NFC"}}},
            {"added_tokens", added},
            {"pre_tokenizer",
             {{"pretokenizers", nlohmann::json::array({{{"type", "Split"},
                                                        {"behavior", "Isolated"},
                                                        {"invert", false},
                                                        {"pattern", {{"Regex", "(?s).+"}}}},
                                                       {{"type", "ByteLevel"},
                                                        {"add_prefix_space", false},
                                                        {"use_regex", false}}})}}}};
}
struct Engine final : ITrtModule {
    explicit Engine(bool vision) : vision(vision) {}
    bool vision;
    int calls{};
    bool wrong_output{};
    std::vector<float> scratch;
    std::vector<int32_t> ids;
    size_t active{};
    float first_pixel{};
    TensorMap forward(const TensorMap& input) override {
        ++calls;
        if (vision) {
            const auto& p = input.at("pixel_values");
            check(p.shape == std::vector<int64_t>{256, 1176}, "packed patches");
            first_pixel = *static_cast<const float*>(p.data);
            scratch.assign(64 * 2, first_pixel);
            return {{"image_features", {scratch.data(), {1, 64, 2}, DType::kFloat32}}};
        }
        auto* t = static_cast<const int32_t*>(input.at("input_ids").data);
        ids.assign(t, t + 128);
        auto* mask = static_cast<const float*>(input.at("attention_mask").data);
        active = 0;
        while (active < 128 && mask[active] == 1)
            ++active;
        check(std::all_of(mask + active, mask + 128, [](float v) { return v == 0; }),
              "active tokens before padding");
        auto* ix = static_cast<const int32_t*>(input.at("image_indices").data);
        int visual = 0;
        for (std::size_t i = 0; i < active; i++)
            if (ids[i] == 151655)
                check(ix[i] == visual++, "visual row order");
        check(visual == 0 || visual == 64, "all visual placeholders");
        const float appearance = *static_cast<const float*>(input.at("image_features").data);
        scratch.assign(128 * 128, 0.0F);
        for (size_t i = 0; i < active; ++i)
            scratch[128 * i + (i + (appearance > 0 ? 1 : 0)) % 128] = 1.0F;
        return {
            {"embeddings",
             {scratch.data(), {1, 128, 128}, wrong_output ? DType::kFloat16 : DType::kFloat32}}};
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
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& n) const override {
        return vision ? n == "pixel_values"
                      : n == "input_ids" || n == "image_indices" || n == "attention_mask" ||
                            n == "image_features";
    }
    bool has_output(const std::string& n) const override {
        return vision ? n == "image_features" : n == "embeddings";
    }
    DType tensor_dtype(const std::string& n) const override {
        return n == "input_ids" || n == "image_indices" ? DType::kInt32 : DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& n) const override {
        if (n == "input_ids" || n == "image_indices" || n == "attention_mask")
            return {1, 128};
        if (n == "pixel_values")
            return {256, 1176};
        if (n == "embeddings")
            return {1, 128, 128};
        return vision ? std::vector<int64_t>{1, 64, 2} : std::vector<int64_t>{64, 2};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {2};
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
template <class E, class F>
void rejects(F f) {
    try {
        f();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("invalid request unexpectedly succeeded");
}
void exercise() {
    auto v = std::make_unique<Engine>(true), t = std::make_unique<Engine>(false);
    auto* vision = v.get();
    auto* text = t.get();
    Config c;
    c.hidden_size = 2;
    c.mean = {0, 0, 0};
    c.standard_deviation = {1, 1, 1};
    Tokenizer tokenizer(tokenizer_fixture());
    const auto query_ids = tokenizer.encode_query("AB");
    const auto doc_ids = tokenizer.encode_document();
    Pipeline model(std::move(v), std::move(t), std::move(tokenizer), std::move(c));
    const auto tasks = model.task_bindings();
    check(tasks.size() == 2, "expected both retrieval Tasks");
    using Query = internal::ITextToTokenFeatures;
    using Document = internal::IImageToRetrievalVectors;
    check(tasks[0].key.id == Document::kTask && tasks[1].key.id == Query::kTask,
          "primary document and query capabilities");
    auto& document = *static_cast<Document*>(tasks[0].implementation);
    auto& query = *static_cast<Query*>(tasks[1].implementation);
    const auto q = query.run({std::string_view{"AB"}}, {});
    check(q.features.rows == query_ids.size() && q.features.columns == 128 &&
              q.tokens.size() == query_ids.size(),
          "complete query matrix");
    for (size_t i = 0; i < query_ids.size(); ++i) {
        check(q.tokens[i].token_id == query_ids[i] && q.tokens[i].token_index == i,
              "query positions and IDs");
        check(q.tokens[i].input_index == (i >= 7 && i < 9 ? 0 : -1),
              "inserted framing and active query");
        check(q.features.values[i * 128 + i] == 1, "every row preserved");
    }
    const auto prepared = query.run({Span<const int32_t>{query_ids.data(), query_ids.size()}}, {});
    check(prepared.features.values == q.features.values &&
              std::all_of(prepared.tokens.begin(), prepared.tokens.end(),
                          [](const auto& x) { return x.input_index == 0; }),
          "caller-provided token input is not re-framed");
    std::vector<uint8_t> rgb(224 * 224 * 3, 128);
    const internal::ImageView image{rgb.data(), rgb.size(), 224,
                                    224,        3,          internal::ImageFormat::UInt8};
    const auto d = document.run({image}, {});
    check(d.rows == doc_ids.size() && d.rows > 64 && d.columns == 128 &&
              d.values.size() == d.rows * d.columns,
          "all source document rows");
    for (size_t i = 0; i < d.rows; ++i)
        check(d.values[i * 128 + (i + 1) % 128] == 1, "retains text and visual document rows");
    check(std::abs(vision->first_pixel - 128.F / 255.F) < 1e-6F,
          "unsigned input reaches native processor");
    std::vector<float> f(rgb.size(), 128.0F / 255.F);
    internal::ImageView normalized{f.data(), f.size() * sizeof(float),      224, 224,
                                   3,        internal::ImageFormat::Float32};
    check(document.run({normalized}, {}).values == d.values,
          "byte and normalized float inputs agree");
    const int calls = vision->calls + text->calls;
    auto shape = image;
    shape.height = 1;
    rejects<std::invalid_argument>([&] { (void)document.run({shape}, {}); });
    auto short_view = normalized;
    --short_view.byte_size;
    rejects<std::invalid_argument>([&] { (void)document.run({short_view}, {}); });
    f[0] = std::numeric_limits<float>::infinity();
    rejects<std::invalid_argument>([&] { (void)document.run({normalized}, {}); });
    const int32_t marker = 151655, bad = 151936;
    alignas(int32_t) unsigned char unaligned[sizeof(int32_t) + 1]{};
    for (auto ids : {Span<const int32_t>{&marker, 1},
                     {&bad, 1},
                     {nullptr, 1},
                     {reinterpret_cast<const int32_t*>(unaligned + 1), 1},
                     {&bad, 129}})
        rejects<std::invalid_argument>([&] { (void)query.run({ids}, {}); });
    const internal::ConfigEntry extra{"pool", true};
    rejects<internal::ConfigError>([&] { (void)query.run({std::string_view{"AB"}}, {&extra, 1}); });
    check(calls == vision->calls + text->calls, "invalid inputs must not reach engines");
    text->wrong_output = true;
    rejects<std::runtime_error>([&] { (void)query.run({std::string_view{"AB"}}, {}); });
    text->wrong_output = false;
    check(query.run({std::string_view{"AB"}}, {}).features.values == q.features.values,
          "same-model recovery");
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

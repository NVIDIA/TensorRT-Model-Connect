/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ernie/runtime/pipeline.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc;
using namespace trtmc::ernie;

void require(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template <class Fn>
void require_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(msg);
}

class FakeModule final : public ITrtModule {
  public:
    std::int32_t hidden{4};
    std::int32_t max_seq{16};
    bool dynamic_input{true};
    bool emit_nan{false};
    bool bad_pooler_shape{false};
    std::vector<std::int32_t> last_ids;

    TensorMap forward(const TensorMap& inputs) override {
        const auto it = inputs.find("input_ids");
        if (it == inputs.end() || it->second.dtype != DType::kInt32 || it->second.shape.size() != 1)
            throw std::runtime_error("unexpected input_ids");
        const auto len = static_cast<std::size_t>(it->second.shape[0]);
        const auto* ptr = static_cast<const std::int32_t*>(it->second.data);
        last_ids.assign(ptr, ptr + len);

        hidden_buf_.assign(len * static_cast<std::size_t>(hidden), 0.0f);
        for (std::size_t r = 0; r < len; ++r) {
            for (std::size_t c = 0; c < static_cast<std::size_t>(hidden); ++c) {
                hidden_buf_[r * static_cast<std::size_t>(hidden) + c] =
                    static_cast<float>(last_ids[r]) + 0.25f * static_cast<float>(c);
            }
        }
        pool_buf_.assign(static_cast<std::size_t>(hidden), 0.0f);
        for (std::size_t c = 0; c < static_cast<std::size_t>(hidden); ++c)
            pool_buf_[c] = std::tanh(hidden_buf_[c] * 0.1f);
        if (emit_nan)
            hidden_buf_[0] = std::numeric_limits<float>::quiet_NaN();

        TensorMap out;
        out.emplace(
            "last_hidden_state",
            Tensor{hidden_buf_.data(), {static_cast<std::int64_t>(len), hidden}, DType::kFloat32});
        out.emplace(
            "pooler_output",
            Tensor{pool_buf_.data(), {1, bad_pooler_shape ? hidden + 1 : hidden}, DType::kFloat32});
        return out;
    }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }

    std::vector<TensorInfo> input_info() const override {
        return {{"input_ids", {-1}, DType::kInt32}};
    }
    std::vector<TensorInfo> output_info() const override {
        return {{"last_hidden_state", {-1, hidden}, DType::kFloat32},
                {"pooler_output", {1, bad_pooler_shape ? hidden + 1 : hidden}, DType::kFloat32}};
    }
    bool has_input(const std::string& name) const override { return name == "input_ids"; }
    bool has_output(const std::string& name) const override {
        return name == "last_hidden_state" || name == "pooler_output";
    }
    DType tensor_dtype(const std::string& name) const override {
        return name == "input_ids" ? DType::kInt32 : DType::kFloat32;
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (name == "input_ids")
            return {-1};
        if (name == "last_hidden_state")
            return {-1, hidden};
        return {1, bad_pooler_shape ? hidden + 1 : hidden};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  ProfileShapeSelector sel) const override {
        if (sel == ProfileShapeSelector::kMin)
            return {1};
        return {max_seq};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return dynamic_input; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::vector<float> hidden_buf_;
    std::vector<float> pool_buf_;
};

std::shared_ptr<const WordPieceTokenizer> make_tokenizer() {
    const nlohmann::json j = {
        {"version", "1.0"},
        {"added_tokens",
         {{{"id", 0},
           {"content", "[PAD]"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", false},
           {"special", true}},
          {{"id", 1},
           {"content", "[CLS]"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", false},
           {"special", true}},
          {{"id", 2},
           {"content", "[SEP]"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", false},
           {"special", true}},
          {{"id", 15},
           {"content", "[UNK]"},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", false},
           {"special", true}}}},
        {"normalizer",
         {{"type", "BertNormalizer"},
          {"clean_text", true},
          {"handle_chinese_chars", true},
          {"strip_accents", nullptr},
          {"lowercase", true}}},
        {"pre_tokenizer", {{"type", "BertPreTokenizer"}}},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single",
           {{{"SpecialToken", {{"id", "[CLS]"}, {"type_id", 0}}}},
            {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
            {{"SpecialToken", {{"id", "[SEP]"}, {"type_id", 0}}}}}},
          {"special_tokens",
           {{"[CLS]", {{"id", "[CLS]"}, {"ids", {1}}, {"tokens", {"[CLS]"}}}},
            {"[SEP]", {{"id", "[SEP]"}, {"ids", {2}}, {"tokens", {"[SEP]"}}}}}}}},
        {"model",
         {{"type", "WordPiece"},
          {"unk_token", "[UNK]"},
          {"continuing_subword_prefix", "##"},
          {"max_input_chars_per_word", 100},
          {"vocab",
           {{"[PAD]", 0}, {"[CLS]", 1}, {"[SEP]", 2}, {"你", 4}, {"好", 6}, {"[UNK]", 15}}}}},
    };
    const auto text = j.dump();
    return WordPieceTokenizer::load(text.data(), text.size(), 16);
}

RuntimeSettings make_settings() {
    RuntimeSettings s;
    s.primary_task = "text_to_embedding";
    s.hidden_size = 4;
    s.vocab_size = 16;
    s.max_sequence_length = 16;
    s.cls_token_id = 1;
    s.sep_token_id = 2;
    s.pad_token_id = 0;
    return s;
}

void test_tasks_and_contract() {
    auto mod = std::make_unique<FakeModule>();
    auto* raw_mod = mod.get();
    EncoderPipeline pipe(std::move(mod), make_tokenizer(), make_settings());

    require(std::string(pipe.task()) == "text_to_embedding", "primary task mismatch");
    const auto bindings = pipe.task_bindings();
    require(bindings.size() == 3, "must expose all three tasks");

    const auto emb =
        pipe.run(internal::TextToEmbeddingRequest{"你好", internal::EmbeddingRole::Default}, {});
    require(emb.pooling == "mean" && emb.normalization == "none", "embedding metadata mismatch");
    require(emb.values.size() == 4, "embedding dim mismatch");
    // ids = [1, 4, 6, 2], mean = 3.25 + 0.25*col
    for (std::size_t c = 0; c < 4; ++c) {
        const float expected = 3.25f + 0.25f * static_cast<float>(c);
        require(std::fabs(emb.values[c] - expected) < 1e-6f, "mean pool value mismatch");
    }

    const auto pooled =
        pipe.run(internal::TextToPooledFeaturesRequest{std::string_view("你好")}, {});
    require(pooled.pooling == "cls" && pooled.normalization == "none", "pooled metadata mismatch");
    require(pooled.values.size() == 4, "pooled dim mismatch");
    require(std::fabs(pooled.values[0] - std::tanh(0.1f)) < 1e-6f, "pooler_output mismatch");

    const auto toks = pipe.run(internal::TextToTokenFeaturesRequest{std::string_view("你好")}, {});
    require(toks.features.rows == 4 && toks.features.columns == 4, "token shape mismatch");
    require(toks.tokens.size() == 4, "token count mismatch");
    require(toks.tokens[0].input_index == -1 && toks.tokens[1].input_index == 0 &&
                toks.tokens[2].input_index == 0 && toks.tokens[3].input_index == -1,
            "framed token input_index mismatch");

    const std::vector<std::int32_t> raw_ids{1, 4, 6, 2};
    const auto raw_toks = pipe.run(internal::TextToTokenFeaturesRequest{Span<const std::int32_t>{
                                       raw_ids.data(), raw_ids.size()}},
                                   {});
    require(raw_toks.tokens[0].input_index == 0 && raw_toks.tokens[3].input_index == 0,
            "pretokenized input_index must be 0");

    // Reject unknown role, out-of-range ids, non-finite engine outputs, and non-empty config.
    require_throws(
        [&] {
            (void)pipe.run(
                internal::TextToEmbeddingRequest{"你好", static_cast<internal::EmbeddingRole>(99)},
                {});
        },
        "unknown embedding role must throw");

    const std::vector<std::int32_t> bad_id{1, 16, 2};
    require_throws(
        [&] {
            (void)pipe.run(internal::TextToTokenFeaturesRequest{Span<const std::int32_t>{
                               bad_id.data(), bad_id.size()}},
                           {});
        },
        "out-of-range token id must throw");

    raw_mod->emit_nan = true;
    require_throws(
        [&] {
            (void)pipe.run(internal::TextToPooledFeaturesRequest{std::string_view("你好")}, {});
        },
        "NaN output must throw");
}

void test_load_time_validation() {
    auto bad_mod = std::make_unique<FakeModule>();
    bad_mod->bad_pooler_shape = true;
    require_throws(
        [&] { (void)EncoderPipeline(std::move(bad_mod), make_tokenizer(), make_settings()); },
        "mismatched pooler_output shape must fail at load");

    auto bad_task = make_settings();
    bad_task.primary_task = "text_continuation";
    require_throws(
        [&] { (void)EncoderPipeline(std::make_unique<FakeModule>(), make_tokenizer(), bad_task); },
        "unsupported primary task must fail at load");
}

} // namespace

int main() {
    try {
        test_tasks_and_contract();
        test_load_time_validation();
    } catch (const std::exception& ex) {
        std::cerr << "test_ernie_pipeline failed: " << ex.what() << '\n';
        return 1;
    }
    std::cout << "test_ernie_pipeline passed\n";
    return 0;
}

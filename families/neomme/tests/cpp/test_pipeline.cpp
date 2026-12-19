/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/neomme/runtime/pipeline.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using nlohmann::json;
using trtmc::DType;
using trtmc::ITrtModule;
using trtmc::ProfileShapeSelector;
using trtmc::Tensor;
using trtmc::TensorInfo;
using trtmc::TensorMap;
using trtmc::neomme::NeoMMEPipeline;
using trtmc::neomme::NeoMMETokenizer;
using trtmc::neomme::RuntimeConfig;

void require_true(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template <class Fn>
void require_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error(msg);
}

void encode_utf8(char32_t cp, std::string& out) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

std::shared_ptr<NeoMMETokenizer> make_test_tokenizer(int& out_vocab_entries) {
    json vocab = json::object();
    vocab["<pad>"] = 0;
    vocab["<mask>"] = 1;
    vocab["<doc>"] = 2;
    vocab["<img>"] = 3;
    vocab["<row>"] = 4;

    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b)
        direct[static_cast<std::size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b)
        direct[static_cast<std::size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b)
        direct[static_cast<std::size_t>(b)] = true;
    char32_t extra = 0;
    int next_id = 5;
    for (int b = 0; b < 256; ++b) {
        const char32_t cp =
            direct[static_cast<std::size_t>(b)] ? static_cast<char32_t>(b) : (256U + extra++);
        std::string sym;
        encode_utf8(cp, sym);
        vocab[sym] = next_id++;
    }
    out_vocab_entries = next_id;

    auto added = json::array();
    const std::vector<std::pair<std::string, int>> specials{
        {"<pad>", 0}, {"<mask>", 1}, {"<doc>", 2}, {"<img>", 3}, {"<row>", 4}};
    for (const auto& [s, id] : specials) {
        added.push_back({{"id", id},
                         {"content", s},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
    }

    const json root{
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"added_tokens", added},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers", json::array({{{"type", "Digits"}, {"individual_digits", true}},
                                         {{"type", "ByteLevel"},
                                          {"add_prefix_space", false},
                                          {"trim_offsets", true},
                                          {"use_regex", false}}})}}},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}}}};
    const std::string s = root.dump();
    return std::make_shared<NeoMMETokenizer>(NeoMMETokenizer::from_json_bytes(s.data(), s.size()));
}

class MockEngine final : public ITrtModule {
  public:
    MockEngine(const RuntimeConfig& cfg, bool inject_nan = false)
        : cfg_(cfg), inject_nan_(inject_nan) {
        const auto max_seq = static_cast<std::int64_t>(cfg.max_sequence_length);
        const auto max_p = static_cast<std::int64_t>(cfg.max_patches);
        const auto p_dim = static_cast<std::int64_t>(cfg.patch_dim);

        auto add_in = [&](const std::string& name, DType dt, std::vector<std::int64_t> mn,
                          std::vector<std::int64_t> mx) {
            TensorInfo ti;
            ti.name = name;
            ti.dtype = dt;
            ti.shape = std::vector<std::int64_t>(mn.size(), -1);
            inputs_.push_back(ti);
            dtypes_[name] = dt;
            shapes_[name] = ti.shape;
            min_shapes_[name] = std::move(mn);
            max_shapes_[name] = std::move(mx);
        };
        add_in("input_ids", DType::kInt32, {1}, {max_seq});
        add_in("attention_mask", DType::kInt32, {1}, {max_seq});
        add_in("position_ids", DType::kInt32, {2, 1}, {2, max_seq});
        add_in("is_patch", DType::kInt32, {1}, {max_seq});
        add_in("patch_index", DType::kInt32, {1}, {max_seq});
        add_in("pixel_values", DType::kFloat32, {1, p_dim}, {max_p, p_dim});
        if (cfg.has_mlm_head)
            add_in("selected_positions", DType::kInt32, {1}, {max_seq});

        outputs_.push_back({"last_hidden_state", {max_seq, cfg.hidden_size}, DType::kFloat32});
        dtypes_["last_hidden_state"] = DType::kFloat32;
        shapes_["last_hidden_state"] = {max_seq, cfg.hidden_size};
        if (cfg.has_mlm_head) {
            outputs_.push_back({"logits", {max_seq, cfg.vocab_size}, DType::kFloat32});
            dtypes_["logits"] = DType::kFloat32;
            shapes_["logits"] = {max_seq, cfg.vocab_size};
        }
    }

    TensorMap forward(const TensorMap& inputs) override {
        const auto seq_len = inputs.at("input_ids").shape[0];
        const auto* ids = static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        const auto* pos = static_cast<const std::int32_t*>(inputs.at("position_ids").data);
        const auto* patches = static_cast<const std::int32_t*>(inputs.at("is_patch").data);
        last_ids.assign(ids, ids + seq_len);
        last_pos.assign(pos, pos + 2 * seq_len);
        last_is_patch.assign(patches, patches + seq_len);

        hidden_buf_.assign(static_cast<std::size_t>(seq_len * cfg_.hidden_size), 0.25F);
        for (std::int64_t r = 0; r < seq_len; ++r) {
            hidden_buf_[static_cast<std::size_t>(r * cfg_.hidden_size)] =
                static_cast<float>(ids[r]);
        }
        if (inject_nan_)
            hidden_buf_[0] = std::numeric_limits<float>::quiet_NaN();

        TensorMap out;
        out.emplace("last_hidden_state",
                    Tensor{hidden_buf_.data(), {seq_len, cfg_.hidden_size}, DType::kFloat32});
        if (cfg_.has_mlm_head) {
            const auto sel_len = inputs.at("selected_positions").shape[0];
            const auto* sel =
                static_cast<const std::int32_t*>(inputs.at("selected_positions").data);
            logits_buf_.assign(static_cast<std::size_t>(sel_len * cfg_.vocab_size), -1.0F);
            for (std::int64_t m = 0; m < sel_len; ++m) {
                logits_buf_[static_cast<std::size_t>(m * cfg_.vocab_size +
                                                     (sel[m] % cfg_.vocab_size))] = 10.0F;
            }
            out.emplace("logits",
                        Tensor{logits_buf_.data(), {sel_len, cfg_.vocab_size}, DType::kFloat32});
        }
        return out;
    }

    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return inputs_; }
    std::vector<TensorInfo> output_info() const override { return outputs_; }
    bool has_input(const std::string& name) const override {
        return min_shapes_.find(name) != min_shapes_.end();
    }
    bool has_output(const std::string& name) const override {
        for (const auto& o : outputs_)
            if (o.name == name)
                return true;
        return false;
    }
    DType tensor_dtype(const std::string& name) const override { return dtypes_.at(name); }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        return shapes_.at(name);
    }
    std::vector<std::int64_t> input_profile_shape(const std::string& name, std::int32_t,
                                                  ProfileShapeSelector sel) const override {
        return sel == ProfileShapeSelector::kMin ? min_shapes_.at(name) : max_shapes_.at(name);
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string& name) const override {
        return static_cast<std::int32_t>(min_shapes_.at(name).size());
    }
    bool input_is_dynamic(const std::string&) const override { return true; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    std::vector<std::int32_t> last_ids;
    std::vector<std::int32_t> last_pos;
    std::vector<std::int32_t> last_is_patch;

  private:
    RuntimeConfig cfg_;
    bool inject_nan_{false};
    std::vector<TensorInfo> inputs_;
    std::vector<TensorInfo> outputs_;
    std::unordered_map<std::string, DType> dtypes_;
    std::unordered_map<std::string, std::vector<std::int64_t>> shapes_;
    std::unordered_map<std::string, std::vector<std::int64_t>> min_shapes_;
    std::unordered_map<std::string, std::vector<std::int64_t>> max_shapes_;
    std::vector<float> hidden_buf_;
    std::vector<float> logits_buf_;
};

RuntimeConfig make_runtime_cfg(int vocab_entries, bool has_mlm = true) {
    RuntimeConfig cfg;
    cfg.precision = "bf16";
    cfg.has_mlm_head = has_mlm;
    cfg.vocab_size = 512;
    cfg.vocab_entries = vocab_entries;
    cfg.vocabulary_id = "neomme-test";
    cfg.hidden_size = 16;
    cfg.patch_size = 4;
    cfg.patch_dim = 48;
    cfg.max_position_embeddings = 128;
    cfg.max_sequence_length = 64;
    cfg.max_patches = 61;
    cfg.pad_token_id = 0;
    cfg.mask_token_id = 1;
    cfg.document_token_id = 2;
    cfg.image_token_id = 3;
    cfg.row_token_id = 4;
    cfg.preprocess.patch_size = 4;
    return cfg;
}

} // namespace

int main() {
    try {
        int vocab_entries = 0;
        const auto tok = make_test_tokenizer(vocab_entries);
        const auto cfg = make_runtime_cfg(vocab_entries, true);

        auto mock_uptr = std::make_unique<MockEngine>(cfg);
        auto* mock = mock_uptr.get();
        NeoMMEPipeline pipe(std::move(mock_uptr), tok, cfg, "image_to_token_features");
        require_true(pipe.task_bindings().size() == 3U, "expected 3 task bindings with MLM head");

        // 1. ImageToTokenFeatures on 5x6 RGB image with patch_size=4 -> grid 2x2 -> L = 2 + 2*(2+1)
        // = 8.
        const std::vector<float> pixels(5U * 6U * 3U, 0.5F);
        trtmc::internal::ImageView view{pixels.data(),
                                        pixels.size() * sizeof(float),
                                        5,
                                        6,
                                        3,
                                        trtmc::internal::ImageFormat::Float32};
        const auto img_res = pipe.run(trtmc::internal::ImageToTokenFeaturesRequest{view}, {});
        require_true(img_res.grid_rows == 2 && img_res.grid_columns == 2, "2x2 grid expected");
        require_true(img_res.features.rows == 8 && img_res.features.columns == 16,
                     "8x16 image features expected");
        // Verify exact token sequence [<doc>, <img>, <img>, <img>, <row>, <img>, <img>, <row>].
        const std::vector<std::int32_t> exp_ids{2, 3, 3, 3, 4, 3, 3, 4};
        const std::vector<std::int32_t> exp_patch{0, 0, 1, 1, 0, 1, 1, 0};
        const std::vector<std::int32_t> exp_pos{0, 1, 2, 2, 2, 3, 3, 3, 0, 1, 2, 3, 4, 2, 3, 4};
        require_true(mock->last_ids == exp_ids, "image token ID layout mismatch");
        require_true(mock->last_is_patch == exp_patch, "image placeholder mask mismatch");
        require_true(mock->last_pos == exp_pos, "2-axis image position_ids mismatch");

        // 2. TextToTokenFeatures (string + token_ids), including standalone <img> when no image is
        // supplied (matching NeoMMEModel's ordinary token-embedding path).
        const auto txt_res =
            pipe.run(trtmc::internal::TextToTokenFeaturesRequest{std::string_view("<doc>hi")}, {});
        require_true(txt_res.features.rows == 3 && txt_res.tokens[0].has_byte_offsets &&
                         txt_res.tokens[0].byte_end == 5 && txt_res.tokens[1].byte_begin == 5 &&
                         txt_res.tokens[2].byte_begin == 6,
                     "text_to_token_features result mismatch");
        const auto standalone_utf8 =
            pipe.run(trtmc::internal::TextToTokenFeaturesRequest{std::string_view("<img>")}, {});
        const std::vector<std::int32_t> standalone_ids{3};
        const auto standalone_span =
            pipe.run(trtmc::internal::TextToTokenFeaturesRequest{trtmc::Span<const std::int32_t>{
                         standalone_ids.data(), standalone_ids.size()}},
                     {});
        require_true(standalone_utf8.features.rows == 1 && standalone_span.features.rows == 1 &&
                         standalone_utf8.features.values == standalone_span.features.values,
                     "standalone <img> text embedding mismatch");

        // Swapped special token IDs in runtime.json must fail against tokenizer.json.
        auto swapped_cfg = cfg;
        std::swap(swapped_cfg.document_token_id, swapped_cfg.image_token_id);
        require_throws(
            [&] {
                NeoMMEPipeline bad_swap(std::make_unique<MockEngine>(swapped_cfg), tok, swapped_cfg,
                                        "image_to_token_features");
            },
            "swapped special token IDs must fail at load");

        // 3. MaskedTextToTokenScores selects only <mask> positions.
        const auto mlm_res = pipe.run(
            trtmc::internal::MaskedTextToTokenScoresRequest{std::string_view("<doc>a<mask>b")}, {});
        require_true(mlm_res.logits.rows == 1 && mlm_res.logits.columns == 512 &&
                         mlm_res.positions[0].token_index == 2 &&
                         mlm_res.vocabulary_id == "neomme-test",
                     "masked_text_to_token_scores selection mismatch");

        // 4. Encoder-only bundle (has_mlm_head=false) exposes only 2 bindings and rejects MLM
        // primary.
        const auto enc_only_cfg = make_runtime_cfg(vocab_entries, false);
        NeoMMEPipeline enc_only_pipe(std::make_unique<MockEngine>(enc_only_cfg), tok, enc_only_cfg,
                                     "text_to_token_features");
        require_true(enc_only_pipe.task_bindings().size() == 2U,
                     "encoder-only bundle must bind 2 tasks");
        require_throws(
            [&] {
                NeoMMEPipeline bad(std::make_unique<MockEngine>(enc_only_cfg), tok, enc_only_cfg,
                                   "masked_text_to_token_scores");
            },
            "encoder-only bundle must reject MLM primary task");

        // 5. Non-finite engine output rejection.
        NeoMMEPipeline nan_pipe(std::make_unique<MockEngine>(cfg, true), tok, cfg,
                                "text_to_token_features");
        require_throws(
            [&] {
                (void)nan_pipe.run(
                    trtmc::internal::TextToTokenFeaturesRequest{std::string_view("hi")}, {});
            },
            "NaN engine output must fail");

        // 6. runtime.json parser validates full schema and rejects float truncation of integers.
        const json valid_rt{
            {"schema_version", 1},
            {"precision", "bf16"},
            {"tensor_parallel_size", 1},
            {"has_mlm_head", true},
            {"vocab_size", 512},
            {"vocab_entries", vocab_entries},
            {"vocabulary_id", "neomme-test"},
            {"hidden_size", 16},
            {"num_attention_heads", 4},
            {"patch_size", 4},
            {"patch_dim", 48},
            {"max_position_embeddings", 128},
            {"max_sequence_length", 64},
            {"max_patches", 61},
            {"pad_token", "<pad>"},
            {"document_token", "<doc>"},
            {"image_token", "<img>"},
            {"mask_token", "<mask>"},
            {"row_token", "<row>"},
            {"pad_token_id", 0},
            {"mask_token_id", 1},
            {"document_token_id", 2},
            {"image_token_id", 3},
            {"row_token_id", 4},
            {"preprocess",
             {{"do_resize", true},
              {"do_rescale", true},
              {"do_normalize", true},
              {"patch_size", 4},
              {"resample", 2},
              {"rescale_factor", 1.0 / 255.0},
              {"image_mean", {0.5, 0.5, 0.5}},
              {"image_std", {0.5, 0.5, 0.5}},
              {"max_side", nullptr},
              {"min_pixels", nullptr},
              {"max_pixels", nullptr}}},
        };
        const std::string ok_rt_s = valid_rt.dump();
        const auto parsed_ok = trtmc::neomme::parse_runtime_config(ok_rt_s.data(), ok_rt_s.size());
        require_true(parsed_ok.hidden_size == 16, "valid runtime.json failed to parse");

        json float_ver_rt = valid_rt;
        float_ver_rt["schema_version"] = 1.5;
        const std::string bad_rt = float_ver_rt.dump();
        bool caught_int_msg = false;
        try {
            (void)trtmc::neomme::parse_runtime_config(bad_rt.data(), bad_rt.size());
        } catch (const std::exception& e) {
            caught_int_msg = std::string(e.what()).find("must be an integer") != std::string::npos;
        }
        require_true(caught_int_msg, "float schema_version did not fail integer-type check");

        json overflow_mean_rt = valid_rt;
        overflow_mean_rt["preprocess"]["image_mean"] = {1e300, 0.5, 0.5};
        const std::string bad_mean_s = overflow_mean_rt.dump();
        require_throws(
            [&] {
                (void)trtmc::neomme::parse_runtime_config(bad_mean_s.data(), bad_mean_s.size());
            },
            "float32-overflowing image_mean must fail");

        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roc_bert/runtime/pipeline.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using trtmc::DeviceTensorMap;
using trtmc::DType;
using trtmc::ITrtModule;
using trtmc::ProfileShapeSelector;
using trtmc::Span;
using trtmc::Tensor;
using trtmc::TensorInfo;
using trtmc::TensorMap;
using trtmc::roc_bert::RoCBertPipeline;
using trtmc::roc_bert::RoCBertTokenizer;
using trtmc::roc_bert::RuntimeSettings;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* label, const char* substr = nullptr) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception& ex) {
        threw = true;
        if (substr != nullptr && std::string(ex.what()).find(substr) == std::string::npos) {
            std::cerr << "FAIL (" << label << "): unexpected message: " << ex.what() << '\n';
            std::exit(1);
        }
    }
    check(threw, label);
}

class FakeRoCBertEngine final : public ITrtModule {
  public:
    FakeRoCBertEngine(std::int32_t max_len, std::int32_t hidden, std::int32_t vocab,
                      bool fixed_seq_output = false, bool* teardown_verified = nullptr)
        : max_len_(max_len), hidden_(hidden), vocab_(vocab), fixed_seq_output_(fixed_seq_output),
          teardown_verified_(teardown_verified) {}

    ~FakeRoCBertEngine() override {
        if (teardown_verified_ != nullptr && failing_ids_ptr_ != nullptr &&
            failing_aux_ptr_ != nullptr && failing_len_ > 0) {
            // Prove the failing request's own uploaded buffers remain readable until engine
            // teardown.
            *teardown_verified_ = (failing_ids_ptr_[0] == 2 && *failing_aux_ptr_ == 1);
        }
    }

    bool ok() const override { return ok_; }
    std::int32_t optimization_profile_count() const override { return profiles_; }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {
        ++sync_calls;
        if (become_unhealthy_on_sync_)
            ok_ = false;
        if (throw_on_sync_)
            throw std::runtime_error("simulated CUDA sync failure");
    }
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    void keep_alive(std::shared_ptr<void>) override {}

    std::vector<TensorInfo> input_info() const override {
        return {
            {"input_ids", {-1}, DType::kInt32, true},
            {"input_shape_ids", {-1}, DType::kInt32, true},
            {"input_pronunciation_ids", {-1}, DType::kInt32, true},
            {"attention_mask", {-1}, DType::kInt32, true},
            {"has_aux_ids", {1}, DType::kInt32, true},
        };
    }

    std::vector<TensorInfo> output_info() const override {
        return {
            {"prediction_logits", {max_len_, vocab_}, DType::kFloat32, false},
            {"last_hidden_state", {max_len_, hidden_}, DType::kFloat32, false},
            {"pooler_output", {1, hidden_}, DType::kFloat32, false},
        };
    }

    bool has_input(const std::string& name) const override {
        return name == "input_ids" || name == "input_shape_ids" ||
               name == "input_pronunciation_ids" || name == "attention_mask" ||
               name == "has_aux_ids";
    }

    bool has_output(const std::string& name) const override {
        return name == "prediction_logits" || name == "last_hidden_state" ||
               name == "pooler_output";
    }

    DType tensor_dtype(const std::string& name) const override {
        if (has_input(name))
            return DType::kInt32;
        return DType::kFloat32;
    }

    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (name == "has_aux_ids")
            return {1};
        if (has_input(name))
            return {-1};
        if (name == "prediction_logits")
            return {unresolved_output_rows_ ? -1 : max_len_, vocab_};
        if (name == "last_hidden_state")
            return {max_len_, hidden_};
        return {1, hidden_};
    }

    bool input_is_dynamic(const std::string& name) const override { return name != "has_aux_ids"; }
    std::int32_t input_rank(const std::string&) const override { return 1; }

    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  ProfileShapeSelector sel) const override {
        if (sel == ProfileShapeSelector::kMin)
            return {1};
        if (sel == ProfileShapeSelector::kMax)
            return {max_len_};
        return {4};
    }

    TensorMap forward(const TensorMap& inputs) override {
        ++forward_calls;
        const auto& ids_t = inputs.at("input_ids");
        const auto& shapes_t = inputs.at("input_shape_ids");
        const auto& prons_t = inputs.at("input_pronunciation_ids");
        const auto& mask_t = inputs.at("attention_mask");
        const auto& aux_t = inputs.at("has_aux_ids");
        const auto len = static_cast<std::size_t>(ids_t.shape.at(0));

        if (throw_on_forward_) {
            failing_ids_ptr_ = static_cast<const std::int32_t*>(ids_t.data);
            failing_aux_ptr_ = static_cast<const std::int32_t*>(aux_t.data);
            failing_len_ = len;
            throw std::runtime_error("simulated TensorRT enqueue failure");
        }

        const auto* ids = static_cast<const std::int32_t*>(ids_t.data);
        const auto* shapes = static_cast<const std::int32_t*>(shapes_t.data);
        const auto* prons = static_cast<const std::int32_t*>(prons_t.data);
        const auto* mask = static_cast<const std::int32_t*>(mask_t.data);
        last_ids.assign(ids, ids + len);
        last_shapes.assign(shapes, shapes + len);
        last_prons.assign(prons, prons + len);
        last_mask.assign(mask, mask + len);
        last_has_aux_ptr = static_cast<const std::int32_t*>(aux_t.data);
        last_has_aux = *last_has_aux_ptr;

        const std::size_t out_rows = fixed_seq_output_ ? static_cast<std::size_t>(max_len_) : len;
        logits_buf_.resize(out_rows * static_cast<std::size_t>(vocab_), 0.0f);
        hidden_buf_.resize(out_rows * static_cast<std::size_t>(hidden_), 0.0f);
        pool_buf_.resize(static_cast<std::size_t>(hidden_), 0.0f);

        for (std::size_t r = 0; r < out_rows; ++r) {
            const std::size_t src_r = r < len ? r : 0;
            for (std::int32_t c = 0; c < vocab_; ++c) {
                logits_buf_[r * static_cast<std::size_t>(vocab_) + static_cast<std::size_t>(c)] =
                    static_cast<float>(src_r * 100 + static_cast<std::size_t>(c) +
                                       static_cast<std::size_t>(shapes[src_r] + prons[src_r]));
            }
            for (std::int32_t c = 0; c < hidden_; ++c) {
                hidden_buf_[r * static_cast<std::size_t>(hidden_) + static_cast<std::size_t>(c)] =
                    static_cast<float>(ids[src_r] * 10 + c);
            }
        }
        for (std::int32_t c = 0; c < hidden_; ++c)
            pool_buf_[static_cast<std::size_t>(c)] = 0.25f * static_cast<float>(c + 1);

        if (inject_nan_)
            logits_buf_[0] = std::numeric_limits<float>::quiet_NaN();

        const auto out_r64 = static_cast<std::int64_t>(out_rows);
        return {
            {"prediction_logits", Tensor{logits_buf_.data(), {out_r64, vocab_}, DType::kFloat32}},
            {"last_hidden_state", Tensor{hidden_buf_.data(), {out_r64, hidden_}, DType::kFloat32}},
            {"pooler_output",
             Tensor{pool_buf_.data(), {zero_row_pooler_ ? 0 : 1, hidden_}, DType::kFloat32}},
        };
    }

    bool ok_{true};
    std::int32_t profiles_{1};
    bool inject_nan_{false};
    bool unresolved_output_rows_{false};
    bool zero_row_pooler_{false};
    bool throw_on_forward_{false};
    bool throw_on_sync_{false};
    bool become_unhealthy_on_sync_{false};
    int forward_calls{0};
    int sync_calls{0};
    std::vector<std::int32_t> last_ids;
    std::vector<std::int32_t> last_shapes;
    std::vector<std::int32_t> last_prons;
    std::vector<std::int32_t> last_mask;
    std::int32_t last_has_aux{-1};
    const std::int32_t* last_has_aux_ptr{nullptr};

  private:
    std::int32_t max_len_;
    std::int32_t hidden_;
    std::int32_t vocab_;
    bool fixed_seq_output_;
    bool* teardown_verified_{nullptr};
    const std::int32_t* failing_ids_ptr_{nullptr};
    const std::int32_t* failing_aux_ptr_{nullptr};
    std::size_t failing_len_{0};
    std::vector<float> logits_buf_;
    std::vector<float> hidden_buf_;
    std::vector<float> pool_buf_;
};

std::shared_ptr<const RoCBertTokenizer> make_tokenizer() {
    const nlohmann::json j = {
        {"version", 1},
        {"vocab", {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "ba", "fa"}},
        {"word_shape", {{"[PAD]", 0}, {"[UNK]", 2}, {"[MASK]", 1}, {"ba", 3}, {"fa", 4}}},
        {"word_pronunciation", {{"[PAD]", 0}, {"[UNK]", 2}, {"[MASK]", 1}, {"ba", 5}, {"fa", 6}}},
        {"do_basic_tokenize", true},
        {"do_lower_case", true},
        {"tokenize_chinese_chars", true},
        {"strip_accents", nullptr},
        {"special_tokens", {"[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]"}},
        {"never_split", nlohmann::json::array()},
        {"pad_token_id", 0},
        {"unk_token_id", 1},
        {"cls_token_id", 2},
        {"sep_token_id", 3},
        {"mask_token_id", 4},
        {"shape_unk_id", 2},
        {"pronunciation_unk_id", 2},
        {"shape_vocab_size", 8},
        {"pronunciation_vocab_size", 8},
    };
    const auto s = j.dump();
    return RoCBertTokenizer::load(s.data(), s.size(), 7, 8, 8);
}

RuntimeSettings make_settings() {
    RuntimeSettings s;
    s.primary_task = "masked_text_to_token_scores";
    s.vocabulary_id = "roc_bert";
    s.hidden_size = 4;
    s.vocab_size = 7;
    s.shape_vocab_size = 8;
    s.pronunciation_vocab_size = 8;
    s.max_sequence_length = 8;
    s.pad_token_id = 0;
    s.unk_token_id = 1;
    s.cls_token_id = 2;
    s.sep_token_id = 3;
    s.mask_token_id = 4;
    s.shape_unk_id = 2;
    s.pronunciation_unk_id = 2;
    return s;
}

} // namespace

int main() {
    auto tok = make_tokenizer();
    auto settings = make_settings();

    // Fixed-length output engine [max_sequence_length, width] fails 1-token constructor preflight.
    auto fixed_out_engine = std::make_unique<FakeRoCBertEngine>(8, 4, 7, true);
    expect_throws([&] { RoCBertPipeline bad(std::move(fixed_out_engine), tok, settings); },
                  "fixed output shape rejected by constructor preflight", "invalid");

    bool teardown_ok = false;
    {
        auto raw_engine = std::make_unique<FakeRoCBertEngine>(8, 4, 7, false, &teardown_ok);
        auto* engine_ptr = raw_engine.get();
        RoCBertPipeline pipeline(std::move(raw_engine), tok, settings);

        check(std::string(pipeline.task()) == "masked_text_to_token_scores", "primary task");
        check(pipeline.task_bindings().size() == 3, "three task bindings");

        const auto mlm = pipeline.run(
            trtmc::internal::MaskedTextToTokenScoresRequest{std::string_view("ba [MASK] fa")}, {});
        check(mlm.logits.rows == 1 && mlm.logits.columns == 7, "single mask shape");
        check(mlm.positions.size() == 1 && mlm.positions[0].token_index == 2 &&
                  mlm.positions[0].token_id == 4 && mlm.positions[0].input_index == 0,
              "mask position metadata");
        check(engine_ptr->last_shapes == std::vector<std::int32_t>{2, 3, 1, 4, 2},
              "text shape ids");
        check(engine_ptr->last_prons == std::vector<std::int32_t>{2, 5, 1, 6, 2}, "text pron ids");
        check(engine_ptr->last_mask == std::vector<std::int32_t>(5, 1), "text attention_mask");
        check(engine_ptr->last_has_aux == 1, "text has_aux=1");

        const std::vector<std::int32_t> padded_unmasked{2, 5, 6, 3, 0, 0};
        const auto pretok_unmasked =
            pipeline.run(trtmc::internal::MaskedTextToTokenScoresRequest{Span<const std::int32_t>(
                             padded_unmasked.data(), padded_unmasked.size())},
                         {});
        check(pretok_unmasked.logits.rows == 4 && pretok_unmasked.positions.size() == 4,
              "unmasked padded caller ids exclude pad rows");
        check(engine_ptr->last_shapes == std::vector<std::int32_t>(6, 0), "caller zero shapes");
        check(engine_ptr->last_prons == std::vector<std::int32_t>(6, 0), "caller zero prons");
        check(engine_ptr->last_mask == std::vector<std::int32_t>{1, 1, 1, 1, 0, 0},
              "caller pad mask");
        check(engine_ptr->last_has_aux == 0, "caller has_aux=0");

        const auto tok_padded =
            pipeline.run(trtmc::internal::TextToTokenFeaturesRequest{Span<const std::int32_t>(
                             padded_unmasked.data(), padded_unmasked.size())},
                         {});
        check(tok_padded.tokens.size() == 6 && tok_padded.tokens[3].input_index == 0 &&
                  tok_padded.tokens[4].input_index == -2 && tok_padded.tokens[5].input_index == -2,
              "padding input_index=-2 in TextToTokenFeatures");

        const std::vector<std::int32_t> only_pad{0, 0, 0};
        expect_throws(
            [&] {
                (void)pipeline.run(
                    trtmc::internal::MaskedTextToTokenScoresRequest{
                        Span<const std::int32_t>(only_pad.data(), only_pad.size())},
                    {});
            },
            "all-padding caller ids rejected", "non-padding");

        const auto pooled = pipeline.run(
            trtmc::internal::TextToPooledFeaturesRequest{std::string_view("ba fa")}, {});
        check(pooled.pooling == "cls" && pooled.normalization == "none" &&
                  pooled.values.size() == 4,
              "pooled features");

        // Unicode 15.0 reference contract through text_to_token_features: U+2FFC yields 2 rows
        // ([CLS], [SEP]), whereas U+2FFB yields 3 rows ([CLS], [UNK], [SEP]).
        const auto tok_u151 = pipeline.run(
            trtmc::internal::TextToTokenFeaturesRequest{std::string_view("\xE2\xBF\xBC")}, {});
        check(tok_u151.tokens.size() == 2, "text_to_token_features drops U+2FFC to 2 rows");
        const auto tok_u30 = pipeline.run(
            trtmc::internal::TextToTokenFeaturesRequest{std::string_view("\xE2\xBF\xBB")}, {});
        check(tok_u30.tokens.size() == 3, "text_to_token_features keeps U+2FFB as 3 rows");

        engine_ptr->inject_nan_ = true;
        expect_throws(
            [&] {
                (void)pipeline.run(
                    trtmc::internal::TextToPooledFeaturesRequest{std::string_view("ba")}, {});
            },
            "non-finite engine output", "non-finite prediction_logits");
        engine_ptr->inject_nan_ = false;

        // Drained submission error (forward throws, sync succeeds, engine remains ok) surfaces the
        // original error while keeping the pipeline usable for subsequent requests.
        engine_ptr->throw_on_forward_ = true;
        engine_ptr->throw_on_sync_ = false;
        expect_throws(
            [&] {
                (void)pipeline.run(
                    trtmc::internal::TextToPooledFeaturesRequest{std::string_view("ba")}, {});
            },
            "drained submission failure", "simulated TensorRT enqueue failure");
        check(engine_ptr->sync_calls == 1, "sync called on drained submission failure");
        engine_ptr->throw_on_forward_ = false;
        const auto recovered = pipeline.run(
            trtmc::internal::TextToPooledFeaturesRequest{std::string_view("ba fa")}, {});
        check(recovered.values.size() == 4,
              "pipeline remains usable after drained submission error");

        // Submission failure where sync() succeeds without throwing, but the backend reports
        // !engine_->ok(): pipeline latches failed_ and rejects retries before forward().
        {
            auto unhealthy_engine = std::make_unique<FakeRoCBertEngine>(8, 4, settings.vocab_size);
            auto* u_ptr = unhealthy_engine.get();
            RoCBertPipeline u_pipeline(std::move(unhealthy_engine), tok, settings);
            u_ptr->throw_on_forward_ = true;
            u_ptr->become_unhealthy_on_sync_ = true;
            expect_throws(
                [&] {
                    (void)u_pipeline.run(
                        trtmc::internal::TextToPooledFeaturesRequest{std::string_view("ba")}, {});
                },
                "forward failure with unhealthy post-sync engine",
                "simulated TensorRT enqueue failure");
            const int calls_before_retry = u_ptr->forward_calls;
            u_ptr->throw_on_forward_ = false;
            expect_throws(
                [&] {
                    (void)u_pipeline.run(
                        trtmc::internal::TextToPooledFeaturesRequest{std::string_view("ba")}, {});
                },
                "latched after !engine_->ok() post-sync", "unavailable");
            check(u_ptr->forward_calls == calls_before_retry,
                  "retry rejected before reaching forward()");
        }
        {
            auto unresolved_engine = std::make_unique<FakeRoCBertEngine>(8, 4, settings.vocab_size);
            unresolved_engine->unresolved_output_rows_ = true;
            expect_throws(
                [&] { (void)RoCBertPipeline(std::move(unresolved_engine), tok, settings); },
                "reject unresolved -1 max-profile output rows", "max-profile shape disagrees");
        }
        {
            auto zero_pool_engine = std::make_unique<FakeRoCBertEngine>(8, 4, settings.vocab_size);
            zero_pool_engine->zero_row_pooler_ = true;
            expect_throws(
                [&] { (void)RoCBertPipeline(std::move(zero_pool_engine), tok, settings); },
                "reject zero-row pooler output despite clamped allocation shape",
                "invalid pooler_output");
        }

        // Double failure (forward throws AND sync throws) retains the failing request's own
        // buffers until engine teardown, and a rejected raw token-ID retry (has_aux_ids=0) cannot
        // overwrite active_has_aux_ (still 1 at teardown).
        engine_ptr->throw_on_forward_ = true;
        engine_ptr->throw_on_sync_ = true;
        expect_throws(
            [&] {
                (void)pipeline.run(
                    trtmc::internal::TextToPooledFeaturesRequest{std::string_view("ba")}, {});
            },
            "double failure", "simulated TensorRT enqueue failure");
        check(engine_ptr->sync_calls == 2, "sync called on double failure");
        engine_ptr->throw_on_forward_ = false;
        engine_ptr->throw_on_sync_ = false;
        const std::vector<std::int32_t> retry_raw_ids{2, 5, 3};
        expect_throws(
            [&] {
                (void)pipeline.run(
                    trtmc::internal::TextToPooledFeaturesRequest{
                        Span<const std::int32_t>(retry_raw_ids.data(), retry_raw_ids.size())},
                    {});
            },
            "pipeline latched after unsynchronized failure", "unavailable");
    }
    check(teardown_ok, "failing request buffers and active_has_aux_==1 outlived engine destructor");

    return 0;
}

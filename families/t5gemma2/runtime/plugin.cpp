/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/t5gemma2/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::t5gemma2 {
namespace {
std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || !found->length)
        throw std::runtime_error(std::string("T5Gemma 2 bundle lacks ") + name);
    return reader.read_section(name);
}
Tensor tensor(void* data, std::initializer_list<int64_t> shape, DType dtype) {
    Tensor result;
    result.data = data;
    result.shape = shape;
    result.dtype = dtype;
    return result;
}
std::vector<float> output(const TensorMap& outputs, const char* name, std::size_t count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error(std::string("Invalid T5Gemma 2 output ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + count);
    for (auto value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite T5Gemma 2 output");
    return result;
}

class RequestGuard {
  public:
    explicit RequestGuard(std::atomic_flag& active) : active_(active) {
        if (active_.test_and_set(std::memory_order_acquire))
            throw std::invalid_argument("T5Gemma 2 does not support overlapping requests");
    }
    ~RequestGuard() { active_.clear(std::memory_order_release); }
    RequestGuard(const RequestGuard&) = delete;
    RequestGuard& operator=(const RequestGuard&) = delete;

  private:
    std::atomic_flag& active_;
};

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> tokenizer, nlohmann::json cfg)
        : encoder_(std::move(encoder)), decoder_(std::move(decoder)),
          tokenizer_(std::move(tokenizer)), cfg_(std::move(cfg)),
          fields_{{"max_new_tokens", internal::ConfigKind::I64,
                   internal::ConfigValue{
                       std::min<int64_t>(16, cfg_.at("sequence_length").get<int64_t>() - 1)},
                   "Maximum decoder tokens, independent of encoder input length"},
                  {"do_sample", internal::ConfigKind::Bool, internal::ConfigValue{false},
                   "Greedy decoding only"}} {}
    const char* task() const noexcept override { return "text_continuation"; }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {
            internal::bind<internal::ITextContinuation>(*this, {fields_.data(), fields_.size()})};
    }
    internal::TextResult run(const internal::TextContinuationRequest& request,
                             internal::ConfigView config) override {
        const RequestGuard request_guard(active_);
        const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
        internal::validate_config(fields, config);
        const auto max_new = *internal::config_get<int64_t>(config, fields, "max_new_tokens");
        const int32_t length = cfg_.at("sequence_length"), width = cfg_.at("hidden_size");
        const int32_t vocab = cfg_.at("vocab_size"), pad = cfg_.at("pad_id"),
                      eos = cfg_.at("eos_id");
        if (*internal::config_get<bool>(config, fields, "do_sample") || max_new <= 0 ||
            max_new >= length)
            throw std::invalid_argument(
                "T5Gemma 2 requires greedy generation within the built decoder profile");
        std::vector<int32_t> tokens;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
            if (text->size() > 65536)
                throw std::invalid_argument(
                    "T5Gemma 2 prompt exceeds the 65536-byte preprocessing limit");
            tokens = tokenizer_->encode(std::string(*text));
        } else {
            const auto ids = std::get<Span<const int32_t>>(request.prefix);
            if (ids.empty() || ids.size() > static_cast<std::size_t>(length))
                throw std::invalid_argument("T5Gemma 2 encoder input exceeds its built profile");
            tokens.assign(ids.begin(), ids.end());
        }
        if (tokens.empty() || tokens.size() > static_cast<std::size_t>(length))
            throw std::invalid_argument("T5Gemma 2 encoder input exceeds its built profile");
        for (auto id : tokens)
            if (id < 0 || id >= vocab || (id >= 255999 && id <= 256001))
                throw std::invalid_argument("T5Gemma 2 accepts text tokens only");
        std::vector<int32_t> ids(length, pad), valid(length, 0);
        std::copy(tokens.begin(), tokens.end(), ids.begin());
        std::fill_n(valid.begin(), tokens.size(), 1);
        auto memory = output(
            encoder_->forward({{"input_ids", tensor(ids.data(), {length}, DType::kInt32)},
                               {"attention_mask", tensor(valid.data(), {length}, DType::kInt32)}}),
            "encoder_hidden", static_cast<std::size_t>(length) * width);
        std::vector<int32_t> decoder_ids(length, pad), decoder_valid(length, 0);
        decoder_ids[0] = cfg_.at("bos_id");
        decoder_valid[0] = 1;
        internal::TextResult result;
        for (int32_t step = 0; step < max_new; ++step) {
            auto logits = output(
                decoder_->forward(
                    {{"input_ids", tensor(decoder_ids.data(), {length}, DType::kInt32)},
                     {"attention_mask", tensor(decoder_valid.data(), {length}, DType::kInt32)},
                     {"encoder_hidden", tensor(memory.data(), {length, width}, DType::kFloat32)},
                     {"encoder_mask", tensor(valid.data(), {length}, DType::kInt32)},
                     {"last_index", tensor(&step, {1}, DType::kInt32)}}),
                "logits", vocab);
            const auto next = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                   logits.begin());
            result.token_ids.push_back(next);
            if (next == eos)
                break;
            decoder_ids[step + 1] = next;
            decoder_valid[step + 1] = 1;
        }
        result.text = tokenizer_->decode(result.token_ids);
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    nlohmann::json cfg_;
    std::vector<internal::ConfigField> fields_;
    std::atomic_flag active_ = ATOMIC_FLAG_INIT;
};
} // namespace
} // namespace trtmc::t5gemma2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("t5gemma2 does not support --kv-cache-size");
    if (context.reader.info().task != "text_continuation")
        throw std::invalid_argument(
            "T5Gemma 2 uses fixed profiles for encoder-decoder text generation");
    const auto raw = t5gemma2::section(context.reader, "runtime.json");
    const auto cfg = nlohmann::json::parse(raw.begin(), raw.end());
    const int64_t length = cfg.at("sequence_length"), width = cfg.at("hidden_size"),
                  vocab = cfg.at("vocab_size");
    if (length < 2 || length > 512 || width <= 0 || width > 65536 || vocab <= 0 || vocab > 1000000)
        throw std::runtime_error("Invalid T5Gemma 2 runtime profile");
    for (const auto* key : {"bos_id", "eos_id", "pad_id"}) {
        const int64_t id = cfg.at(key);
        if (id < 0 || id >= vocab)
            throw std::runtime_error("Invalid T5Gemma 2 special token");
    }
    const auto encoder_plan = t5gemma2::section(context.reader, "encoder.plan");
    const auto decoder_plan = t5gemma2::section(context.reader, "decoder.plan");
    auto encoder = context.backend.create_module(encoder_plan.data(), encoder_plan.size(), {});
    auto decoder = context.backend.create_module(decoder_plan.data(), decoder_plan.size(), {});
    if (!encoder || !encoder->ok() || !decoder || !decoder->ok())
        throw std::runtime_error("T5Gemma 2 engines failed to load");
    const auto token_bytes = t5gemma2::section(context.reader, "tokenizer.json");
    auto tokenizer = CreateBpeTokenizer(token_bytes.data(), token_bytes.size(), true);
    return new t5gemma2::Pipeline(std::move(encoder), std::move(decoder), std::move(tokenizer),
                                  cfg);
}

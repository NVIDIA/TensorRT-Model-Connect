/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere2_moe/runtime/greedy.h"
#include "families/cohere2_moe/runtime/tokenizer.h"
#include "families/cohere2_moe/runtime/unique_json.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::cohere2_moe {
namespace {

struct ModelConfig {
    std::int32_t length, layers, kv_width, vocab, bos, eos;
};

std::int32_t integer(const nlohmann::json& value, int minimum, int maximum) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(minimum) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(maximum))
        throw std::invalid_argument("invalid Cohere2 MoE runtime metadata integer");
    return value.get<std::int32_t>();
}

std::vector<char> read_section(const BundleReader& bundle, std::string_view name,
                               std::uint64_t maximum) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0 || section->length > maximum)
        throw std::invalid_argument("missing or invalid Cohere2 MoE bundle section " +
                                    std::string(name));
    return bundle.read_section(name);
}

void require_tensor(const ITrtModule& engine, const std::string& name,
                    const std::vector<std::int64_t>& shape, DType dtype, bool output) {
    if ((output ? !engine.has_output(name) : !engine.has_input(name)) ||
        engine.tensor_shape(name) != shape || engine.tensor_dtype(name) != dtype)
        throw std::invalid_argument("invalid Cohere2 MoE engine tensor " + name);
}

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class LayerCache {
  public:
    LayerCache(ITrtModule& engine, std::string name, const ModelConfig& cfg)
        : history_({cfg.length, cfg.kv_width}, DType::kBFloat16, engine.stream()),
          present_({1, cfg.kv_width}, DType::kBFloat16, engine.stream()), stream_(engine.stream()) {
        if (!history_.ok() || !present_.ok())
            throw std::runtime_error("Cohere2 MoE KV cache allocation failed");
        engine.bind_external("cache_" + name, history_.data());
        engine.bind_external("present_" + name, present_.data());
    }

    void reset() {
        cuda_check(cudaMemsetAsync(history_.data(), 0, history_.nbytes(), stream_),
                   "zero Cohere2 MoE KV cache");
    }

    void append(std::int32_t position) {
        auto* dst = static_cast<std::byte*>(history_.data()) + present_.nbytes() * position;
        cuda_check(cudaMemcpyAsync(dst, present_.data(), present_.nbytes(),
                                   cudaMemcpyDeviceToDevice, stream_),
                   "append Cohere2 MoE cache row");
    }

  private:
    DeviceTensor history_, present_;
    cudaStream_t stream_;
};

const internal::ConfigField kGenerationFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{32}, "Maximum generated tokens"},
    {"temperature", internal::ConfigKind::F64, 1.0, "Zero selects greedy decoding"},
    {"top_k", internal::ConfigKind::I64, std::int64_t{1}, "This bundle supports greedy decoding"},
    {"do_sample", internal::ConfigKind::Bool, false, "Must be false"},
};

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::unique_ptr<Tokenizer> tokenizer,
             ModelConfig cfg)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), cfg_(cfg) {
        if (engine_->input_info().size() != static_cast<std::size_t>(2 + 2 * cfg.layers) ||
            engine_->output_info().size() != static_cast<std::size_t>(1 + 2 * cfg.layers))
            throw std::invalid_argument("unexpected Cohere2 MoE engine tensor count");
        require_tensor(*engine_, "token_id", {1}, DType::kInt32, false);
        require_tensor(*engine_, "position_id", {1}, DType::kInt32, false);
        require_tensor(*engine_, "logits", {1, cfg.vocab}, DType::kFloat32, true);
        for (int layer = 0; layer < cfg.layers; ++layer) {
            for (const auto* kind : {"k_", "v_"}) {
                const auto name = kind + std::to_string(layer);
                require_tensor(*engine_, "cache_" + name, {cfg.length, cfg.kv_width},
                               DType::kBFloat16, false);
                require_tensor(*engine_, "present_" + name, {1, cfg.kv_width}, DType::kBFloat16,
                               true);
                caches_.emplace_back(*engine_, name, cfg);
            }
        }
    }

    const char* task() const noexcept override { return "text_continuation"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, kGenerationFields)};
    }

    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView supplied) override {
        internal::validate_config(kGenerationFields, supplied);
        const auto max_new =
            *internal::config_get<std::int64_t>(supplied, kGenerationFields, "max_new_tokens");
        if (max_new < 1 || max_new >= cfg_.length)
            throw std::invalid_argument("Cohere2 MoE generation length exceeds its profile");
        const auto top_k =
            *internal::config_get<std::int64_t>(supplied, kGenerationFields, "top_k");
        const auto temperature =
            *internal::config_get<double>(supplied, kGenerationFields, "temperature");
        if (*internal::config_get<bool>(supplied, kGenerationFields, "do_sample") ||
            !std::isfinite(temperature) || temperature < 0 || top_k < 0 ||
            (top_k != 1 && temperature != 0))
            throw std::invalid_argument("Cohere2 MoE supports greedy decoding only");

        const auto budget = static_cast<std::size_t>(cfg_.length - max_new);
        const auto prefix = prefix_tokens(request.prefix, budget);
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& cache : caches_)
            cache.reset();
        std::int32_t position = 0;
        std::int32_t next = 0;
        for (const auto token : prefix)
            next = step(token, position++);
        TextResult result;
        for (std::int64_t i = 0; i < max_new; ++i) {
            result.token_ids.push_back(next);
            if (next == cfg_.eos || i + 1 == max_new)
                break;
            next = step(next, position++);
        }
        result.text = tokenizer_->decode(result.token_ids);
        return result;
    }

  private:
    std::vector<std::int32_t> prefix_tokens(const internal::TextSource& prefix,
                                            std::size_t budget) const {
        if (const auto* text = std::get_if<std::string_view>(&prefix))
            return tokenizer_->encode(*text, budget);
        const auto tokens = std::get<Span<const std::int32_t>>(prefix);
        if (tokens.empty() || tokens.size() > budget)
            throw std::invalid_argument("Cohere2 MoE requires a prefix within the token budget");
        for (const auto token : tokens)
            if (token < 0 || token >= tokenizer_->vocabulary_size())
                throw std::invalid_argument("Cohere2 MoE prefix has an invalid token ID");
        return {tokens.begin(), tokens.end()};
    }

    std::int32_t step(std::int32_t token, std::int32_t position) {
        TensorMap inputs{{"token_id", Tensor{&token, {1}, DType::kInt32}},
                         {"position_id", Tensor{&position, {1}, DType::kInt32}}};
        const auto outputs = engine_->forward(inputs);
        const auto& logits = outputs.at("logits");
        if (!logits.data || logits.dtype != DType::kFloat32 ||
            logits.shape != std::vector<std::int64_t>{1, cfg_.vocab})
            throw std::runtime_error("invalid Cohere2 MoE logits");
        const auto* begin = static_cast<const float*>(logits.data);
        const auto* end = begin + cfg_.vocab;
        if (!std::all_of(begin, end, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("nonfinite Cohere2 MoE logits");
        for (auto& cache : caches_)
            cache.append(position);
        return greedy_id(begin, tokenizer_->vocabulary_size());
    }

    std::unique_ptr<ITrtModule> engine_;
    std::unique_ptr<Tokenizer> tokenizer_;
    ModelConfig cfg_;
    std::vector<LayerCache> caches_;
    std::mutex mutex_;
};

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cohere2_moe does not support --kv-cache-size");
    if (context.reader.info().task != "text_continuation")
        throw std::invalid_argument(
            "Cohere2 MoE requires text continuation with a static KV profile");
    const auto raw = read_section(context.reader, "runtime.json", 4096);
    const auto json = parse_unique_json(std::string_view(raw.data(), raw.size()));
    if (!json.is_object() || json.size() != 6)
        throw std::invalid_argument("invalid Cohere2 MoE runtime fields");
    const auto vocab = integer(json.at("vocab"), 256, 1 << 20);
    const ModelConfig cfg{
        integer(json.at("length"), 2, 8192),    integer(json.at("layers"), 1, 256),
        integer(json.at("kv_width"), 2, 65536), vocab,
        integer(json.at("bos"), 0, vocab - 1),  integer(json.at("eos"), 0, vocab - 1),
    };
    const auto tokenizer_data = read_section(context.reader, "tokenizer.json", 64ULL << 20);
    auto tokenizer = std::make_unique<Tokenizer>(
        std::string_view(tokenizer_data.data(), tokenizer_data.size()), cfg.vocab, cfg.bos);
    if (cfg.eos >= tokenizer->vocabulary_size())
        throw std::invalid_argument("Cohere2 MoE EOS is outside the tokenizer vocabulary");
    const auto plan = read_section(context.reader, "engine.plan", 143ULL << 30);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("failed to load the Cohere2 MoE TensorRT engine");
    return new Pipeline(std::move(engine), std::move(tokenizer), cfg);
}

} // namespace
} // namespace trtmc::cohere2_moe

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::cohere2_moe::create(context);
}

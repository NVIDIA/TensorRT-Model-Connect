/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/blenderbot_small/runtime/decode.h"
#include "families/blenderbot_small/runtime/runtime_config.h"
#include "families/blenderbot_small/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::blenderbot_small {
namespace {

using Conditional = internal::IConditionalTextGeneration;
using Dims = std::vector<std::int64_t>;
constexpr auto kInt = DType::kInt32;
constexpr auto kFloat = DType::kFloat32;

constexpr internal::ConfigField kOptions[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Generation token cap"},
};

std::vector<char> read_section(const BundleReader& reader, const char* name, std::size_t maximum) {
    const auto* entry = reader.find_section(name);
    if (entry == nullptr || entry->length == 0 || entry->length > maximum)
        throw std::invalid_argument(std::string("Missing or oversized BlenderBot Small section: ") +
                                    name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name) {
    const auto plan = read_section(context.reader, name, 2ULL << 30);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("Failed to load BlenderBot Small engine: ") + name);
    return engine;
}

void require_input(const ITrtModule& engine, const char* name, DType dtype, const Dims& low,
                   const Dims& high) {
    if (!engine.has_input(name) || engine.tensor_dtype(name) != dtype)
        throw std::invalid_argument(std::string("Invalid BlenderBot Small input: ") + name);
    if (low == high) {
        if (engine.tensor_shape(name) == low)
            return;
    } else if (engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) == low &&
               engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) == high) {
        return;
    }
    throw std::invalid_argument(std::string("Invalid BlenderBot Small input shape: ") + name);
}

void validate_engines(const ITrtModule& encoder, const ITrtModule& decoder, RuntimeConfig cfg) {
    if (encoder.optimization_profile_count() != 1 || decoder.optimization_profile_count() != 1 ||
        encoder.input_info().size() != 3 || encoder.output_info().size() != 1 ||
        decoder.input_info().size() != 6 || decoder.output_info().size() != 1)
        throw std::invalid_argument(
            "Unexpected BlenderBot Small engine I/O count or optimization profiles");

    for (const auto* module : {&encoder, &decoder}) {
        for (const auto* name : {"ids", "positions", "source_mask"})
            require_input(*module, name, kInt, {1}, {cfg.capacity});
    }
    require_input(decoder, "encoder_hidden", kFloat, {1, cfg.d_model}, {cfg.capacity, cfg.d_model});
    require_input(decoder, "causal", kInt, {1, 1, 1}, {1, cfg.capacity, cfg.capacity});
    require_input(decoder, "last_row", kInt, {1}, {1});

    if (!encoder.has_output("encoder_hidden") || encoder.tensor_dtype("encoder_hidden") != kFloat ||
        !decoder.has_output("logits") || decoder.tensor_dtype("logits") != kFloat ||
        decoder.tensor_shape("logits") != Dims{1, cfg.vocab_size})
        throw std::invalid_argument("Invalid BlenderBot Small engine output shape or dtype");

    const auto enc_shape = encoder.tensor_shape("encoder_hidden");
    if (enc_shape.size() != 2 || enc_shape[1] != cfg.d_model ||
        (enc_shape[0] != -1 && enc_shape[0] != cfg.capacity))
        throw std::invalid_argument("Invalid BlenderBot Small encoder_hidden output shape");
}

std::vector<std::int32_t> position_ids(std::size_t length) {
    std::vector<std::int32_t> pos(length);
    for (std::size_t i = 0; i < length; ++i)
        pos[i] = static_cast<std::int32_t>(i);
    return pos;
}

class Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    Pipeline(RuntimeConfig cfg, std::string_view tokenizer_json,
             std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder)
        : cfg_(cfg), tokenizer_(tokenizer_json, cfg.vocab_size), encoder_(std::move(encoder)),
          decoder_(std::move(decoder)) {
        validate_engines(*encoder_, *decoder_, cfg_);
        encoder_->set_timing_label("BlenderBot Small encoder");
        decoder_->set_timing_label("BlenderBot Small decoder");
    }

    const char* task() const noexcept override { return Conditional::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<Conditional>(*this, kOptions)};
    }

    internal::TextResult run(const internal::ConditionalTextGenerationRequest& request,
                             internal::ConfigView options) override {
        internal::validate_config(kOptions, options);
        const auto limit = internal::config_get<std::int64_t>(options, kOptions, "max_new_tokens")
                               .value_or(cfg_.default_new_tokens);
        if (limit < 0 || limit > cfg_.capacity)
            throw internal::ConfigError("BlenderBot Small max_new_tokens is outside [0, capacity]");

        auto ids = resolve_source_ids(request.source);
        if (limit == 0)
            return {};

        const auto length = static_cast<std::int64_t>(ids.size());
        auto pos = position_ids(ids.size());
        std::vector<std::int32_t> mask(ids.size(), 1);
        if (!std::holds_alternative<std::string_view>(request.source)) {
            std::transform(ids.begin(), ids.end(), mask.begin(),
                           [&](std::int32_t id) { return id != cfg_.pad_token_id ? 1 : 0; });
        }

        const TensorMap encoder_inputs{
            {"ids", {ids.data(), {length}, kInt}},
            {"positions", {pos.data(), {length}, kInt}},
            {"source_mask", {mask.data(), {length}, kInt}},
        };

        const std::lock_guard lock(mutex_);
        try {
            const auto tensors = encoder_->forward(encoder_inputs);
            const auto& hidden = tensors.at("encoder_hidden");
            if (hidden.data == nullptr || hidden.dtype != kFloat ||
                hidden.shape != Dims{length, cfg_.d_model})
                throw std::runtime_error("Malformed BlenderBot Small encoder hidden states");
        } catch (...) {
            (void)cudaStreamSynchronize(encoder_->stream());
            throw;
        }
        decoder_->bind_external("encoder_hidden", encoder_->device_ptr("encoder_hidden"),
                                {length, cfg_.d_model});

        const NextLogits forward = [&](const std::vector<std::int32_t>& prefix) {
            return decode_step(prefix, mask);
        };
        auto output =
            greedy_generate(cfg_.decoder_start_token_id, cfg_.eos_token_id,
                            cfg_.forced_eos_token_id, static_cast<std::size_t>(limit),
                            cfg_.vocab_size, cfg_.min_length, cfg_.no_repeat_ngram_size, forward);
        return {tokenizer_.decode(output), std::move(output)};
    }

  private:
    std::vector<std::int32_t> resolve_source_ids(const internal::TextSource& source) const {
        if (const auto* text = std::get_if<std::string_view>(&source))
            return tokenizer_.encode(*text, static_cast<std::size_t>(cfg_.capacity));
        const auto tokens = std::get<Span<const std::int32_t>>(source);
        if (tokens.empty() || tokens.size() > static_cast<std::size_t>(cfg_.capacity) ||
            std::any_of(tokens.begin(), tokens.end(),
                        [&](std::int32_t id) { return id < 0 || id >= cfg_.vocab_size; }) ||
            std::all_of(tokens.begin(), tokens.end(),
                        [&](std::int32_t id) { return id == cfg_.pad_token_id; }))
            throw std::invalid_argument("Invalid BlenderBot Small source token IDs");
        return {tokens.begin(), tokens.end()};
    }

    Span<const float> decode_step(const std::vector<std::int32_t>& prefix,
                                  const std::vector<std::int32_t>& source_mask) {
        if (prefix.empty() || prefix.size() > static_cast<std::size_t>(cfg_.capacity))
            throw std::invalid_argument("BlenderBot Small decoder prefix length out of bounds");
        auto pos = position_ids(prefix.size());
        const auto length = static_cast<std::int64_t>(prefix.size());
        auto last = static_cast<std::int32_t>(prefix.size() - 1);
        std::vector<std::int32_t> causal(prefix.size() * prefix.size(), 0);
        for (std::size_t row = 0; row < prefix.size(); ++row)
            std::fill_n(causal.begin() + row * prefix.size(), row + 1, 1);

        const TensorMap inputs{
            {"ids", {const_cast<std::int32_t*>(prefix.data()), {length}, kInt}},
            {"positions", {pos.data(), {length}, kInt}},
            {"source_mask",
             {const_cast<std::int32_t*>(source_mask.data()),
              {static_cast<std::int64_t>(source_mask.size())},
              kInt}},
            {"causal", {causal.data(), {1, length, length}, kInt}},
            {"last_row", {&last, {1}, kInt}},
        };
        try {
            const auto outputs = decoder_->forward(inputs);
            const auto& logits = outputs.at("logits");
            if (logits.data == nullptr || logits.dtype != kFloat ||
                logits.shape != Dims{1, cfg_.vocab_size})
                throw std::runtime_error("Malformed BlenderBot Small decoder logits");
            return {static_cast<const float*>(logits.data),
                    static_cast<std::size_t>(cfg_.vocab_size)};
        } catch (...) {
            (void)cudaStreamSynchronize(decoder_->stream());
            throw;
        }
    }

    RuntimeConfig cfg_;
    Tokenizer tokenizer_;
    std::mutex mutex_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("blenderbot_small does not support --kv-cache-size");
    if (context.reader.info().task != Conditional::kTask)
        throw std::invalid_argument(
            "BlenderBot Small requires a conditional text generation bundle");
    const auto config = read_section(context.reader, "runtime.json", 4096);
    const auto tokenizer = read_section(context.reader, "tokenizer.json", 32 * 1024 * 1024);
    return new Pipeline(parse_runtime_config({config.data(), config.size()}),
                        {tokenizer.data(), tokenizer.size()}, load_engine(context, "encoder.plan"),
                        load_engine(context, "engine.plan"));
}

} // namespace trtmc::blenderbot_small

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::blenderbot_small::create(context);
}

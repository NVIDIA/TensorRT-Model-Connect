/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fsmt/runtime/bundle_json.h"
#include "families/fsmt/runtime/geometry.h"
#include "families/fsmt/runtime/search.h"
#include "families/fsmt/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::fsmt {
namespace {

using Conditional = internal::IConditionalTextGeneration;
using Dims = std::vector<std::int64_t>;
constexpr auto kInt = DType::kInt32;
constexpr auto kFloat = DType::kFloat32;

struct Config {
    std::int32_t width, vocab, capacity, default_new_tokens, beams;
};

constexpr internal::ConfigField kOptions[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Generation token cap"},
};

Config parse_config(std::string_view data) {
    const auto json = parse_bundle_json(data);
    if (!json.is_object() || json.size() != 5)
        throw std::invalid_argument("Invalid FSMT runtime field set");
    const auto read = [&](const char* key, std::int32_t low, std::int32_t high) {
        const auto& value = json.at(key);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() < std::uint64_t(low) ||
            value.get<std::uint64_t>() > std::uint64_t(high))
            throw std::invalid_argument(std::string("Invalid FSMT runtime field: ") + key);
        return value.get<std::int32_t>();
    };
    const auto capacity = read("capacity", 2, 1024);
    const auto vocab = read("vocab", 4, 42024);
    return {read("width", 4, 1024), vocab, capacity, read("default_new_tokens", 1, capacity),
            read("beams", 1, std::min(vocab, 5))};
}

std::vector<char> section(const BundleReader& b, const char* name, std::size_t maximum) {
    const auto* entry = b.find_section(name);
    if (entry == nullptr || entry->length == 0 || entry->length > maximum)
        throw std::invalid_argument(std::string("Missing or oversized FSMT section: ") + name);
    return b.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name) {
    const auto plan = section(context.reader, name, 2ULL << 30);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("Failed to load FSMT engine: ") + name);
    return engine;
}

void input(const ITrtModule& engine, const char* name, DType dtype, const Dims& low,
           const Dims& high) {
    if (!engine.has_input(name) || engine.tensor_dtype(name) != dtype)
        throw std::invalid_argument(std::string("Invalid FSMT input: ") + name);
    if (low == high) {
        if (engine.tensor_shape(name) == low)
            return;
    } else if (engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) == low &&
               engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) == high) {
        return;
    }
    throw std::invalid_argument(std::string("Invalid FSMT input shape: ") + name);
}

void validate_engines(const ITrtModule& encoder, const ITrtModule& decoder, Config cfg) {
    if (encoder.optimization_profile_count() != 1 || decoder.optimization_profile_count() != 1 ||
        encoder.input_info().size() != 3 || encoder.output_info().size() != 1 ||
        decoder.input_info().size() != 6 || decoder.output_info().size() != 1)
        throw std::invalid_argument("Unexpected FSMT engine I/O count or optimization profiles");
    for (const auto* module : {&encoder, &decoder})
        for (const auto* name : {"ids", "positions", "source_mask"})
            input(*module, name, kInt, {1}, {cfg.capacity});

    input(decoder, "encoder_hidden", kFloat, {1, cfg.width}, {cfg.capacity, cfg.width});
    input(decoder, "causal", kInt, {1, 1, 1}, {1, cfg.capacity, cfg.capacity});
    input(decoder, "last_row", kInt, {1}, {1});
    if (!encoder.has_output("encoder_hidden") || encoder.tensor_dtype("encoder_hidden") != kFloat ||
        !decoder.has_output("logits") || decoder.tensor_dtype("logits") != kFloat ||
        decoder.tensor_shape("logits") != Dims{1, cfg.vocab})
        throw std::invalid_argument("Invalid FSMT engine output shape or dtype");
    require_encoder_geometry(encoder.tensor_shape("encoder_hidden"), cfg.capacity, cfg.width);
}

std::vector<std::int32_t> positions(const std::vector<std::int32_t>& ids) {
    std::vector<std::int32_t> result;
    result.reserve(ids.size());
    std::int32_t count = 1;
    for (const auto id : ids)
        result.push_back(id == 1 ? 1 : ++count);
    return result;
}

class Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    Pipeline(Config cfg, std::string_view tokenizer, std::unique_ptr<ITrtModule> encoder,
             std::unique_ptr<ITrtModule> decoder)
        : cfg_(cfg), tokenizer_(tokenizer, cfg.vocab), encoder_(std::move(encoder)),
          decoder_(std::move(decoder)) {
        validate_engines(*encoder_, *decoder_, cfg_);
        encoder_->set_timing_label("FSMT encoder");
        decoder_->set_timing_label("FSMT decoder");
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
            throw internal::ConfigError("FSMT generation cap exceeds decoder capacity");
        auto ids = source_ids(request.source);
        if (limit == 0)
            return {};

        const auto length = static_cast<std::int64_t>(ids.size());
        auto pos = positions(ids);
        std::vector<std::int32_t> mask;
        mask.reserve(ids.size());
        for (const auto token : ids)
            mask.push_back(token != 1);
        const TensorMap encoder_inputs{
            {"ids", {ids.data(), {length}, kInt}},
            {"positions", {pos.data(), {length}, kInt}},
            {"source_mask", {mask.data(), {length}, kInt}},
        };

        const std::lock_guard lock(mutex_);
        try {
            const auto tensors = encoder_->forward(encoder_inputs);
            const auto& hidden = tensors.at("encoder_hidden");
            if (hidden.data == nullptr || hidden.dtype != kFloat)
                throw std::runtime_error("Malformed FSMT encoder hidden states");
            require_encoder_geometry(hidden.shape, length, cfg_.width);
        } catch (...) {
            (void)cudaStreamSynchronize(encoder_->stream());
            throw;
        }
        decoder_->bind_external("encoder_hidden", encoder_->device_ptr("encoder_hidden"),
                                {length, cfg_.width});

        const NextLogits forward = [&](const std::vector<std::int32_t>& prefix) {
            return decode_step(prefix, mask);
        };
        auto output = translate(cfg_.beams, static_cast<std::size_t>(limit), cfg_.vocab, forward);
        return {tokenizer_.decode(output), std::move(output)};
    }

  private:
    std::vector<std::int32_t> source_ids(const internal::TextSource& input) const {
        if (const auto* text = std::get_if<std::string_view>(&input))
            return tokenizer_.encode(*text, cfg_.capacity);
        const auto tokens = std::get<Span<const std::int32_t>>(input);
        if (tokens.empty() || tokens.size() > static_cast<std::size_t>(cfg_.capacity) ||
            std::any_of(tokens.begin(), tokens.end(),
                        [&](std::int32_t id) { return id < 0 || id >= cfg_.vocab; }) ||
            std::all_of(tokens.begin(), tokens.end(), [](std::int32_t id) { return id == 1; }))
            throw std::invalid_argument("Invalid FSMT source token IDs");
        return {tokens.begin(), tokens.end()};
    }

    Span<const float> decode_step(const std::vector<std::int32_t>& prefix,
                                  const std::vector<std::int32_t>& source_mask) {
        auto pos = positions(prefix);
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
                logits.shape != Dims{1, cfg_.vocab})
                throw std::runtime_error("Malformed FSMT decoder logits");
            return {static_cast<const float*>(logits.data), static_cast<std::size_t>(cfg_.vocab)};
        } catch (...) {
            (void)cudaStreamSynchronize(decoder_->stream());
            throw;
        }
    }

    Config cfg_;
    Tokenizer tokenizer_;
    std::mutex mutex_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("fsmt does not support --kv-cache-size");
    if (context.reader.info().task != Conditional::kTask)
        throw std::invalid_argument("FSMT requires a conditional text generation bundle");
    const auto config = section(context.reader, "runtime.json", 4096);
    const auto tokenizer = section(context.reader, "tokenizer.json", 20 * 1024 * 1024);
    return new Pipeline(parse_config({config.data(), config.size()}),
                        {tokenizer.data(), tokenizer.size()}, load_engine(context, "encoder.plan"),
                        load_engine(context, "engine.plan"));
}

} // namespace trtmc::fsmt

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::fsmt::create(context);
}

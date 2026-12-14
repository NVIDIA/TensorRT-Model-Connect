/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prophetnet/runtime/runtime_config.h"
#include "families/prophetnet/runtime/search.h"
#include "families/prophetnet/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::prophetnet {
namespace {

using Task = internal::IConditionalTextGeneration;
using Dims = std::vector<std::int64_t>;
constexpr auto kInt = DType::kInt32;
constexpr auto kFloat = DType::kFloat32;

constexpr internal::ConfigField kOptions[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Generation token cap"},
    {"num_beams", internal::ConfigKind::I64, std::nullopt, "Number of beams (1–4)"},
};

std::vector<char> read_section(const BundleReader& reader, const char* name, std::size_t max_size) {
    const auto* section = reader.find_section(name);
    if (!section || section->length == 0 || section->length > max_size)
        throw std::invalid_argument(std::string("Missing or oversized ProphetNet section: ") +
                                    name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name) {
    const auto plan = read_section(context.reader, name, 2ULL << 30);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("Failed to load ProphetNet engine: ") + name);
    return engine;
}

void check_input(const ITrtModule& engine, const char* name, DType type, const Dims& low,
                 const Dims& high) {
    if (!engine.has_input(name) || engine.tensor_dtype(name) != type)
        throw std::invalid_argument(std::string("Invalid ProphetNet input: ") + name);
    if (low == high && engine.tensor_shape(name) == low)
        return;
    if (engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != low ||
        engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != high)
        throw std::invalid_argument(std::string("Invalid ProphetNet input shape: ") + name);
}

void validate_engines(const ITrtModule& enc, const ITrtModule& dec, const RuntimeConfig& cfg) {
    if (enc.optimization_profile_count() != 1 || dec.optimization_profile_count() != 1 ||
        enc.input_info().size() != 3 || enc.output_info().size() != 1 ||
        dec.input_info().size() != 5 || dec.output_info().size() != 1)
        throw std::invalid_argument("Invalid ProphetNet engine I/O counts or profiles");
    for (const auto* module : {&enc, &dec}) {
        for (auto* name : {"ids", "positions", "source_mask"})
            check_input(*module, name, kInt, {1}, {cfg.capacity});
    }
    check_input(dec, "encoder_hidden", kFloat, {1, cfg.width}, {cfg.capacity, cfg.width});
    check_input(dec, "last_row", kInt, {1}, {1});
    if (!enc.has_output("encoder_hidden") || enc.tensor_dtype("encoder_hidden") != kFloat ||
        (enc.tensor_shape("encoder_hidden") != Dims{-1, cfg.width} &&
         enc.tensor_shape("encoder_hidden") != Dims{cfg.capacity, cfg.width}) ||
        !dec.has_output("logits") || dec.tensor_dtype("logits") != kFloat ||
        dec.tensor_shape("logits") != Dims{1, cfg.vocab})
        throw std::invalid_argument("Invalid ProphetNet engine outputs");
}

std::vector<std::int32_t> positions(std::size_t size) {
    std::vector<std::int32_t> values(size);
    std::iota(values.begin(), values.end(), 1);
    return values;
}

class Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    Pipeline(RuntimeConfig cfg, std::string_view tokenizer_data,
             std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder)
        : cfg_(cfg), tokenizer_(tokenizer_data, cfg.vocab, cfg.pad), encoder_(std::move(encoder)),
          decoder_(std::move(decoder)) {
        validate_engines(*encoder_, *decoder_, cfg_);
        encoder_->set_timing_label("ProphetNet encoder");
        decoder_->set_timing_label("ProphetNet decoder");
    }

    const char* task() const noexcept override { return Task::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<Task>(*this, kOptions)};
    }

    internal::TextResult run(const internal::ConditionalTextGenerationRequest& request,
                             internal::ConfigView options) override {
        internal::validate_config(kOptions, options);
        const auto steps = internal::config_get<std::int64_t>(options, kOptions, "max_new_tokens")
                               .value_or(cfg_.default_new_tokens);
        const auto beams =
            internal::config_get<std::int64_t>(options, kOptions, "num_beams").value_or(4);
        if (steps < 0 || steps > cfg_.capacity || beams < 1 || beams > 4)
            throw internal::ConfigError(
                "ProphetNet requires max_new_tokens in [0, capacity] and num_beams in [1, 4]");

        auto ids = source_ids(request.source);
        if (steps == 0)
            return {};
        // Transformers uses absolute source positions even when keys are padding-masked.
        auto pos = positions(ids.size());
        std::vector<std::int32_t> mask(ids.size(), 1);
        if (!std::holds_alternative<std::string_view>(request.source)) {
            std::transform(ids.begin(), ids.end(), mask.begin(),
                           [&](auto id) { return id == cfg_.pad ? 0 : 1; });
        }
        const auto length = static_cast<std::int64_t>(ids.size());
        const auto lock = std::lock_guard(mutex_);
        const auto encoded = encoder_->forward({
            {"ids", {ids.data(), {length}, kInt}},
            {"positions", {pos.data(), {length}, kInt}},
            {"source_mask", {mask.data(), {length}, kInt}},
        });
        const auto& hidden = encoded.at("encoder_hidden");
        if (!hidden.data || hidden.dtype != kFloat || hidden.shape != Dims{length, cfg_.width})
            throw std::runtime_error("Invalid ProphetNet encoder output");
        decoder_->bind_external("encoder_hidden", encoder_->device_ptr("encoder_hidden"),
                                {length, cfg_.width});

        auto output = generate(cfg_.decoder_start, cfg_.eos, steps, cfg_.vocab, beams,
                               [&](const Tokens& prefix) { return decode_step(prefix, mask); });
        auto text = tokenizer_.decode(output);
        return {std::move(text), std::move(output)};
    }

  private:
    Tokens source_ids(const internal::TextSource& source) const {
        if (const auto* text = std::get_if<std::string_view>(&source))
            return tokenizer_.encode(*text, cfg_.capacity);
        auto tokens = std::get<Span<const std::int32_t>>(source);
        if (tokens.empty() || tokens.size() > static_cast<std::size_t>(cfg_.capacity) ||
            std::any_of(tokens.begin(), tokens.end(),
                        [&](auto id) { return id < 0 || id >= cfg_.vocab; }) ||
            std::all_of(tokens.begin(), tokens.end(), [&](auto id) { return id == cfg_.pad; }))
            throw std::invalid_argument("Invalid ProphetNet source token IDs");
        return {tokens.begin(), tokens.end()};
    }

    Span<const float> decode_step(const Tokens& prefix, Tokens& mask) {
        auto pos = positions(prefix.size());
        const auto length = static_cast<std::int64_t>(prefix.size());
        auto last = static_cast<std::int32_t>(length - 1);
        const auto outputs = decoder_->forward({
            {"ids", {const_cast<std::int32_t*>(prefix.data()), {length}, kInt}},
            {"positions", {pos.data(), {length}, kInt}},
            {"source_mask", {mask.data(), {static_cast<std::int64_t>(mask.size())}, kInt}},
            {"last_row", {&last, {1}, kInt}},
        });
        const auto& logits = outputs.at("logits");
        if (!logits.data || logits.dtype != kFloat || logits.shape != Dims{1, cfg_.vocab})
            throw std::runtime_error("Invalid ProphetNet decoder output");
        return {static_cast<const float*>(logits.data), static_cast<std::size_t>(cfg_.vocab)};
    }

    RuntimeConfig cfg_;
    Tokenizer tokenizer_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::mutex mutex_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("prophetnet does not support --kv-cache-size");
    if (context.reader.info().task != Task::kTask)
        throw std::invalid_argument("ProphetNet requires a conditional generation bundle");
    const auto config = read_section(context.reader, "runtime.json", 4096);
    const auto tokenizer = read_section(context.reader, "tokenizer.json", 8 << 20);
    return new Pipeline(read_config({config.data(), config.size()}),
                        {tokenizer.data(), tokenizer.size()}, load_engine(context, "encoder.plan"),
                        load_engine(context, "engine.plan"));
}

} // namespace trtmc::prophetnet

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::prophetnet::create(context);
}

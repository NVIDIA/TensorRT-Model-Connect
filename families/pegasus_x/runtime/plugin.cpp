/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pegasus_x/runtime/bundle_json.h"
#include "families/pegasus_x/runtime/tokenizer.h"
#include "trtmc/internal/config.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace trtmc::pegasus_x {
namespace {

using Conditional = internal::IConditionalTextGeneration;
using Shape = std::vector<std::int64_t>;
constexpr auto kInt = DType::kInt32;
constexpr auto kFloat = DType::kFloat32;
constexpr float kMasked = -1e9F;
constexpr std::size_t kMaxTextBytes = 256 * 1024;

constexpr internal::ConfigField kOptions[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Greedy generation token cap"},
};

struct Config {
    std::int32_t width;
    std::int32_t vocab_size;
    std::int32_t source_limit;
    std::int32_t source_rows;
    std::int32_t decoder_limit;
    std::int32_t decoder_layers;
    std::int32_t start_id;
    std::int32_t pad_id;
    std::int32_t eos_id;
    std::optional<std::int32_t> forced_eos_id;
};

Config parse_config(std::string_view data) {
    const auto json = parse_bundle_json(data);
    if (!json.is_object() || json.size() != 10)
        throw std::invalid_argument("Invalid PEGASUS-X runtime field set");
    const auto integer = [&](const char* name, std::int32_t low, std::int32_t high) {
        const auto& value = json.at(name);
        if (!value.is_number_unsigned() ||
            value.get<std::uint64_t>() < static_cast<unsigned>(low) ||
            value.get<std::uint64_t>() > static_cast<unsigned>(high))
            throw std::invalid_argument(std::string("Invalid PEGASUS-X runtime field: ") + name);
        return value.get<std::int32_t>();
    };
    const auto width = integer("width", 4, 4096);
    const auto vocab = integer("vocab_size", 3, 250000);
    const auto limit = integer("source_limit", 1, 16384);
    const auto rows = integer("source_rows", limit, limit + 1023);
    std::optional<std::int32_t> forced_eos;
    if (!json.at("forced_eos_id").is_null())
        forced_eos = integer("forced_eos_id", 0, vocab - 1);
    return {width,
            vocab,
            limit,
            rows,
            integer("decoder_limit", 1, 256),
            integer("decoder_layers", 1, 64),
            integer("start_id", 0, vocab - 1),
            integer("pad_id", 0, vocab - 1),
            integer("eos_id", 0, vocab - 1),
            forced_eos};
}

std::vector<char> read_section(const BundleReader& reader, const char* name, std::uint64_t cap) {
    const auto* entry = reader.find_section(name);
    if (entry == nullptr || entry->length == 0 || entry->length > cap)
        throw std::invalid_argument(std::string("Missing or oversized PEGASUS-X section: ") + name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name) {
    const auto plan = read_section(context.reader, name, 4ULL << 30);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("Failed to load PEGASUS-X engine: ") + name);
    engine->set_timing_label(name);
    return engine;
}

void validate_binding(const ITrtModule& engine, std::string name, DType dtype, const Shape& shape,
                      bool input) {
    const bool present = input ? engine.has_input(name) : engine.has_output(name);
    if (!present || engine.tensor_dtype(name) != dtype || engine.tensor_shape(name) != shape)
        throw std::invalid_argument("Invalid PEGASUS-X engine binding: " + name);
}

std::vector<std::string> cache_names(std::string_view phase, std::int32_t layers) {
    std::vector<std::string> names;
    for (std::int32_t layer = 0; layer < layers; ++layer)
        for (const char* kind : {"k", "v"})
            names.push_back(std::string(phase) + '_' + kind + '_' + std::to_string(layer));
    return names;
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("PEGASUS-X ") + operation + ": " +
                                 cudaGetErrorString(status));
}

void* device_buffer(const ITrtModule& engine, const char* name) {
    auto* ptr = engine.device_ptr(name);
    if (!ptr)
        throw std::runtime_error(std::string("Missing PEGASUS-X device buffer: ") + name);
    return ptr;
}

class Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    Pipeline(Config config, std::unique_ptr<ITokenizer> tokenizer,
             std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder)
        : config_(config), tokenizer_(std::move(tokenizer)), encoder_(std::move(encoder)),
          decoder_(std::move(decoder)), inputs_(cache_names("past", config.decoder_layers)),
          outputs_(cache_names("present", config.decoder_layers)),
          encoder_shape_{config.source_rows, config.width},
          cache_shape_{config.decoder_limit, config.width} {
        if (encoder_->input_info().size() != 2 || encoder_->output_info().size() != 1 ||
            decoder_->input_info().size() != inputs_.size() + 4 ||
            decoder_->output_info().size() != outputs_.size() + 1)
            throw std::invalid_argument("Unexpected PEGASUS-X engine I/O count");
        if (tokenizer_->id_for_token("</s>") != config_.eos_id ||
            tokenizer_->id_for_token("<pad>") != config_.pad_id)
            throw std::invalid_argument(
                "PEGASUS-X tokenizer IDs disagree with runtime configuration");
        validate_binding(*encoder_, "source_ids", kInt, {config_.source_rows}, true);
        validate_binding(*encoder_, "source_mask", kFloat, {config_.source_rows}, true);
        validate_binding(*encoder_, "encoder_output", kFloat, encoder_shape_, false);
        validate_binding(*decoder_, "encoder_output", kFloat, encoder_shape_, true);
        validate_binding(*decoder_, "source_mask", kFloat, {config_.source_rows}, true);
        validate_binding(*decoder_, "decoder_id", kInt, {1}, true);
        validate_binding(*decoder_, "position", kInt, {1}, true);
        validate_binding(*decoder_, "logits", kFloat, {1, config_.vocab_size}, false);
        for (std::size_t i = 0; i < inputs_.size(); ++i) {
            validate_binding(*decoder_, inputs_[i], kFloat, cache_shape_, true);
            validate_binding(*decoder_, outputs_[i], kFloat, cache_shape_, false);
        }
    }

    const char* task() const noexcept override { return Conditional::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<Conditional>(*this, kOptions)};
    }

    internal::TextResult run(const internal::ConditionalTextGenerationRequest& request,
                             internal::ConfigView options) override {
        internal::validate_config(kOptions, options);
        const auto limit = internal::config_get<std::int64_t>(options, kOptions, "max_new_tokens")
                               .value_or(std::min(64, config_.decoder_limit));
        if (limit < 0 || limit > config_.decoder_limit)
            throw internal::ConfigError("PEGASUS-X max_new_tokens is outside the decoder capacity");
        auto ids = source_ids(request.source);
        if (limit == 0)
            return {};

        const auto source_rows = config_.source_rows;
        std::vector<float> mask(source_rows, kMasked);
        std::fill_n(mask.begin(), ids.size(), 0.0F);
        ids.resize(source_rows, config_.pad_id);
        const std::lock_guard lock(mutex_);
        if (stream_failed_)
            throw std::runtime_error("PEGASUS-X execution is unusable after a stream failure");
        std::vector<std::int32_t> output;
        try {
            encoder_->forward_async({
                {"source_ids", {ids.data(), {source_rows}, kInt}},
                {"source_mask", {mask.data(), {source_rows}, kFloat}},
            });
            encoder_->sync();
            decoder_->bind_external("encoder_output", device_buffer(*encoder_, "encoder_output"));
            decoder_->bind_external("source_mask", device_buffer(*encoder_, "source_mask"));
            output = generate(static_cast<std::int32_t>(limit));
        } catch (...) {
            // Do not overwrite encoder buffers while a failed decoder may still read them.
            stream_failed_ = !drain_after_failure();
            throw;
        }
        return {tokenizer_->decode(output), std::move(output)};
    }

  private:
    bool drain_after_failure() noexcept {
        bool drained = true;
        for (auto* module : {decoder_.get(), encoder_.get()}) {
            try {
                module->sync();
            } catch (...) {
                drained = false;
            }
        }
        return drained;
    }

    std::vector<std::int32_t> source_ids(const internal::TextSource& source) const {
        const auto capacity = static_cast<std::size_t>(config_.source_limit);
        std::vector<std::int32_t> ids;
        if (const auto* text = std::get_if<std::string_view>(&source)) {
            if (text->size() > kMaxTextBytes)
                throw std::invalid_argument(
                    "PEGASUS-X source text exceeds the preprocessing bound");
            ids = tokenizer_->encode(std::string(*text));
            if (ids.size() > capacity) {
                ids.resize(capacity);
                ids.back() = config_.eos_id;
            }
        } else {
            const auto tokens = std::get<Span<const std::int32_t>>(source);
            if (tokens.empty() || tokens.size() > capacity)
                throw std::invalid_argument("Invalid PEGASUS-X source token sequence");
            ids.assign(tokens.begin(), tokens.end());
        }
        if (std::any_of(ids.begin(), ids.end(),
                        [&](auto id) { return id < 0 || id >= config_.vocab_size; }))
            throw std::invalid_argument("PEGASUS-X source token ID is outside the vocabulary");
        return ids;
    }

    void allocate_cache() {
        std::vector<std::array<DeviceTensor, 2>> banks;
        banks.reserve(inputs_.size());
        for (std::size_t i = 0; i < inputs_.size(); ++i) {
            std::array<DeviceTensor, 2> pair{
                DeviceTensor(cache_shape_, kFloat, decoder_->stream()),
                DeviceTensor(cache_shape_, kFloat, decoder_->stream()),
            };
            if (!pair[0].ok() || !pair[1].ok())
                throw std::runtime_error("Could not allocate PEGASUS-X decoder cache");
            banks.push_back(std::move(pair));
        }
        cache_ = std::move(banks);
    }

    void bind_cache(std::int32_t position) {
        const auto past = static_cast<std::size_t>(position % 2);
        for (std::size_t i = 0; i < cache_.size(); ++i) {
            auto& input = cache_[i][past];
            decoder_->bind_external(inputs_[i], input.data());
            decoder_->bind_external(outputs_[i], cache_[i][1 - past].data());
            if (position == 0)
                check_cuda(cudaMemsetAsync(input.data(), 0, input.nbytes(), decoder_->stream()),
                           "reset decoder cache");
        }
    }

    std::vector<std::int32_t> generate(std::int32_t limit) {
        std::vector<std::int32_t> output;
        std::vector<float> logits(config_.vocab_size);
        std::int32_t token = config_.start_id;
        std::int32_t position = 0;
        const TensorMap inputs{
            {"decoder_id", {&token, {1}, kInt}},
            {"position", {&position, {1}, kInt}},
        };
        for (; position < limit; ++position) {
            if (position == limit - 1 && config_.forced_eos_id) {
                output.push_back(*config_.forced_eos_id);
                break;
            }
            if (cache_.empty())
                allocate_cache();
            // The previous step has completed before either buffer is rebound.
            bind_cache(position);
            decoder_->forward_async(inputs);
            decoder_->sync();
            check_cuda(cudaMemcpy(logits.data(), device_buffer(*decoder_, "logits"),
                                  logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
                       "download logits");
            if (!std::all_of(logits.begin(), logits.end(),
                             [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("PEGASUS-X decoder returned nonfinite logits");
            token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                              logits.begin());
            output.push_back(token);
            if (token == config_.eos_id)
                break;
        }
        return output;
    }

    Config config_;
    std::unique_ptr<ITokenizer> tokenizer_;
    // Decoder bindings borrow cache storage and encoder buffers. Destroy the decoder first.
    std::vector<std::array<DeviceTensor, 2>> cache_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::vector<std::string> inputs_;
    std::vector<std::string> outputs_;
    Shape encoder_shape_;
    Shape cache_shape_;
    std::mutex mutex_;
    bool stream_failed_ = false;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pegasus_x does not support --kv-cache-size");
    if (context.reader.info().task != Conditional::kTask)
        throw std::invalid_argument("PEGASUS-X requires a conditional text generation bundle");
    const auto runtime = read_section(context.reader, "runtime.json", 4096);
    const auto data = read_section(context.reader, "tokenizer.json", 16 * 1024 * 1024);
    const auto config = parse_config({runtime.data(), runtime.size()});
    auto tokenizer = CreateUnigramTokenizer(data.data(), data.size(), config.vocab_size, true);
    return new Pipeline(config, std::move(tokenizer), load_engine(context, "encoder.plan"),
                        load_engine(context, "engine.plan"));
}

} // namespace trtmc::pegasus_x

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::pegasus_x::create(context);
}

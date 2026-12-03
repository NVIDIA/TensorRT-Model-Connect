/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longt5/runtime/runtime_config.h"
#include "families/longt5/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::longt5 {
namespace {

constexpr internal::ConfigField kConfig[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Generation token cap"},
    {"temperature", internal::ConfigKind::F64, 1.0, "Greedy decoding requires temperature=1"},
    {"top_k", internal::ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires top_k=1 or 0"},
};

using Conditional = internal::IConditionalTextGeneration;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::invalid_argument(std::string("Missing LongT5 bundle section: ") + name);
    return bundle.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* section,
                                        const char* label) {
    const auto plan = require_section(context.reader, section);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (engine == nullptr || !engine->ok())
        throw std::runtime_error(std::string("LongT5 failed to load its ") + label);
    engine->set_timing_label(label);
    return engine;
}

std::string tensor_name(const char* prefix, const char* role, std::int32_t layer) {
    return std::string(prefix) + "_" + role + "_" + std::to_string(layer);
}

void require_tensor(const ITrtModule& engine, const std::string& name, bool input, DType dtype,
                    std::initializer_list<std::int64_t> shape) {
    if (!(input ? engine.has_input(name) : engine.has_output(name)) ||
        engine.tensor_dtype(name) != dtype ||
        engine.tensor_shape(name) != std::vector<std::int64_t>(shape))
        throw std::invalid_argument("LongT5 engine has incompatible I/O for " + name);
}

void validate_engines(const ITrtModule& encoder, const ITrtModule& decoder, RuntimeConfig cfg) {
    const auto projections = static_cast<std::size_t>(cfg.decoder_layers) * 2;
    if (encoder.input_info().size() != 3 || encoder.output_info().size() != projections ||
        decoder.input_info().size() != 3 + projections * 2 ||
        decoder.output_info().size() != 1 + projections)
        throw std::invalid_argument("LongT5 engine contains an unexpected tensor set");
    require_tensor(encoder, "input_ids", true, DType::kInt32, {cfg.source_slots});
    require_tensor(encoder, "source_length", true, DType::kInt32, {1});
    require_tensor(encoder, "full_blocks", true, DType::kInt32, {1});
    require_tensor(decoder, "token_id", true, DType::kInt32, {1});
    require_tensor(decoder, "position", true, DType::kInt32, {1});
    require_tensor(decoder, "source_length", true, DType::kInt32, {1});
    require_tensor(decoder, "logits", false, DType::kFloat32, {1, cfg.vocab_size});
    for (std::int32_t layer = 0; layer < cfg.decoder_layers; ++layer) {
        for (const auto* role : {"k", "v"}) {
            const auto cross = tensor_name("cross", role, layer);
            const auto cache = tensor_name("cache", role, layer);
            const auto present = tensor_name("present", role, layer);
            require_tensor(encoder, cross, false, DType::kFloat32,
                           {cfg.source_slots, cfg.attention_width});
            require_tensor(decoder, cross, true, DType::kFloat32,
                           {cfg.source_slots, cfg.attention_width});
            require_tensor(decoder, cache, true, DType::kFloat32,
                           {cfg.target_limit, cfg.attention_width});
            require_tensor(decoder, present, false, DType::kFloat32, {1, cfg.attention_width});
        }
    }
}

struct CacheLane {
    CacheLane(RuntimeConfig cfg, cudaStream_t stream)
        : data({cfg.target_limit, cfg.attention_width}, DType::kFloat32, stream),
          next({1, cfg.attention_width}, DType::kFloat32, stream) {
        if (!data.ok() || !next.ok())
            throw std::runtime_error("LongT5 failed to allocate its decoder cache");
    }

    DeviceTensor data;
    DeviceTensor next;
};

void prepare_cache(std::vector<CacheLane>& cache, ITrtModule& decoder) {
    for (auto& lane : cache)
        check_cuda(cudaMemsetAsync(lane.data.data(), 0, lane.data.nbytes(), decoder.stream()),
                   "LongT5 cache reset failed");
}

void append_cache(std::vector<CacheLane>& cache, ITrtModule& decoder, std::int32_t position) {
    for (auto& lane : cache) {
        const auto bytes = lane.next.nbytes();
        auto* destination = static_cast<char*>(lane.data.data()) + bytes * position;
        check_cuda(cudaMemcpyAsync(destination, lane.next.data(), bytes, cudaMemcpyDeviceToDevice,
                                   decoder.stream()),
                   "LongT5 cache append failed");
    }
}

std::vector<std::int32_t> source_tokens(const internal::TextSource& source,
                                        const Tokenizer& tokenizer, RuntimeConfig cfg) {
    if (const auto* text = std::get_if<std::string_view>(&source))
        return tokenizer.encode(*text, static_cast<std::size_t>(cfg.source_limit));

    const auto input = std::get<Span<const std::int32_t>>(source);
    if (input.empty() || input.size() > static_cast<std::size_t>(cfg.source_limit))
        throw std::invalid_argument("LongT5 source token count is outside the encoder capacity");
    if (std::any_of(input.begin(), input.end(),
                    [cfg](std::int32_t id) { return id < 0 || id >= cfg.vocab_size; }))
        throw std::invalid_argument("LongT5 source token ID is outside the model vocabulary");
    return {input.begin(), input.end()};
}

class Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    Pipeline(RuntimeConfig cfg, std::string_view tokenizer, std::unique_ptr<ITrtModule> encoder,
             std::unique_ptr<ITrtModule> decoder)
        : cfg_(cfg), tokenizer_(tokenizer), encoder_(std::move(encoder)),
          decoder_(std::move(decoder)) {
        validate_engines(*encoder_, *decoder_, cfg_);
        cache_.reserve(static_cast<std::size_t>(cfg_.decoder_layers) * 2);
        for (std::int32_t layer = 0; layer < cfg_.decoder_layers; ++layer) {
            for (const auto* role : {"k", "v"}) {
                const auto cross = tensor_name("cross", role, layer);
                decoder_->bind_external(cross, encoder_->device_ptr(cross));
                auto& lane = cache_.emplace_back(cfg_, decoder_->stream());
                decoder_->bind_external(tensor_name("cache", role, layer), lane.data.data());
                decoder_->bind_external(tensor_name("present", role, layer), lane.next.data());
            }
        }
    }

    const char* task() const noexcept override { return Conditional::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<Conditional>(*this, kConfig)};
    }

    internal::TextResult run(const internal::ConditionalTextGenerationRequest& request,
                             internal::ConfigView config) override {
        internal::validate_config(kConfig, config);
        const auto limit = internal::config_get<std::int64_t>(config, kConfig, "max_new_tokens")
                               .value_or(std::min(cfg_.target_limit, 128));
        if (limit < 0 || limit > cfg_.target_limit)
            throw internal::ConfigError("LongT5 output length exceeds decoder capacity");
        const auto top_k = internal::config_get<std::int64_t>(config, kConfig, "top_k").value();
        const auto temp = internal::config_get<double>(config, kConfig, "temperature").value();
        if ((top_k != 0 && top_k != 1) || temp != 1.0)
            throw internal::ConfigError("LongT5 supports greedy generation only");
        auto ids = source_tokens(request.source, tokenizer_, cfg_);
        if (limit == 0)
            return {};

        const std::lock_guard lock(mutex_);
        auto length = static_cast<std::int32_t>(ids.size());
        encode(ids, length);
        auto output = decode(length, static_cast<std::int32_t>(limit));
        return {tokenizer_.decode(output), std::move(output)};
    }

  private:
    void encode(std::vector<std::int32_t>& ids, std::int32_t length) {
        std::int32_t full_blocks = length / cfg_.global_block_size;
        ids.resize(static_cast<std::size_t>(cfg_.source_slots), cfg_.pad);
        const TensorMap inputs{
            {"input_ids", {ids.data(), {cfg_.source_slots}, DType::kInt32}},
            {"source_length", {&length, {1}, DType::kInt32}},
            {"full_blocks", {&full_blocks, {1}, DType::kInt32}},
        };
        try {
            encoder_->forward_async(inputs);
            encoder_->sync();
        } catch (...) {
            (void)cudaStreamSynchronize(encoder_->stream());
            throw;
        }
    }

    std::vector<std::int32_t> decode(std::int32_t length, std::int32_t limit) {
        auto token = cfg_.decoder_start;
        std::int32_t position = 0;
        const TensorMap inputs{
            {"token_id", {&token, {1}, DType::kInt32}},
            {"position", {&position, {1}, DType::kInt32}},
            {"source_length", {&length, {1}, DType::kInt32}},
        };
        std::vector<std::int32_t> output;
        output.reserve(static_cast<std::size_t>(limit));
        try {
            prepare_cache(cache_, *decoder_);
            for (; position < limit; ++position) {
                const auto tensors = decoder_->forward(inputs);
                const auto& values = tensors.at("logits");
                if (values.data == nullptr || values.dtype != DType::kFloat32 ||
                    values.shape != std::vector<std::int64_t>{1, cfg_.vocab_size})
                    throw std::runtime_error("LongT5 decoder returned malformed logits");
                const auto* logits = static_cast<const float*>(values.data);
                const auto* end = logits + cfg_.vocab_size;
                if (!std::all_of(logits, end, [](float value) { return std::isfinite(value); }))
                    throw std::runtime_error("LongT5 decoder returned non-finite logits");
                token = static_cast<std::int32_t>(std::max_element(logits, end) - logits);
                output.push_back(token);
                if (token == cfg_.eos || position + 1 == limit)
                    break;
                append_cache(cache_, *decoder_, position);
            }
        } catch (...) {
            (void)cudaStreamSynchronize(decoder_->stream());
            throw;
        }
        return output;
    }

    RuntimeConfig cfg_;
    Tokenizer tokenizer_;
    std::mutex mutex_;
    std::unique_ptr<ITrtModule> encoder_;
    std::vector<CacheLane> cache_;
    std::unique_ptr<ITrtModule> decoder_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("longt5 does not support --kv-cache-size");
    if (context.reader.info().task != Conditional::kTask)
        throw std::invalid_argument(
            "LongT5 requires a conditional text generation bundle with a fixed cache");
    const auto config = require_section(context.reader, "runtime.json");
    const auto tokenizer = require_section(context.reader, "tokenizer.json");
    auto encoder = load_engine(context, "encoder.plan", "LongT5 encoder");
    auto decoder = load_engine(context, "engine.plan", "LongT5 decoder");
    return new Pipeline(parse_runtime_config({config.data(), config.size()}),
                        {tokenizer.data(), tokenizer.size()}, std::move(encoder),
                        std::move(decoder));
}

} // namespace trtmc::longt5

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::longt5::create(context);
}

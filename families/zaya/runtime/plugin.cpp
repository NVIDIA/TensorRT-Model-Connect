/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zaya/runtime/greedy.h"
#include "families/zaya/runtime/tokenizer.h"
#include "families/zaya/runtime/unique_json.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::zaya {
namespace {

struct ModelConfig {
    std::int32_t length;
    std::int32_t layers;
    std::int32_t kv_width;
    std::int32_t conv_channels;
    std::int32_t conv_kernel_size;
    std::int32_t vocab;
    std::int32_t bos;
    std::int32_t eos;
};

std::int32_t integer(const nlohmann::json& value, int minimum, int maximum) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(minimum) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(maximum))
        throw std::invalid_argument("invalid Zaya runtime metadata integer");
    return value.get<std::int32_t>();
}

std::vector<char> read_section(const BundleReader& bundle, std::string_view name,
                               std::uint64_t maximum) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0 || section->length > maximum)
        throw std::invalid_argument("missing or invalid Zaya bundle section " + std::string(name));
    return bundle.read_section(name);
}

void require_tensor(const ITrtModule& engine, const std::string& name,
                    const std::vector<std::int64_t>& shape, DType dtype, bool output) {
    if ((output ? !engine.has_output(name) : !engine.has_input(name)) ||
        engine.tensor_shape(name) != shape || engine.tensor_dtype(name) != dtype)
        throw std::invalid_argument("invalid Zaya engine tensor " + name);
}

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class KvLayerCache {
  public:
    KvLayerCache(ITrtModule& engine, std::string name, std::int32_t length, std::int32_t width)
        : history_({length, width}, DType::kFloat32, engine.stream()),
          present_({1, width}, DType::kFloat32, engine.stream()), stream_(engine.stream()) {
        if (!history_.ok() || !present_.ok())
            throw std::runtime_error("Zaya KV cache allocation failed");
        engine.bind_external("cache_" + name, history_.data());
        engine.bind_external("present_" + name, present_.data());
    }

    void reset() {
        cuda_check(cudaMemsetAsync(history_.data(), 0, history_.nbytes(), stream_),
                   "zero Zaya KV cache");
    }

    void append(std::int32_t position) {
        auto* dst = static_cast<std::byte*>(history_.data()) + present_.nbytes() * position;
        cuda_check(cudaMemcpyAsync(dst, present_.data(), present_.nbytes(),
                                   cudaMemcpyDeviceToDevice, stream_),
                   "append Zaya KV cache row");
    }

  private:
    DeviceTensor history_, present_;
    cudaStream_t stream_;
};

class StateBuffer {
  public:
    StateBuffer(ITrtModule& engine, std::string name, const std::vector<std::int64_t>& shape)
        : state_(shape, DType::kFloat32, engine.stream()),
          next_(shape, DType::kFloat32, engine.stream()), stream_(engine.stream()) {
        if (!state_.ok() || !next_.ok())
            throw std::runtime_error("Zaya CCA state allocation failed");
        engine.bind_external("cache_" + name, state_.data());
        engine.bind_external("present_" + name, next_.data());
    }

    void reset() {
        cuda_check(cudaMemsetAsync(state_.data(), 0, state_.nbytes(), stream_),
                   "zero Zaya CCA state");
    }

    void advance() {
        cuda_check(cudaMemcpyAsync(state_.data(), next_.data(), state_.nbytes(),
                                   cudaMemcpyDeviceToDevice, stream_),
                   "advance Zaya CCA state");
    }

  private:
    DeviceTensor state_, next_;
    cudaStream_t stream_;
};

const internal::ConfigField kGenerationFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum generated tokens (default: up to 32 within the profile)"},
    {"temperature", internal::ConfigKind::F64, 1.0, "Zero selects greedy decoding"},
    {"top_k", internal::ConfigKind::I64, std::int64_t{1}, "This bundle supports greedy decoding"},
    {"do_sample", internal::ConfigKind::Bool, false, "Must be false"},
};

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::unique_ptr<Tokenizer> tokenizer,
             ModelConfig cfg)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), cfg_(cfg) {
        const std::size_t states_per_layer = cfg.conv_kernel_size > 0 ? 4 : 3;
        if (engine_->input_info().size() !=
                2 + static_cast<std::size_t>(cfg.layers) * states_per_layer ||
            engine_->output_info().size() !=
                1 + static_cast<std::size_t>(cfg.layers) * states_per_layer)
            throw std::invalid_argument("unexpected Zaya engine tensor count");
        require_tensor(*engine_, "token_id", {1}, DType::kInt32, false);
        require_tensor(*engine_, "position_id", {1}, DType::kInt32, false);
        require_tensor(*engine_, "logits", {1, cfg.vocab}, DType::kFloat32, true);

        const std::int32_t half_kv = cfg.kv_width / 2;
        kv_caches_.reserve(static_cast<std::size_t>(cfg.layers) * 2);
        cca_states_.reserve(static_cast<std::size_t>(cfg.layers) * (states_per_layer - 2));
        for (int layer = 0; layer < cfg.layers; ++layer) {
            const auto suffix = std::to_string(layer);
            for (const auto* kind : {"k_", "v_"}) {
                const auto name = std::string(kind) + suffix;
                require_tensor(*engine_, "cache_" + name, {cfg.length, cfg.kv_width},
                               DType::kFloat32, false);
                require_tensor(*engine_, "present_" + name, {1, cfg.kv_width}, DType::kFloat32,
                               true);
                kv_caches_.emplace_back(*engine_, name, cfg.length, cfg.kv_width);
            }
            if (cfg.conv_kernel_size > 0) {
                const auto cname = "conv_" + suffix;
                const std::vector<std::int64_t> cshape{cfg.conv_channels, cfg.conv_kernel_size};
                require_tensor(*engine_, "cache_" + cname, cshape, DType::kFloat32, false);
                require_tensor(*engine_, "present_" + cname, cshape, DType::kFloat32, true);
                cca_states_.emplace_back(*engine_, cname, cshape);
            }
            const auto vname = "vdel_" + suffix;
            const std::vector<std::int64_t> vshape{1, half_kv};
            require_tensor(*engine_, "cache_" + vname, vshape, DType::kFloat32, false);
            require_tensor(*engine_, "present_" + vname, vshape, DType::kFloat32, true);
            cca_states_.emplace_back(*engine_, vname, vshape);
        }
    }

    const char* task() const noexcept override { return "text_continuation"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, kGenerationFields)};
    }

    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView supplied) override {
        internal::validate_config(kGenerationFields, supplied);
        const auto requested =
            internal::config_get<std::int64_t>(supplied, kGenerationFields, "max_new_tokens");
        const auto budget = prefix_budget(cfg_.length, requested);
        const auto top_k =
            *internal::config_get<std::int64_t>(supplied, kGenerationFields, "top_k");
        const auto temperature =
            *internal::config_get<double>(supplied, kGenerationFields, "temperature");
        if (*internal::config_get<bool>(supplied, kGenerationFields, "do_sample") ||
            !std::isfinite(temperature) || temperature < 0 || top_k < 0 ||
            (top_k != 1 && temperature != 0))
            throw std::invalid_argument("Zaya supports greedy decoding only");

        const auto prefix = prefix_tokens(request.prefix, budget);
        const auto max_new = generation_limit(cfg_.length, prefix.size(), requested);
        std::lock_guard<std::mutex> lock(mutex_);
        struct StreamDrainGuard {
            cudaStream_t stream;
            bool active{true};
            ~StreamDrainGuard() {
                if (active)
                    (void)cudaStreamSynchronize(stream);
            }
        } drain_on_error{engine_->stream()};
        for (auto& cache : kv_caches_)
            cache.reset();
        for (auto& state : cca_states_)
            state.reset();
        using Clock = std::chrono::steady_clock;
        using Millis = std::chrono::duration<double, std::milli>;
        std::int32_t position = 0;
        std::int32_t next = 0;
        const auto prefill_start = Clock::now();
        for (const auto token : prefix)
            next = step(token, position++);
        cuda_check(cudaStreamSynchronize(engine_->stream()), "synchronize Zaya prefill stream");
        const auto prefill_end = Clock::now();
        TextResult result;
        result.prefill_ms = std::chrono::duration_cast<Millis>(prefill_end - prefill_start).count();
        result.decode_ms = 0.0;
        result.token_ids.push_back(next);
        if (next != cfg_.eos && max_new > 1) {
            const auto decode_start = Clock::now();
            for (std::int64_t i = 1; i < max_new; ++i) {
                next = step(next, position++);
                result.token_ids.push_back(next);
                if (next == cfg_.eos)
                    break;
            }
            cuda_check(cudaStreamSynchronize(engine_->stream()), "synchronize Zaya decode stream");
            const auto decode_end = Clock::now();
            result.decode_ms =
                std::chrono::duration_cast<Millis>(decode_end - decode_start).count();
        }
        drain_on_error.active = false;
        std::vector<std::int32_t> decode_ids = result.token_ids;
        if (!decode_ids.empty() && decode_ids.back() == cfg_.eos)
            decode_ids.pop_back();
        result.text = tokenizer_->decode(decode_ids);
        return result;
    }

  private:
    std::vector<std::int32_t> prefix_tokens(const internal::TextSource& prefix,
                                            std::size_t budget) const {
        if (const auto* text = std::get_if<std::string_view>(&prefix))
            return tokenizer_->encode(*text, budget);
        const auto tokens = std::get<Span<const std::int32_t>>(prefix);
        if (tokens.empty() || tokens.size() > budget)
            throw std::invalid_argument("Zaya requires a prefix within the token budget");
        for (const auto token : tokens)
            if (token < 0 || token >= tokenizer_->vocabulary_size())
                throw std::invalid_argument("Zaya prefix has an invalid token ID");
        return {tokens.begin(), tokens.end()};
    }

    std::int32_t step(std::int32_t token, std::int32_t position) {
        TensorMap inputs{{"token_id", Tensor{&token, {1}, DType::kInt32}},
                         {"position_id", Tensor{&position, {1}, DType::kInt32}}};
        const auto outputs = engine_->forward(inputs);
        const auto& logits = outputs.at("logits");
        if (!logits.data || logits.dtype != DType::kFloat32 ||
            logits.shape != std::vector<std::int64_t>{1, cfg_.vocab})
            throw std::runtime_error("invalid Zaya logits");
        const auto* begin = static_cast<const float*>(logits.data);
        const auto* end = begin + cfg_.vocab;
        if (!std::all_of(begin, end, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("nonfinite Zaya logits");
        for (auto& cache : kv_caches_)
            cache.append(position);
        for (auto& state : cca_states_)
            state.advance();
        return greedy_id(begin, tokenizer_->vocabulary_size());
    }

    std::unique_ptr<ITrtModule> engine_;
    std::unique_ptr<Tokenizer> tokenizer_;
    ModelConfig cfg_;
    std::vector<KvLayerCache> kv_caches_;
    std::vector<StateBuffer> cca_states_;
    std::mutex mutex_;
};

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("zaya does not support --kv-cache-size");
    if (context.reader.info().task != "text_continuation")
        throw std::invalid_argument("Zaya requires text continuation with a static KV profile");
    const auto raw = read_section(context.reader, "runtime.json", 4096);
    const auto json = parse_unique_json(std::string_view(raw.data(), raw.size()));
    if (!json.is_object() || json.size() != 8)
        throw std::invalid_argument("invalid Zaya runtime fields");
    const auto vocab = integer(json.at("vocab"), 256, 1 << 20);
    const auto kv_width = integer(json.at("kv_width"), 2, 65536);
    if (kv_width % 2 != 0)
        throw std::invalid_argument("Zaya kv_width must be even");
    const ModelConfig cfg{
        integer(json.at("length"), 2, 8192),
        integer(json.at("layers"), 1, 256),
        kv_width,
        integer(json.at("conv_channels"), 4, 131072),
        integer(json.at("conv_kernel_size"), 0, 30),
        vocab,
        integer(json.at("bos"), 0, vocab - 1),
        integer(json.at("eos"), 0, vocab - 1),
    };
    const auto tokenizer_data = read_section(context.reader, "tokenizer.json", 64ULL << 20);
    auto tokenizer = std::make_unique<Tokenizer>(
        std::string_view(tokenizer_data.data(), tokenizer_data.size()), cfg.vocab, cfg.bos);
    if (cfg.eos >= tokenizer->vocabulary_size())
        throw std::invalid_argument("Zaya EOS is outside the tokenizer vocabulary");
    const auto plan = read_section(context.reader, "engine.plan", 258ULL << 30);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("failed to load the Zaya TensorRT engine");
    return new Pipeline(std::move(engine), std::move(tokenizer), cfg);
}

} // namespace
} // namespace trtmc::zaya

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::zaya::create(context);
}

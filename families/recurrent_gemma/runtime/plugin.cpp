/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/recurrent_gemma/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::recurrent_gemma {
namespace {

using Clock = std::chrono::steady_clock;
namespace api = trtmc::internal;

constexpr std::size_t kMaxPromptBytes = 64 * 1024;

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::string section_text(const BundleReader& bundle, const std::string& name, std::size_t limit) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0 || section->length > limit)
        throw std::invalid_argument("Missing or oversized RecurrentGemma section: " + name);
    const auto bytes = bundle.read_section(name);
    return {bytes.begin(), bytes.end()};
}

struct Layout {
    int capacity;
    int vocab;
    int hidden;
    int window;
    int kv_heads;
    int head_dim;
    int conv_width;
    int layers;
    int bos;
    int eos;
    int pad;
};

Layout read_layout(const BundleReader& bundle) {
    const auto bytes = section_text(bundle, "runtime.json", 4096);
    if (bytes.find('\0') != std::string::npos)
        throw std::invalid_argument("RecurrentGemma runtime.json contains a NUL byte");
    const auto data = nlohmann::json::parse(bytes);
    if (!data.is_object() || data.size() != 12)
        throw std::invalid_argument("Unexpected RecurrentGemma runtime.json fields");
    const auto integer = [&data](const char* key, int lo, int hi) {
        const auto& field = data.at(key);
        if (!field.is_number_unsigned() ||
            field.get<std::uint64_t>() < static_cast<std::uint64_t>(lo) ||
            field.get<std::uint64_t>() > static_cast<std::uint64_t>(hi))
            throw std::invalid_argument(std::string("Invalid RecurrentGemma runtime field: ") +
                                        key);
        return field.get<int>();
    };
    (void)integer("version", 1, 1);
    const int capacity = integer("max_sequence_length", 2, 8192);
    const int vocab = integer("vocab", 4, 262144);
    Layout layout{
        capacity,
        vocab,
        integer("hidden", 4, 8192),
        integer("window", 1, capacity),
        integer("kv_heads", 1, 64),
        integer("head_dim", 4, 512),
        integer("conv_width", 2, 16),
        integer("layers", 3, 64),
        integer("bos", 0, vocab - 1),
        integer("eos", 0, vocab - 1),
        integer("pad", 0, vocab - 1),
    };
    if (layout.hidden % (layout.kv_heads * layout.head_dim) != 0 || layout.head_dim % 4 != 0 ||
        layout.bos == layout.eos || layout.bos == layout.pad || layout.eos == layout.pad)
        throw std::invalid_argument("Inconsistent RecurrentGemma dimensions or special IDs");
    return layout;
}

struct State {
    std::string input;
    std::string output;
    std::array<DeviceTensor, 2> buffers;
};

void require_port(const ITrtModule& module, const std::string& name, bool input,
                  const std::vector<std::int64_t>& shape, DType dtype) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::invalid_argument("Unexpected RecurrentGemma engine binding: " + name);
}

Span<const api::ConfigField> fields() {
    using api::ConfigKind;
    using api::ConfigValue;
    static const api::ConfigField definitions[]{
        {"max_new_tokens", ConfigKind::I64, ConfigValue{std::int64_t{16}},
         "Maximum generated tokens"},
        {"top_k", ConfigKind::I64, ConfigValue{std::int64_t{1}}, "Greedy cutoff (one)"},
        {"temperature", ConfigKind::F64, ConfigValue{1.0}, "Temperature for greedy decoding"},
        {"use_chat_template", ConfigKind::Bool, ConfigValue{false},
         "Wrap a string as a single RecurrentGemma chat turn"},
        {"eos_token_id", ConfigKind::I64, ConfigValue{std::int64_t{-1}},
         "EOS override; -1 selects the checkpoint ID"},
    };
    return definitions;
}

struct Generation {
    std::int64_t limit;
    std::int32_t stop_id;
    bool chat;
};

Generation generation_options(api::ConfigView supplied, const Layout& layout) {
    api::validate_config(fields(), supplied);
    const auto limit = api::config_get<std::int64_t>(supplied, fields(), "max_new_tokens").value();
    const auto top_k = api::config_get<std::int64_t>(supplied, fields(), "top_k").value();
    const auto temperature = api::config_get<double>(supplied, fields(), "temperature").value();
    const auto chat = api::config_get<bool>(supplied, fields(), "use_chat_template").value();
    const auto eos = api::config_get<std::int64_t>(supplied, fields(), "eos_token_id").value();
    if (limit < 0 || limit >= layout.capacity || top_k != 1 || !std::isfinite(temperature) ||
        temperature < 0 || eos < -1 || eos >= layout.vocab)
        throw api::ConfigError("RecurrentGemma requires a bounded greedy generation request");
    return {limit, eos < 0 ? layout.eos : static_cast<std::int32_t>(eos), chat};
}

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(const FamilyContext& context, Layout layout)
        : layout_(layout),
          tokenizer_(section_text(context.reader, "tokenizer.model", 16 * 1024 * 1024),
                     layout.vocab, layout.bos, layout.eos, layout.pad) {
        const auto plan = context.reader.read_section("engine.plan");
        if (plan.empty())
            throw std::invalid_argument("Missing RecurrentGemma engine.plan");
        module_ = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module_ || !module_->ok())
            throw std::runtime_error("Cannot load RecurrentGemma engine");
        validate_ports();
        for (int layer = 0; layer < layout_.layers; ++layer) {
            const auto suffix = "_" + std::to_string(layer);
            if (layer % 3 == 2) {
                const std::vector<std::int64_t> shape{layout_.kv_heads, layout_.window,
                                                      layout_.head_dim};
                add_state("key" + suffix, shape, DType::kBFloat16);
                add_state("value" + suffix, shape, DType::kBFloat16);
            } else {
                add_state("conv" + suffix, {layout_.conv_width - 1, layout_.hidden},
                          DType::kBFloat16);
                add_state("rnn" + suffix, {1, layout_.hidden}, DType::kFloat32);
            }
        }
    }

    const char* task() const noexcept override { return ITextContinuation::kTask.data(); }

    std::vector<api::TaskInstance> task_bindings() override {
        return {api::bind<api::ITextContinuation>(*this, fields())};
    }

    TextResult run(const api::TextContinuationRequest& request, api::ConfigView supplied) override {
        const auto [limit, stop_id, chat] = generation_options(supplied, layout_);

        const std::lock_guard<std::mutex> lock(mutex_);
        if (!usable_)
            throw std::runtime_error("RecurrentGemma engine needs to be reloaded");
        const auto budget = static_cast<std::size_t>(layout_.capacity - limit);
        const auto prefix = encode_prefix(request.prefix, chat, budget);
        if (limit == 0)
            return {};

        TextResult result;
        std::vector<float> logits(static_cast<std::size_t>(layout_.vocab));
        const auto start = Clock::now();
        int position = 0;
        try {
            for (auto& state : states_) {
                auto& buffer = state.buffers[0];
                cuda_check(cudaMemsetAsync(buffer.data(), 0, buffer.nbytes(), module_->stream()),
                           "Reset RecurrentGemma state");
            }
            for (const auto token : prefix) {
                step(token, position,
                     position + 1 == static_cast<int>(prefix.size()) ? &logits : nullptr);
                ++position;
            }
            const auto prefill_end = Clock::now();
            for (std::int64_t index = 0; index < limit; ++index) {
                if (!std::all_of(logits.begin(), logits.end(),
                                 [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("RecurrentGemma produced nonfinite logits");
                const auto next = static_cast<std::int32_t>(
                    std::max_element(logits.begin(), logits.end()) - logits.begin());
                result.token_ids.push_back(next);
                if (next == stop_id || index + 1 == limit)
                    break;
                step(next, position++, &logits);
            }
            const auto done = Clock::now();
            result.prefill_ms =
                std::chrono::duration<double, std::milli>(prefill_end - start).count();
            result.decode_ms =
                std::chrono::duration<double, std::milli>(done - prefill_end).count();
        } catch (...) {
            usable_ = false;
            (void)cudaStreamSynchronize(module_->stream());
            throw;
        }
        result.text = tokenizer_.decode(result.token_ids);
        return result;
    }

  private:
    void validate_ports() const {
        const auto count = 2 * static_cast<std::size_t>(layout_.layers);
        if (module_->input_info().size() != count + 2 || module_->output_info().size() != count + 1)
            throw std::invalid_argument(
                "RecurrentGemma engine binding count disagrees with layout");
        require_port(*module_, "token", true, {1}, DType::kInt32);
        require_port(*module_, "position", true, {1}, DType::kInt32);
        require_port(*module_, "logits", false, {1, layout_.vocab}, DType::kFloat32);
    }

    void add_state(const std::string& name, const std::vector<std::int64_t>& shape, DType dtype) {
        const std::string next = "next_" + name;
        require_port(*module_, name, true, shape, dtype);
        require_port(*module_, next, false, shape, dtype);
        DeviceTensor first(shape, dtype, module_->stream());
        DeviceTensor second(shape, dtype, module_->stream());
        if (!first.ok() || !second.ok())
            throw std::runtime_error("Cannot allocate RecurrentGemma device state");
        states_.push_back({name, next, {std::move(first), std::move(second)}});
    }

    std::vector<std::int32_t> encode_prefix(api::TextSource source, bool chat,
                                            std::size_t budget) const {
        std::vector<std::int32_t> ids;
        if (const auto* string = std::get_if<std::string_view>(&source)) {
            if (string->size() > kMaxPromptBytes)
                throw api::ConfigError("RecurrentGemma prompt exceeds 64 KiB");
            ids = tokenizer_.encode(*string, chat);
        } else {
            const auto span = std::get<Span<const std::int32_t>>(source);
            if (chat || span.size() > budget || (!span.empty() && !span.data()))
                throw api::ConfigError("Invalid RecurrentGemma token prefix");
            if (!span.empty())
                ids.assign(span.begin(), span.end());
        }
        if (ids.empty() || ids.size() > budget ||
            std::any_of(ids.begin(), ids.end(),
                        [this](auto id) { return id < 0 || id >= layout_.vocab; }))
            throw api::ConfigError(
                "RecurrentGemma prefix exceeds capacity or contains invalid IDs");
        return ids;
    }

    void step(std::int32_t token, std::int32_t position, std::vector<float>* logits) {
        const auto stream = module_->stream();
        step_values_ = {token, position};
        cuda_check(cudaMemcpyAsync(module_->device_ptr("token"), &step_values_[0], sizeof(token),
                                   cudaMemcpyHostToDevice, stream),
                   "Upload RecurrentGemma token");
        cuda_check(cudaMemcpyAsync(module_->device_ptr("position"), &step_values_[1],
                                   sizeof(position), cudaMemcpyHostToDevice, stream),
                   "Upload RecurrentGemma position");
        const std::size_t current = position % 2;
        for (auto& state : states_) {
            module_->bind_external(state.input, state.buffers[current].data());
            module_->bind_external(state.output, state.buffers[1 - current].data());
        }
        module_->forward_device_async({});
        if (logits)
            cuda_check(cudaMemcpyAsync(logits->data(), module_->device_ptr("logits"),
                                       logits->size() * sizeof(float), cudaMemcpyDeviceToHost,
                                       stream),
                       "Read RecurrentGemma logits");
        module_->sync();
    }

    Layout layout_;
    Tokenizer tokenizer_;
    std::vector<State> states_;
    std::unique_ptr<ITrtModule> module_;
    std::mutex mutex_;
    std::array<std::int32_t, 2> step_values_{};
    bool usable_{true};
};

} // namespace
} // namespace trtmc::recurrent_gemma

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("recurrent_gemma does not support --kv-cache-size");
    return new trtmc::recurrent_gemma::Pipeline(
        context, trtmc::recurrent_gemma::read_layout(context.reader));
}

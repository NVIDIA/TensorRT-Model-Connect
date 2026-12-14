/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xlstm/runtime/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace trtmc::xlstm {
namespace {

using Clock = std::chrono::steady_clock;
using Shape = std::vector<std::int64_t>;

constexpr internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum number of generated tokens."},
};

void require_binding(const ITrtModule& engine, const std::string& name, bool input,
                     const Shape& shape, DType type = DType::kFloat32) {
    const auto exists = input ? engine.has_input(name) : engine.has_output(name);
    if (!exists || engine.tensor_shape(name) != shape || engine.tensor_dtype(name) != type)
        throw std::invalid_argument("xlstm invalid TensorRT binding: " + name);
}

double milliseconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, Tokenizer tokenizer, Config config)
    : tokenizer_(std::move(tokenizer)), config_(config), engine_(std::move(engine)) {
    if (!engine_ || !engine_->ok() || config_.layers <= 0 || config_.heads <= 0 ||
        config_.query_head <= 0 || config_.value_head <= 0 || config_.vocab <= 0 ||
        config_.max_sequence_length < 2 || config_.bos < 0 || config_.bos >= config_.vocab ||
        config_.eos < 0 || config_.eos >= config_.vocab)
        throw std::invalid_argument("xlstm invalid recurrent model configuration");

    const auto slots = static_cast<std::size_t>(config_.layers) * 3;
    if (engine_->input_info().size() != slots + 1 || engine_->output_info().size() != slots + 1)
        throw std::invalid_argument("xlstm recurrent plan has the wrong number of bindings");
    require_binding(*engine_, "token_id", true, {1}, DType::kInt32);
    require_binding(*engine_, "logits", false, {1, config_.vocab});
    const std::array<Shape, 3> shapes{{
        {config_.heads, config_.query_head, config_.value_head},
        {config_.heads, config_.query_head, 1},
        {config_.heads, 1, 1},
    }};
    const std::array<std::string, 3> names{"c_", "n_", "m_"};
    states_.reserve(slots);
    for (std::int32_t layer = 0; layer < config_.layers; ++layer) {
        for (std::size_t kind = 0; kind < shapes.size(); ++kind) {
            const auto input = names[kind] + std::to_string(layer);
            const auto output = "present_" + input;
            const auto& shape = shapes[kind];
            require_binding(*engine_, input, true, shape);
            require_binding(*engine_, output, false, shape);
            const auto stream = engine_->stream();
            StateBinding state{input,
                               output,
                               {
                                   DeviceTensor(shape, DType::kFloat32, stream),
                                   DeviceTensor(shape, DType::kFloat32, stream),
                               }};
            if (!state.banks[0].ok() || !state.banks[1].ok())
                throw std::runtime_error("xlstm could not allocate recurrent state");
            states_.push_back(std::move(state));
        }
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, kFields)};
}

std::vector<std::int32_t> Pipeline::prefix_ids(const internal::TextSource& prefix) const {
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&prefix)) {
        constexpr std::size_t kMaxPromptBytes = 64 * 1024;
        if (text->size() > kMaxPromptBytes)
            throw std::invalid_argument("xlstm prefix exceeds the byte limit");
        ids = tokenizer_.encode(*text);
        if (config_.prepend_bos)
            ids.insert(ids.begin(), config_.bos);
    } else {
        const auto raw = std::get<Span<const std::int32_t>>(prefix);
        if (raw.size() >= static_cast<std::size_t>(config_.max_sequence_length))
            throw std::invalid_argument("xlstm prefix exceeds the sequence capacity");
        if (!raw.empty())
            ids.assign(raw.begin(), raw.end());
    }
    if (ids.empty())
        ids.push_back(config_.bos);
    if (std::any_of(ids.begin(), ids.end(),
                    [this](std::int32_t id) { return id < 0 || id >= config_.vocab; }))
        throw std::invalid_argument("xlstm prefix contains an out-of-range token ID");
    return ids;
}

const float* Pipeline::step(std::int32_t token, std::size_t bank) {
    for (auto& state : states_) {
        engine_->bind_external(state.input, state.banks[bank].data());
        engine_->bind_external(state.output, state.banks[1 - bank].data());
    }
    Tensor input;
    input.data = &token;
    input.shape = {1};
    input.dtype = DType::kInt32;
    const auto outputs = engine_->forward({{"token_id", input}});
    const auto& logits = outputs.at("logits");
    if (!logits.data || logits.dtype != DType::kFloat32 || logits.shape != Shape{1, config_.vocab})
        throw std::runtime_error("xlstm received invalid logits from the recurrent plan");
    return static_cast<const float*>(logits.data);
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView view) {
    internal::validate_config(kFields, view);
    const auto limit = internal::config_get<std::int64_t>(view, kFields, "max_new_tokens")
                           .value_or(std::min(16, config_.max_sequence_length - 1));
    const auto ids = prefix_ids(request.prefix);
    if (limit < 1 || limit >= config_.max_sequence_length ||
        ids.size() > static_cast<std::size_t>(config_.max_sequence_length - limit))
        throw std::invalid_argument("xlstm prefix and continuation exceed the sequence capacity");

    const std::lock_guard<std::mutex> lock(mutex_);
    if (!engine_->ok())
        throw std::runtime_error("xlstm engine is unusable; reload the bundle");
    const auto setup_start = Clock::now();
    for (auto& state : states_) {
        const auto status =
            cudaMemsetAsync(state.banks[0].data(), 0, state.banks[0].nbytes(), engine_->stream());
        if (status != cudaSuccess) {
            engine_->sync();
            throw std::runtime_error(std::string("xlstm state reset failed: ") +
                                     cudaGetErrorString(status));
        }
    }
    engine_->sync();
    const auto prefill_start = Clock::now();
    const float* logits = nullptr;
    std::size_t bank = 0;
    for (const auto token : ids) {
        logits = step(token, bank);
        bank = 1 - bank;
    }
    const auto decode_start = Clock::now();
    std::vector<std::int32_t> generated;
    generated.reserve(static_cast<std::size_t>(limit));
    for (std::int64_t i = 0; i < limit; ++i) {
        if (!std::all_of(logits, logits + config_.vocab, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("xlstm generated nonfinite logits");
        const auto next =
            static_cast<std::int32_t>(std::max_element(logits, logits + config_.vocab) - logits);
        generated.push_back(next);
        if (next == config_.eos || i + 1 == limit)
            break;
        logits = step(next, bank);
        bank = 1 - bank;
    }
    const auto stop = Clock::now();
    auto text = tokenizer_.decode(generated);
    TextResult result(std::move(text), std::move(generated),
                      milliseconds(prefill_start, decode_start), milliseconds(decode_start, stop));
    result.setup_ms = milliseconds(setup_start, prefill_start);
    return result;
}

} // namespace trtmc::xlstm

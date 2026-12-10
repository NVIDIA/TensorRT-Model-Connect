/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mamba2/runtime/json.h"
#include "families/mamba2/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <mutex>
#include <optional>

namespace trtmc::mamba2 {
namespace {

using Id = std::int32_t;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

struct Config {
    Id layers;
    Id conv_width;
    Id kernel;
    Id inner;
    Id state;
    Id vocab;
    Id capacity;
    std::vector<Id> eos;
};

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Greedy token limit"},
};

std::vector<char> read_section(const BundleReader& reader, const char* key, std::uint64_t maximum) {
    const auto* entry = reader.find_section(key);
    if (entry == nullptr || entry->length == 0 || entry->length > maximum)
        throw std::invalid_argument(std::string("Invalid Mamba-2 bundle section: ") + key);
    return reader.read_section(key);
}

Config read_config(const BundleReader& reader) {
    const auto bytes = read_section(reader, "runtime.json", 4096);
    const Json fields = parse_no_duplicates(std::string_view(bytes.data(), bytes.size()));
    if (!fields.is_object() || fields.size() != 9)
        throw std::invalid_argument("Invalid Mamba-2 runtime configuration");
    const auto field = [&fields](const char* name, Id minimum, Id maximum) {
        const auto& value = fields.at(name);
        if (!value.is_number_unsigned() ||
            value.get<std::uint64_t>() > static_cast<unsigned>(maximum) ||
            value.get<std::uint64_t>() < static_cast<unsigned>(minimum))
            throw std::invalid_argument(std::string("Invalid Mamba-2 runtime field: ") + name);
        return value.get<Id>();
    };
    field("schema", 1, 1);
    const auto vocab = field("vocab", 2, 262144);
    const auto& stops = fields.at("eos");
    if (!stops.is_array() || stops.empty() || stops.size() > 128)
        throw std::invalid_argument("Invalid Mamba-2 stop IDs");
    std::vector<Id> eos;
    for (const auto& stop : stops) {
        if (!stop.is_number_unsigned() || stop.get<std::uint64_t>() >= static_cast<unsigned>(vocab))
            throw std::invalid_argument("Invalid Mamba-2 stop ID");
        eos.push_back(stop.get<Id>());
    }
    std::sort(eos.begin(), eos.end());
    if (std::adjacent_find(eos.begin(), eos.end()) != eos.end())
        throw std::invalid_argument("Duplicate Mamba-2 stop ID");
    Config config{field("layers", 1, 128),     field("conv_width", 1, 81920),
                  field("kernel", 2, 16),      field("inner", 1, 16384),
                  field("state", 1, 256),      vocab,
                  field("capacity", 2, 65536), std::move(eos)};
    const auto state_elements = (std::int64_t{config.conv_width} * config.kernel +
                                 std::int64_t{config.inner} * config.state) *
                                config.layers;
    if (state_elements > (32LL << 20))
        throw std::invalid_argument("Mamba-2 state exceeds the runtime memory limit");
    return config;
}

void validate_tensor(const ITrtModule& decoder, bool input, const std::string& name, DType dtype,
                     const std::vector<std::int64_t>& shape) {
    if (!(input ? decoder.has_input(name) : decoder.has_output(name)) ||
        decoder.tensor_dtype(name) != dtype || decoder.tensor_shape(name) != shape)
        throw std::invalid_argument("Invalid Mamba-2 engine tensor: " + name);
}

struct State {
    std::string input_name;
    std::string output_name;
    DeviceTensor first;
    DeviceTensor second;
};

void check_cuda(cudaError_t status, cudaStream_t stream) {
    if (status != cudaSuccess) {
        (void)cudaStreamSynchronize(stream);
        throw std::runtime_error(std::string("Mamba-2 state reset failed: ") +
                                 cudaGetErrorString(status));
    }
}

class Model final : public internal::IModel, public internal::ITextContinuation {
  public:
    Model(Config config, Tokenizer tokenizer, std::unique_ptr<ITrtModule> decoder)
        : config_(config), tokenizer_(std::move(tokenizer)), decoder_(std::move(decoder)) {
        if (decoder_->input_info().size() != static_cast<std::size_t>(config.layers) * 2 + 1 ||
            decoder_->output_info().size() != static_cast<std::size_t>(config.layers) * 2 + 1)
            throw std::invalid_argument("Invalid Mamba-2 engine binding count");
        validate_tensor(*decoder_, true, "token_id", DType::kInt32, {1});
        validate_tensor(*decoder_, false, "logits", DType::kFloat32, {1, config.vocab});
        states_.reserve(static_cast<std::size_t>(config.layers) * 2);
        for (Id layer = 0; layer < config.layers; ++layer) {
            add_state("conv", layer, {config.conv_width, config.kernel});
            add_state("ssm", layer, {config.inner, config.state});
        }
    }

    const char* task() const noexcept override { return "text_continuation"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, kFields)};
    }

    internal::TextResult run(const internal::TextContinuationRequest& request,
                             internal::ConfigView supplied) override {
        const auto setup_start = Clock::now();
        internal::validate_config(kFields, supplied);
        const auto wanted = internal::config_get<std::int64_t>(supplied, kFields, "max_new_tokens");
        if (wanted && (*wanted < 1 || *wanted >= config_.capacity))
            throw std::invalid_argument("Mamba-2 max_new_tokens must leave room for a prefix");
        const auto budget = static_cast<std::size_t>(config_.capacity - wanted.value_or(1));

        std::vector<Id> prefix;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
            prefix = tokenizer_.encode(*text, budget);
        } else {
            const auto tokens = std::get<Span<const Id>>(request.prefix);
            if (tokens.size() > budget)
                throw std::invalid_argument("Mamba-2 prefix exceeds the token budget");
            prefix.assign(tokens.begin(), tokens.end());
        }
        if (prefix.empty() || std::any_of(prefix.begin(), prefix.end(),
                                          [this](Id id) { return id < 0 || id >= config_.vocab; }))
            throw std::invalid_argument("Mamba-2 requires a nonempty, in-range prefix");
        const auto count = wanted.value_or(std::min<std::int64_t>(
            32, config_.capacity - static_cast<std::int64_t>(prefix.size())));

        const std::lock_guard<std::mutex> lock(mutex_);
        const auto stream = decoder_->stream();
        for (auto& state : states_)
            check_cuda(cudaMemsetAsync(state.first.data(), 0, state.first.nbytes(), stream),
                       stream);
        const auto prefill_start = Clock::now();
        bool swap = false;
        Id next = 0;
        for (const auto id : prefix) {
            next = step(id, swap);
            swap = !swap;
        }
        const auto decode_start = Clock::now();
        std::vector<Id> generated;
        generated.reserve(static_cast<std::size_t>(count));
        for (std::int64_t i = 0; i < count; ++i) {
            generated.push_back(next);
            if (std::binary_search(config_.eos.begin(), config_.eos.end(), next) || i + 1 == count)
                break;
            next = step(next, swap);
            swap = !swap;
        }
        const auto done = Clock::now();
        auto text = tokenizer_.decode(generated);
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        internal::TextResult result(std::move(text), std::move(generated),
                                    ms(prefill_start, decode_start), ms(decode_start, done));
        result.setup_ms = ms(setup_start, prefill_start);
        return result;
    }

  private:
    void add_state(const std::string& kind, Id layer, const std::vector<std::int64_t>& shape) {
        auto input = kind + "_in_" + std::to_string(layer);
        auto output = kind + "_out_" + std::to_string(layer);
        validate_tensor(*decoder_, true, input, DType::kFloat32, shape);
        validate_tensor(*decoder_, false, output, DType::kFloat32, shape);
        const auto stream = decoder_->stream();
        State state{std::move(input), std::move(output),
                    DeviceTensor(shape, DType::kFloat32, stream),
                    DeviceTensor(shape, DType::kFloat32, stream)};
        if (!state.first.ok() || !state.second.ok())
            throw std::runtime_error("Mamba-2 could not allocate recurrent state");
        states_.push_back(std::move(state));
    }

    Id step(Id id, bool swap) {
        for (auto& state : states_) {
            decoder_->bind_external(state.input_name, (swap ? state.second : state.first).data());
            decoder_->bind_external(state.output_name, (swap ? state.first : state.second).data());
        }
        const auto output = decoder_->forward({{"token_id", Tensor{&id, {1}, DType::kInt32}}});
        const auto it = output.find("logits");
        if (it == output.end() || it->second.data == nullptr ||
            it->second.dtype != DType::kFloat32 ||
            it->second.shape != std::vector<std::int64_t>{1, config_.vocab})
            throw std::runtime_error("Invalid Mamba-2 logits output");
        const auto* values = static_cast<const float*>(it->second.data);
        const auto* end = values + config_.vocab;
        if (std::any_of(values, end, [](float v) { return !std::isfinite(v); }))
            throw std::runtime_error("Mamba-2 logits contain a nonfinite value");
        return static_cast<Id>(std::max_element(values, end) - values);
    }

    Config config_;
    Tokenizer tokenizer_;
    // The decoder owns the stream used by the state buffers.
    std::unique_ptr<ITrtModule> decoder_;
    std::vector<State> states_;
    std::mutex mutex_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mamba2 does not support --kv-cache-size");
    if (context.reader.info().task != "text_continuation" ||
        std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument(
            "Mamba-2 requires TensorRT text_continuation with fixed states");
    const auto config = read_config(context.reader);
    const auto tokenizer_json = read_section(context.reader, "tokenizer.json", 64ULL << 20);
    Tokenizer tokenizer(std::string_view(tokenizer_json.data(), tokenizer_json.size()),
                        config.vocab);
    if (config.eos.back() >= tokenizer.vocab_size())
        throw std::invalid_argument("Mamba-2 EOS is outside the tokenizer vocabulary");
    const auto plan = read_section(context.reader, "decoder.plan", 8ULL << 30);
    auto decoder = context.backend.create_module(plan.data(), plan.size(), {});
    if (!decoder || !decoder->ok())
        throw std::runtime_error("Mamba-2 decoder engine could not load");
    return new Model(config, std::move(tokenizer), std::move(decoder));
}

} // namespace trtmc::mamba2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::mamba2::create(context);
}

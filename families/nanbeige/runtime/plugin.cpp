/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/nanbeige/runtime/greedy.h"
#include "families/nanbeige/runtime/json.h"
#include "families/nanbeige/runtime/kv_cache.h"
#include "families/nanbeige/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::nanbeige {
namespace {

using Id = std::int32_t;
using Json = nlohmann::json;

struct RuntimeConfig {
    Id vocab;
    Id kv_layers;
    Id kv_heads;
    Id head_dim;
    Id capacity;
    Id chunk;
    Id bos;
    Id eos;
};

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum generated tokens (default: min(32, capacity - prefix_token_count))"},
};

std::vector<char> section(const BundleReader& reader, const char* name, std::uint64_t bound) {
    const auto* entry = reader.find_section(name);
    if (entry == nullptr || entry->length == 0 || entry->length > bound)
        throw std::runtime_error(std::string("Invalid Nanbeige bundle section ") + name);
    return reader.read_section(name);
}

Id integer(const Json& values, const char* name, Id min, Id max) {
    const auto& value = values.at(name);
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(min) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(max))
        throw std::invalid_argument(std::string("Invalid Nanbeige runtime field ") + name);
    return value.get<Id>();
}

RuntimeConfig read_config(const BundleReader& reader) {
    const auto raw = section(reader, "runtime.json", 4096);
    const auto values = parse_no_duplicates(std::string_view(raw.data(), raw.size()));
    if (!values.is_object() || values.size() != 8)
        throw std::invalid_argument("Invalid Nanbeige runtime configuration");
    const auto vocab = integer(values, "vocab_size", 1, 262144);
    const auto kv_layers = integer(values, "kv_layers", 1, 256);
    const auto kv_heads = integer(values, "kv_heads", 1, 256);
    const auto head_dim = integer(values, "head_dim", 2, 512);
    if (head_dim % 2 != 0)
        throw std::invalid_argument("Invalid Nanbeige runtime field head_dim");
    const auto capacity = integer(values, "capacity", 2, 4096);
    const auto expected_chunk = std::min<Id>(64, capacity);
    const auto chunk = integer(values, "chunk", expected_chunk, expected_chunk);
    const auto bos = integer(values, "bos", 0, vocab - 1);
    const auto eos = integer(values, "eos", 0, vocab - 1);
    return RuntimeConfig{vocab, kv_layers, kv_heads, head_dim, capacity, chunk, bos, eos};
}

void require_tensor(const ITrtModule& module, const std::string& name, bool input, DType dtype,
                    const std::vector<std::int64_t>& shape) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::runtime_error("Nanbeige engine tensor mismatch: " + name);
}

void validate_engine(const RuntimeConfig& cfg, const ITrtModule& module, Id tokens) {
    const auto kv_tensors = static_cast<std::size_t>(cfg.kv_layers) * 2;
    if (module.input_info().size() != kv_tensors + 5 ||
        module.output_info().size() != kv_tensors + 1 || module.optimization_profile_count() != 2)
        throw std::runtime_error("Nanbeige engine tensor inventory or profile count is invalid");
    for (const auto* name : {"cache_write_indices", "key_value_lengths"})
        require_tensor(module, name, true, DType::kInt32, {1});
    for (const auto* name : {"token_id", "position_id", "key_positions"}) {
        if (!module.has_input(name) || module.tensor_dtype(name) != DType::kInt32 ||
            !module.input_is_dynamic(name) || module.input_rank(name) != 1)
            throw std::runtime_error(std::string("Nanbeige requires dynamic rank-one input: ") +
                                     name);
        const auto maximum = std::string_view(name) == "key_positions" ? cfg.capacity : tokens;
        if (module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin) !=
                std::vector<std::int64_t>{1} ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax) !=
                std::vector<std::int64_t>{maximum})
            throw std::runtime_error(std::string("Nanbeige engine profile mismatch: ") + name);
    }
    require_tensor(module, "logits", false, DType::kFloat32, {1, cfg.vocab});

    const std::vector<std::int64_t> kv_shape{1, cfg.kv_heads, cfg.capacity, cfg.head_dim};
    for (Id l = 0; l < cfg.kv_layers; ++l) {
        const auto suffix = std::to_string(l);
        for (const auto* kind : {"k_", "v_"}) {
            require_tensor(module, std::string("cache_") + kind + suffix, true, DType::kBFloat16,
                           kv_shape);
            require_tensor(module, std::string("present_") + kind + suffix, false, DType::kBFloat16,
                           kv_shape);
        }
    }
}

class Model final : public internal::IModel, public internal::ITextContinuation {
  public:
    Model(RuntimeConfig config, std::unique_ptr<Tokenizer> tokenizer,
          BackendDualProfileModules modules, std::unique_ptr<KvCache> cache)
        : config_(config), tokenizer_(std::move(tokenizer)), modules_(std::move(modules)),
          cache_(std::move(cache)) {}

    const char* task() const noexcept override { return "text_continuation"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, kFields)};
    }

    internal::TextResult run(const internal::TextContinuationRequest& request,
                             internal::ConfigView supplied) override {
        using Clock = std::chrono::steady_clock;
        const auto t_setup_start = Clock::now();
        internal::validate_config(kFields, supplied);
        const auto supplied_count =
            internal::config_get<std::int64_t>(supplied, kFields, "max_new_tokens");
        if (supplied_count && (*supplied_count < 1 || *supplied_count >= config_.capacity))
            throw std::invalid_argument("Nanbeige max_new_tokens is outside the profile");
        const auto budget = static_cast<std::size_t>(
            supplied_count ? config_.capacity - *supplied_count : config_.capacity - 1);

        std::vector<Id> input;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
            input = tokenizer_->encode(*text, budget, true);
        } else {
            const auto tokens = std::get<Span<const Id>>(request.prefix);
            if (tokens.size() > budget)
                throw std::invalid_argument("Nanbeige prefix exceeds the token budget");
            input.assign(tokens.begin(), tokens.end());
        }
        if (input.empty() || std::any_of(input.begin(), input.end(),
                                         [&](Id id) { return id < 0 || id >= config_.vocab; }))
            throw std::invalid_argument("Nanbeige requires a nonempty, in-range prefix");
        const auto count = supplied_count.value_or(
            std::min<std::int64_t>(32, static_cast<std::int64_t>(config_.capacity) -
                                           static_cast<std::int64_t>(input.size())));

        const std::lock_guard<std::mutex> lock(mutex_);
        if (!modules_.prefill->ok() || !modules_.decode->ok())
            throw std::runtime_error(
                "Nanbeige TensorRT execution state is unusable after a previous failure");
        cache_->reset();
        const auto t_prefill_start = Clock::now();

        Id next = 0;
        for (Id offset = 0, length = static_cast<Id>(input.size()); offset < length;) {
            const Id chunk = std::min(config_.chunk, length - offset);
            next = step(*modules_.prefill, input.data() + offset, chunk);
            offset += chunk;
        }
        const auto t_decode_start = Clock::now();

        std::vector<Id> generated;
        generated.reserve(static_cast<std::size_t>(count));
        for (std::int64_t i = 0; i < count; ++i) {
            generated.push_back(next);
            if (next == config_.eos || i + 1 == count)
                break;
            next = step(*modules_.decode, &next, 1);
        }
        const auto t_done = Clock::now();

        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        auto decoded = tokenizer_->decode(generated, true);
        internal::TextResult result(std::move(decoded), std::move(generated),
                                    ms(t_prefill_start, t_decode_start),
                                    ms(t_decode_start, t_done));
        result.setup_ms = ms(t_setup_start, t_prefill_start);
        return result;
    }

  private:
    Id step(ITrtModule& module, Id* tokens, Id count) {
        TensorMap inputs{
            {"token_id", Tensor{tokens, {count}, DType::kInt32}},
        };
        cache_->prepare(inputs, count);
        const auto outputs = module.forward(inputs);
        const auto found = outputs.find("logits");
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.shape != std::vector<std::int64_t>{1, config_.vocab} ||
            found->second.dtype != DType::kFloat32)
            throw std::runtime_error("Invalid Nanbeige logits row");
        const auto* data = static_cast<const float*>(found->second.data);
        const Id token = select_next_token(data, config_.vocab, tokenizer_->vocab_size());
        cache_->commit(count);
        return token;
    }

    RuntimeConfig config_;
    std::unique_ptr<Tokenizer> tokenizer_;
    // Keep modules_ (and its CUDA stream) alive until after cache_ releases its DeviceTensors.
    BackendDualProfileModules modules_;
    std::unique_ptr<KvCache> cache_;
    std::mutex mutex_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("nanbeige does not support --kv-cache-size");
    if (context.reader.info().task != "text_continuation" ||
        std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("Nanbeige requires TensorRT text_continuation with fixed KV");
    const auto config = read_config(context.reader);
    const auto tokenizer_json = section(context.reader, "tokenizer.json", 64ULL << 20);
    auto tokenizer = std::make_unique<Tokenizer>(
        std::string_view(tokenizer_json.data(), tokenizer_json.size()), config.vocab, config.bos);
    if (config.eos >= tokenizer->vocab_size() || config.bos >= tokenizer->vocab_size())
        throw std::invalid_argument("Nanbeige BOS/EOS is outside the tokenizer vocabulary");

    // Bundle provenance is established by the caller under the repository trust boundary
    // before TensorRT deserializes the serialized engine.plan section.
    auto modules = [&] {
        const auto plan = section(context.reader, "engine.plan", 64ULL << 30);
        return context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    }();
    if (!modules.prefill || !modules.decode || !modules.prefill->ok() || !modules.decode->ok())
        throw std::runtime_error("Nanbeige engine could not load both optimization profiles");
    validate_engine(config, *modules.prefill, config.chunk);
    validate_engine(config, *modules.decode, 1);

    auto cache = std::make_unique<KvCache>(config.kv_layers, config.kv_heads, config.head_dim,
                                           config.capacity, modules.decode->stream());
    if (!cache->ok())
        throw std::runtime_error("Nanbeige could not allocate device KV cache buffers");
    cache->bind(*modules.prefill);
    cache->bind(*modules.decode);
    return new Model(config, std::move(tokenizer), std::move(modules), std::move(cache));
}

} // namespace trtmc::nanbeige

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::nanbeige::create(context);
}

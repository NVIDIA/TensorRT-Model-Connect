/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "greedy.h"
#include "json.h"
#include "kv_cache.h"
#include "tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::jais2 {
namespace {

using Id = std::int32_t;
using Json = nlohmann::json;

struct RuntimeConfig {
    Id vocab, layers, kv_heads, head_dim, capacity, chunk, bos, eos;
};

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{32}, "Maximum generated tokens"},
};

std::vector<char> section(const BundleReader& reader, const char* name, std::uint64_t bound) {
    const auto* entry = reader.find_section(name);
    if (entry == nullptr || entry->length == 0 || entry->length > bound)
        throw std::runtime_error(std::string("Invalid Jais 2 bundle section ") + name);
    return reader.read_section(name);
}

Id integer(const Json& values, const char* name, Id min, Id max) {
    const auto& value = values.at(name);
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(min) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(max))
        throw std::invalid_argument(std::string("Invalid Jais 2 runtime field ") + name);
    return value.get<Id>();
}

RuntimeConfig read_config(const BundleReader& reader) {
    const auto raw = section(reader, "runtime.json", 4096);
    const auto values = parse_no_duplicates(std::string_view(raw.data(), raw.size()));
    if (!values.is_object() || values.size() != 8)
        throw std::invalid_argument("Invalid Jais 2 runtime configuration");
    const auto vocab = integer(values, "vocab_size", 1, 262144);
    const auto capacity = integer(values, "capacity", 2, 8192);
    const auto dim = integer(values, "head_dim", 2, 256);
    if (dim % 2 != 0)
        throw std::invalid_argument("Jais 2 head_dim must be even");
    const auto chunk = std::min<Id>(64, capacity);
    return RuntimeConfig{vocab,
                         integer(values, "layers", 1, 128),
                         integer(values, "kv_heads", 1, 256),
                         dim,
                         capacity,
                         integer(values, "chunk", chunk, chunk),
                         integer(values, "bos", 0, vocab - 1),
                         integer(values, "eos", 0, vocab - 1)};
}

void require_tensor(const ITrtModule& module, const std::string& name, bool input, DType dtype,
                    const std::vector<std::int64_t>& shape) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::runtime_error("Jais 2 engine tensor mismatch: " + name);
}

void validate_engine(const RuntimeConfig& cfg, const ITrtModule& module, Id tokens) {
    const auto layer_tensors = static_cast<std::size_t>(cfg.layers) * 2;
    if (module.input_info().size() != layer_tensors + 5 ||
        module.output_info().size() != layer_tensors + 1 ||
        module.optimization_profile_count() != 2)
        throw std::runtime_error("Jais 2 engine tensor inventory or profile count is invalid");
    for (const auto* name : {"cache_write_indices", "key_value_lengths"})
        require_tensor(module, name, true, DType::kInt32, {1});
    for (const auto* name : {"token_id", "position_id", "key_positions"}) {
        if (!module.has_input(name) || module.tensor_dtype(name) != DType::kInt32 ||
            !module.input_is_dynamic(name) || module.input_rank(name) != 1)
            throw std::runtime_error(std::string("Jais 2 requires dynamic rank-one input: ") +
                                     name);
        const auto maximum = std::string_view(name) == "key_positions" ? cfg.capacity : tokens;
        if (module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin) !=
                std::vector<std::int64_t>{1} ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax) !=
                std::vector<std::int64_t>{maximum})
            throw std::runtime_error(std::string("Jais 2 engine profile mismatch: ") + name);
    }
    require_tensor(module, "logits", false, DType::kFloat32, {1, cfg.vocab});
    const std::vector<std::int64_t> shape{1, cfg.kv_heads, cfg.capacity, cfg.head_dim};
    for (Id layer = 0; layer < cfg.layers; ++layer) {
        const auto suffix = std::to_string(layer);
        for (const auto* kind : {"k_", "v_"}) {
            require_tensor(module, std::string("cache_") + kind + suffix, true, DType::kBFloat16,
                           shape);
            require_tensor(module, std::string("present_") + kind + suffix, false, DType::kBFloat16,
                           shape);
        }
    }
}

class Model final : public internal::IModel, public internal::ITextContinuation {
  public:
    Model(RuntimeConfig config, std::unique_ptr<Tokenizer> tokenizer,
          BackendDualProfileModules modules, std::unique_ptr<KvCache> cache)
        : config_(config), tokenizer_(std::move(tokenizer)), cache_(std::move(cache)),
          modules_(std::move(modules)) {}
    const char* task() const noexcept override { return "text_continuation"; }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, kFields)};
    }

    internal::TextResult run(const internal::TextContinuationRequest& request,
                             internal::ConfigView supplied) override {
        internal::validate_config(kFields, supplied);
        const auto count = *internal::config_get<std::int64_t>(supplied, kFields, "max_new_tokens");
        if (count < 1 || count >= config_.capacity)
            throw std::invalid_argument("Jais 2 max_new_tokens is outside the profile");
        const auto budget = static_cast<std::size_t>(config_.capacity - count);
        std::vector<Id> input;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
            input = tokenizer_->encode(*text, budget);
        } else {
            const auto tokens = std::get<Span<const Id>>(request.prefix);
            if (tokens.empty() || tokens.size() > budget)
                throw std::invalid_argument(
                    "Jais 2 requires a nonempty prefix within the token budget");
            input.assign(tokens.begin(), tokens.end());
        }
        if (input.empty() || std::any_of(input.begin(), input.end(),
                                         [&](Id id) { return id < 0 || id >= config_.vocab; }))
            throw std::invalid_argument("Jais 2 requires a nonempty, in-range prefix");

        const std::lock_guard<std::mutex> lock(mutex_);
        if (failed_ || !modules_.prefill->ok() || !modules_.decode->ok())
            throw std::runtime_error("Jais 2 execution state is unusable; reload the bundle");
        cache_->reset();
        Id next = 0;
        for (Id offset = 0, length = static_cast<Id>(input.size()); offset < length;) {
            const Id chunk = std::min(config_.chunk, length - offset);
            next = step(*modules_.prefill, input.data() + offset, chunk);
            offset += chunk;
        }

        std::vector<Id> generated;
        for (std::int64_t i = 0; i < count; ++i) {
            generated.push_back(next);
            if (next == config_.eos || i + 1 == count)
                break;
            next = step(*modules_.decode, &next, 1);
        }
        return internal::TextResult(tokenizer_->decode(generated), generated);
    }

  private:
    Id step(ITrtModule& module, Id* tokens, Id count) {
        TensorMap inputs{{"token_id", Tensor{tokens, {count}, DType::kInt32}}};
        cache_->prepare(inputs, count);
        const auto outputs = [&] {
            try {
                return module.forward(inputs);
            } catch (...) {
                // A failed backend call may leave device execution state unusable.
                failed_ = true;
                throw;
            }
        }();
        const auto found = outputs.find("logits");
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.shape != std::vector<std::int64_t>{1, config_.vocab} ||
            found->second.dtype != DType::kFloat32)
            throw std::runtime_error("Invalid Jais 2 logits row");
        const auto* data = static_cast<const float*>(found->second.data);
        const Id token = greedy_token(data, config_.vocab);
        cache_->commit(count);
        return token;
    }

    RuntimeConfig config_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<KvCache> cache_;
    BackendDualProfileModules modules_;
    std::mutex mutex_;
    bool failed_{false};
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("jais2 does not support --kv-cache-size");
    if (context.reader.info().task != "text_continuation" ||
        std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("Jais 2 requires TensorRT text_continuation with fixed KV");
    const auto config = read_config(context.reader);
    const auto tokenizer_json = section(context.reader, "tokenizer.json", 64ULL << 20);
    auto tokenizer = std::make_unique<Tokenizer>(
        std::string_view(tokenizer_json.data(), tokenizer_json.size()), config.vocab);
    if (config.bos != tokenizer->bos_id() || config.eos >= tokenizer->vocab_size())
        throw std::invalid_argument("Jais 2 special-token IDs disagree with the tokenizer");
    auto modules = [&] {
        const auto plan = section(context.reader, "engine.plan", 144ULL << 30);
        return context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    }();
    if (!modules.prefill || !modules.decode || !modules.prefill->ok() || !modules.decode->ok())
        throw std::runtime_error("Jais 2 engine could not load both optimization profiles");
    validate_engine(config, *modules.prefill, config.chunk);
    validate_engine(config, *modules.decode, 1);
    auto cache =
        std::make_unique<KvCache>(config.layers, config.kv_heads, config.head_dim, config.capacity,
                                  DType::kBFloat16, modules.decode->stream());
    if (!cache->ok())
        throw std::runtime_error("Jais 2 could not allocate the KV cache");
    cache->bind(*modules.prefill);
    cache->bind(*modules.decode);
    return new Model(config, std::move(tokenizer), std::move(modules), std::move(cache));
}

} // namespace trtmc::jais2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::jais2::create(context);
}

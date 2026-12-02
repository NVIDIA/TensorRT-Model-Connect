/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mpt/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::mpt {
namespace {

using Clock = std::chrono::steady_clock;
using internal::ConfigField;
using internal::ConfigKind;
using internal::ITextContinuation;

const ConfigField kFields[] = {
    {"max_new_tokens", ConfigKind::I64, std::nullopt,
     "Maximum greedy continuation length, capped at 32 and the remaining context by default"},
};

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

struct RuntimeConfig {
    std::int32_t context;
    std::int32_t vocabulary;
    std::int32_t eos;
};

std::vector<char> read_section(const BundleReader& reader, std::string_view name) {
    const auto* section = reader.find_section(name);
    if (!section || section->length == 0)
        throw std::runtime_error("Missing MPT bundle section " + std::string(name));
    return reader.read_section(name);
}

std::int32_t integer(const nlohmann::json& object, const char* key, std::uint32_t lower,
                     std::uint32_t upper) {
    const auto& field = object.at(key);
    if (!field.is_number_unsigned() || field.get<std::uint64_t>() < lower ||
        field.get<std::uint64_t>() > upper)
        throw std::runtime_error(std::string("Invalid MPT runtime field ") + key);
    return static_cast<std::int32_t>(field.get<std::uint64_t>());
}

RuntimeConfig load_config(const BundleReader& reader) {
    const auto bytes = read_section(reader, "runtime.json");
    const auto object = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (!object.is_object() || object.size() != 3)
        throw std::runtime_error("Invalid MPT runtime configuration");
    const auto context = integer(object, "context", 1, 2048);
    const auto vocabulary = integer(object, "vocabulary", 1, 131072);
    return {context, vocabulary, integer(object, "eos", 0, vocabulary - 1)};
}

void validate_engine(const ITrtModule& engine, const RuntimeConfig& config) {
    const auto inputs = engine.input_info();
    const auto outputs = engine.output_info();
    if (inputs.size() != 1 || inputs[0].name != "token_ids" || inputs[0].dtype != DType::kInt32 ||
        inputs[0].shape.size() != 1 || !engine.input_is_dynamic("token_ids") ||
        outputs.size() != 1 || outputs[0].name != "logits" || outputs[0].dtype != DType::kFloat32 ||
        outputs[0].shape != std::vector<int64_t>{1, config.vocabulary} ||
        engine.optimization_profile_count() != 1 ||
        engine.input_profile_shape("token_ids", 0, ProfileShapeSelector::kMin) !=
            std::vector<int64_t>{1} ||
        engine.input_profile_shape("token_ids", 0, ProfileShapeSelector::kMax) !=
            std::vector<int64_t>{config.context})
        throw std::runtime_error("MPT TensorRT engine I/O does not match the bundle");
}

class Model final : public internal::IModel, public ITextContinuation {
  public:
    Model(std::unique_ptr<ITrtModule> engine, std::unique_ptr<Tokenizer> tokenizer,
          RuntimeConfig config)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), config_(config) {}

    const char* task() const noexcept override { return ITextContinuation::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<ITextContinuation>(*this, kFields)};
    }

    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView supplied) override {
        const auto start = Clock::now();
        internal::validate_config(kFields, supplied);
        const auto requested =
            internal::config_get<std::int64_t>(supplied, kFields, "max_new_tokens");
        if (requested && (*requested < 0 || *requested >= config_.context))
            throw internal::ConfigError("MPT max_new_tokens must be less than the context length");
        const auto budget = static_cast<std::size_t>(config_.context - requested.value_or(0));
        std::vector<std::int32_t> ids;
        if (const auto* prompt = std::get_if<std::string_view>(&request.prefix)) {
            ids = tokenizer_->encode(*prompt, budget);
        } else {
            const auto prefix = std::get<Span<const std::int32_t>>(request.prefix);
            if (prefix.empty() || !prefix.data() || prefix.size() > budget)
                throw std::invalid_argument("MPT token prefix must fit the remaining context");
            ids.assign(prefix.begin(), prefix.end());
            for (const auto id : ids)
                if (id < 0 || id >= config_.vocabulary)
                    throw std::invalid_argument("MPT token prefix contains an invalid ID");
        }
        if (ids.empty())
            throw std::invalid_argument("MPT requires a non-empty prefix");
        const auto remaining = static_cast<std::size_t>(config_.context) - ids.size();
        const auto count =
            requested ? static_cast<std::size_t>(*requested) : std::min<std::size_t>(32, remaining);
        if (count == 0)
            return {};

        const std::lock_guard lock(mutex_);
        const auto prefill_start = Clock::now();
        auto token = greedy(ids);
        const auto decode_start = Clock::now();
        std::vector<std::int32_t> generated{token};
        while (token != config_.eos && generated.size() < count) {
            ids.push_back(token);
            token = greedy(ids);
            generated.push_back(token);
        }
        TextResult result{tokenizer_->decode(generated), std::move(generated),
                          elapsed_ms(prefill_start, decode_start),
                          elapsed_ms(decode_start, Clock::now())};
        result.setup_ms = elapsed_ms(start, prefill_start);
        return result;
    }

  private:
    std::int32_t greedy(std::vector<std::int32_t>& ids) {
        const auto outputs = engine_->forward({
            {"token_ids",
             Tensor{ids.data(), {static_cast<std::int64_t>(ids.size())}, DType::kInt32}},
        });
        const auto found = outputs.find("logits");
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{1, config_.vocabulary})
            throw std::runtime_error("MPT requires one FP32 logits row");
        const auto* logits = static_cast<const float*>(found->second.data);
        std::int32_t token = 0;
        for (std::int32_t index = 0; index < config_.vocabulary; ++index) {
            if (!std::isfinite(logits[index]))
                throw std::runtime_error("MPT engine produced non-finite logits");
            if (logits[index] > logits[token])
                token = index;
        }
        return token;
    }

    std::unique_ptr<ITrtModule> engine_;
    std::unique_ptr<Tokenizer> tokenizer_;
    RuntimeConfig config_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::mpt

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::mpt;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mpt does not support --kv-cache-size");
    if (context.reader.info().task != internal::ITextContinuation::kTask ||
        std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("MPT requires the TensorRT text continuation task");
    const auto config = load_config(context.reader);
    const auto tokenizer_bytes = read_section(context.reader, "tokenizer.json");
    auto tokenizer = Tokenizer::create({tokenizer_bytes.data(), tokenizer_bytes.size()});
    if (tokenizer->max_id() >= config.vocabulary)
        throw std::runtime_error("MPT tokenizer IDs exceed the model vocabulary");
    const auto plan = read_section(context.reader, "engine.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("Could not load the MPT TensorRT engine");
    validate_engine(*engine, config);
    return new Model(std::move(engine), std::move(tokenizer), config);
}

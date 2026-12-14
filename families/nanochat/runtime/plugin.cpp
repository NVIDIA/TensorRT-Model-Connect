/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/nanochat/runtime/sampler.h"
#include "families/nanochat/runtime/text_config.h"
#include "families/nanochat/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::nanochat {
namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::vector<char> section(const BundleReader& reader, std::string_view name, std::size_t limit) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0 || entry->length > limit)
        throw std::runtime_error("NanoChat bundle has an invalid section " + std::string(name));
    return reader.read_section(name);
}

std::int32_t parse_length(const std::vector<char>& metadata) {
    std::unordered_set<std::string> keys;
    const auto data = nlohmann::json::parse(
        metadata.begin(), metadata.end(),
        [&](int, nlohmann::json::parse_event_t event, nlohmann::json& value) {
            if (event == nlohmann::json::parse_event_t::key &&
                !keys.insert(value.get<std::string>()).second)
                throw std::runtime_error("NanoChat runtime config repeats a key");
            return true;
        });
    if (!data.is_object() || data.size() != 1 || !data.contains("max_sequence_length"))
        throw std::runtime_error("NanoChat has an invalid runtime config");
    const auto& length = data.at("max_sequence_length");
    if (!length.is_number_unsigned() || length.get<std::uint64_t>() == 0 ||
        length.get<std::uint64_t>() > 1024)
        throw std::runtime_error("NanoChat max_sequence_length must be an integer in [1, 1024]");
    return length.get<std::int32_t>();
}

void validate_engine(const ITrtModule& engine, std::int32_t length) {
    if (!engine.ok() || engine.optimization_profile_count() != 1 ||
        engine.input_info().size() != 2 || engine.output_info().size() != 1 ||
        !engine.has_output("logits") || engine.tensor_dtype("logits") != DType::kFloat32 ||
        engine.tensor_shape("logits") != std::vector<std::int64_t>{1, kVocabSize})
        throw std::runtime_error("NanoChat engine has an invalid I/O contract");
    for (const std::string name : {"input_ids", "position_ids"}) {
        if (!engine.has_input(name) || engine.tensor_dtype(name) != DType::kInt32 ||
            engine.input_rank(name) != 1 ||
            engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) !=
                std::vector<std::int64_t>{1} ||
            engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) !=
                std::vector<std::int64_t>{length})
            throw std::runtime_error("NanoChat engine has an invalid profile for " + name);
    }
}

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::unique_ptr<Tokenizer> tokenizer,
             std::int32_t length)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), length_(length) {}

    const char* task() const noexcept override { return "text_continuation"; }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, text_config_fields())};
    }

    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView supplied) override {
        const auto setup_start = Clock::now();
        const auto config = parse_text_config(supplied, length_);
        const auto limit = static_cast<std::size_t>(length_ - config.max_new_tokens + 1);
        auto prefix = prompt_ids(request.prefix, limit);
        Sampler sampler(config.sampling);
        std::vector<std::int32_t> positions(static_cast<std::size_t>(length_));
        std::iota(positions.begin(), positions.end(), 0);
        std::vector<std::int32_t> generated;
        std::vector<float> logits;

        std::unique_lock lock(generation_, std::try_to_lock);
        if (!lock.owns_lock())
            throw std::runtime_error("NanoChat already has an active generation");
        if (!engine_->ok())
            throw std::runtime_error("NanoChat TensorRT context is no longer usable");
        const auto prefill_start = Clock::now();
        evaluate(prefix, positions, logits);
        const auto decode_start = Clock::now();
        for (std::int64_t i = 0; i < config.max_new_tokens; ++i) {
            const auto token = sampler.sample(logits);
            generated.push_back(token);
            if (token == kBosToken || i + 1 == config.max_new_tokens)
                break;
            prefix.push_back(token);
            evaluate(prefix, positions, logits);
        }
        const auto decode_end = Clock::now();
        TextResult result(tokenizer_->decode(generated), generated,
                          milliseconds(prefill_start, decode_start),
                          milliseconds(decode_start, decode_end));
        result.setup_ms = milliseconds(setup_start, prefill_start);
        return result;
    }

  private:
    std::vector<std::int32_t> prompt_ids(const internal::TextSource& input,
                                         std::size_t limit) const {
        if (const auto* text = std::get_if<std::string_view>(&input))
            return tokenizer_->encode(*text, limit);
        const auto ids = std::get<Span<const std::int32_t>>(input);
        if (ids.empty() || !ids.data() || ids.size() > limit)
            throw std::invalid_argument("NanoChat token prefix is empty or exceeds the budget");
        for (const auto id : ids) {
            if (id < 0 || id >= kVocabSize)
                throw std::invalid_argument("NanoChat input ID is outside the vocabulary");
        }
        return {ids.begin(), ids.end()};
    }

    void evaluate(std::vector<std::int32_t>& prefix, std::vector<std::int32_t>& positions,
                  std::vector<float>& logits) {
        const auto count = static_cast<std::int64_t>(prefix.size());
        const TensorMap result = engine_->forward({
            {"input_ids", Tensor{prefix.data(), {count}, DType::kInt32}},
            {"position_ids", Tensor{positions.data(), {count}, DType::kInt32}},
        });
        const auto row = result.find("logits");
        if (row == result.end() || !row->second.data || row->second.dtype != DType::kFloat32 ||
            row->second.shape != std::vector<std::int64_t>{1, kVocabSize})
            throw std::runtime_error("NanoChat engine did not return one FP32 logits row");
        const auto* data = static_cast<const float*>(row->second.data);
        logits.assign(data, data + kVocabSize);
    }

    std::unique_ptr<ITrtModule> engine_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::int32_t length_;
    std::mutex generation_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("nanochat does not support --kv-cache-size");
    if (std::string_view(context.backend.name()) != "trt" ||
        context.reader.info().task != internal::ITextContinuation::kTask)
        throw std::invalid_argument("NanoChat requires TensorRT text_continuation");
    const auto metadata = section(context.reader, "runtime.json", 4096);
    if (std::find(metadata.begin(), metadata.end(), '\0') != metadata.end())
        throw std::runtime_error("NanoChat runtime config contains NUL");
    const auto length = parse_length(metadata);
    const auto vocabulary = section(context.reader, "tokenizer.json", 2 << 20);
    auto tokenizer =
        std::make_unique<Tokenizer>(std::string_view(vocabulary.data(), vocabulary.size()));
    const auto plan = section(context.reader, "engine.plan", std::size_t{12} << 30);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine)
        throw std::runtime_error("NanoChat could not deserialize the TensorRT engine");
    validate_engine(*engine, length);
    return new Pipeline(std::move(engine), std::move(tokenizer), length);
}

} // namespace trtmc::nanochat

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::nanochat::create(context);
}

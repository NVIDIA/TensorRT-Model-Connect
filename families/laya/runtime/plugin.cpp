/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/laya/runtime/record.h"
#include "families/laya/runtime/routing.h"
#include "trtmc/internal/config.h"
#include "trtmc/internal/decision.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace trtmc::laya {
namespace {
bool validate_record_depth(int depth, Json::parse_event_t event, Json&) {
    if (depth >= 64 &&
        (event == Json::parse_event_t::object_start || event == Json::parse_event_t::array_start))
        throw std::invalid_argument("Laya decision record exceeds 64 nesting levels");
    return true;
}

Json parse_record(const std::string& document) {
    if (document.empty() || document.size() > kMaxRecordBytes)
        throw std::invalid_argument("Laya requires a decision record of at most 4 MiB");
    if (document.find('\0') != std::string::npos)
        throw std::invalid_argument("Laya decision record contains a raw NUL byte");
    try {
        return Json::parse(document, validate_record_depth);
    } catch (const Json::exception&) {
        throw std::invalid_argument("Laya requires a valid JSON decision record");
    }
}

std::size_t decision_capacity(const Json& config, const char* field) {
    const auto& value = config.at(field);
    if (!value.is_number_integer() || value < 1 || value > INT32_MAX)
        throw std::invalid_argument(std::string("invalid Laya bundle capacity: ") + field);
    return value.get<std::size_t>();
}

std::vector<float> softmax(const float* values, std::size_t count) {
    if (count == 0)
        throw std::invalid_argument("empty probability distribution");
    const float maximum = *std::max_element(values, values + count);
    float total = 0;
    std::vector<float> result;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i]))
            throw std::runtime_error("Laya returned non-finite logits");
        result.push_back(std::exp(values[i] - maximum));
        total += result.back();
    }
    for (auto& value : result)
        value /= total;
    return result;
}

class DecisionModel : public IStructuredDecision,
                      public internal::IModel,
                      public internal::IDecisionRecordToScoredAnswers {
  public:
    explicit DecisionModel(const FamilyContext& context) : primary_(context.reader.info().task) {}
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IDecisionRecordToScoredAnswers>(*this)};
    }
    StructuredDecisionResult run(const internal::DecisionRecordRequest& request,
                                 internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("Laya does not accept per-request configuration");
        if (request.document.empty() || !request.document.data() ||
            request.document.size() > kMaxRecordBytes)
            throw std::invalid_argument("Laya requires a decision record of at most 4 MiB");
        return decide({std::string(request.document), {}, {}, -1});
    }

  private:
    std::string primary_;
};

class Pipeline final : public DecisionModel {
  public:
    explicit Pipeline(const FamilyContext& context, const std::string& prefix = "")
        : DecisionModel(context) {
        const auto metadata = context.reader.read_section(prefix + "runtime.json");
        config_ = Json::parse(metadata.begin(), metadata.end());
        if (config_.at("precision") != "bf16")
            throw std::invalid_argument("Laya requires BF16 matrix precision");
        max_batch_ = decision_capacity(config_, "max_batch_size");
        max_options_ = decision_capacity(config_, "max_options");
        actions_ = decision_capacity(config_, "num_actions");
        const auto tokenizer = context.reader.read_section(prefix + "tokenizer.json");
        tokenizer_ = CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false);
        const auto plan = context.reader.read_section(prefix + "model.plan");
        engine_ = context.backend.create_module(plan.data(), plan.size(), {});
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("cannot load Laya TensorRT engine");
    }

    StructuredDecisionResult decide(const StructuredDecisionRequest& request) override {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!request.images.empty() || !request.videos.empty())
            throw std::invalid_argument(
                "Laya accepts text and JSON state, not image or video tensors");
        if (request.max_state_tokens != -1)
            throw std::invalid_argument(
                "Laya uses its total sequence and question-head token budgets");
        const auto document = parse_record(request.document);
        const auto rows = encode_record(*tokenizer_, document, config_);
        StructuredDecisionResult result;
        Json answers = Json::object();
        for (std::size_t begin = 0; begin < rows.size(); begin += max_batch_) {
            const auto count = std::min(max_batch_, rows.size() - begin);
            std::size_t sequence = 1, options = 1;
            for (std::size_t i = begin; i < begin + count; ++i) {
                sequence = std::max(sequence, rows[i].tokens.size());
                options = std::max(options, rows[i].options.size());
            }
            if (options > max_options_)
                throw internal::ConfigError("question exceeds bundle option capacity");
            std::vector<std::int32_t> ids(count * sequence,
                                          config_.at("pad_token_id").get<std::int32_t>());
            std::vector<std::int32_t> attention(count * sequence, 0), markers(count * options, 0),
                mask(count * options, 0);
            std::vector<std::int32_t> types(count), positions(sequence);
            std::iota(positions.begin(), positions.end(), 0);
            for (std::size_t i = 0; i < count; ++i) {
                const auto& row = rows[begin + i];
                std::copy(row.tokens.begin(), row.tokens.end(), ids.begin() + i * sequence);
                std::fill_n(attention.begin() + i * sequence, row.tokens.size(), 1);
                std::copy(row.markers.begin(), row.markers.end(), markers.begin() + i * options);
                std::fill_n(mask.begin() + i * options, row.markers.size(), 1);
                types[i] = row.type;
                if (row.tokens.size() > static_cast<std::size_t>(INT32_MAX - result.input_tokens))
                    throw std::invalid_argument("Laya request exceeds the input token count range");
                result.input_tokens += static_cast<std::int32_t>(row.tokens.size());
            }
            const std::vector<std::int64_t> token_shape{static_cast<std::int64_t>(count),
                                                        static_cast<std::int64_t>(sequence)};
            const std::vector<std::int64_t> option_shape{static_cast<std::int64_t>(count),
                                                         static_cast<std::int64_t>(options)};
            const auto output = engine_->forward({
                {"input_ids", {ids.data(), token_shape, DType::kInt32}},
                {"attention_mask", {attention.data(), token_shape, DType::kInt32}},
                {"marker_pos", {markers.data(), option_shape, DType::kInt32}},
                {"marker_mask", {mask.data(), option_shape, DType::kInt32}},
                {"qtype", {types.data(), {static_cast<std::int64_t>(count)}, DType::kInt32}},
                {"position_ids",
                 {positions.data(), {static_cast<std::int64_t>(sequence)}, DType::kInt32}},
            });
            const auto& logits = output.at("logits");
            const auto& act = output.at("act_logits");
            const auto valid_output = [](const Tensor& output,
                                         const std::vector<std::int64_t>& expected) {
                return output.dtype == DType::kFloat32 && output.shape == expected && output.data &&
                       reinterpret_cast<std::uintptr_t>(output.data) % alignof(float) == 0;
            };
            if (!valid_output(logits, option_shape) ||
                !valid_output(
                    act, {static_cast<std::int64_t>(count), static_cast<std::int64_t>(actions_)}))
                throw std::runtime_error("Laya engine returned incompatible decision tensors");
            const auto* values = static_cast<const float*>(logits.data);
            const auto* action_values = static_cast<const float*>(act.data);
            for (std::size_t i = 0; i < count; ++i) {
                const auto& row = rows[begin + i];
                DecisionScores score;
                score.question_id = row.id;
                score.option_ids = row.options;
                const auto tau =
                    static_cast<float>(temperature(config_, row.type, row.options.size()));
                for (std::size_t j = 0; j < row.options.size(); ++j)
                    score.logits.push_back(values[i * options + j] / tau);
                score.probabilities = softmax(score.logits.data(), score.logits.size());
                const auto action = softmax(action_values + i * actions_, actions_);
                answers[row.id] = format_answer(document["questions"][row.id], row.options,
                                                score.probabilities, action[0]);
                result.scores.push_back(std::move(score));
            }
        }
        result.document =
            Json{{"model", "laya-rl-agent"},
                 {"answers", answers},
                 {"usage", {{"input_tokens", result.input_tokens}, {"output_tokens", 0}}}}
                .dump();
        return result;
    }

  private:
    Json config_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::unique_ptr<ITrtModule> engine_;
    std::size_t max_batch_, max_options_, actions_;
    std::mutex mutex_;
};

class Router final : public DecisionModel {
  public:
    explicit Router(const FamilyContext& context)
        : DecisionModel(context), routing_([&]() {
              const auto data = context.reader.read_section("router.json");
              return Json::parse(data.begin(), data.end());
          }()) {
        for (const auto& name : {"english", "multilingual", "typed-decisions"})
            models_[name] = std::make_unique<Pipeline>(context, std::string(name) + "/");
    }

    StructuredDecisionResult decide(const StructuredDecisionRequest& request) override {
        const auto record = parse_record(request.document);
        if (!record.is_object() || !record.contains("state") || !record.contains("questions") ||
            !record.at("questions").is_object())
            throw std::invalid_argument("Laya requires state and a questions object");
        const auto decision = routing_.route(record);
        auto result = models_.at(decision.at("model").get<std::string>())->decide(request);
        auto document = Json::parse(result.document);
        document["routing"] = decision;
        result.document = document.dump();
        return result;
    }

  private:
    Routing routing_;
    std::unordered_map<std::string, std::unique_ptr<Pipeline>> models_;
};
} // namespace
} // namespace trtmc::laya

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto& task = context.reader.info().task;
    if (task != trtmc::IStructuredDecision::kTask &&
        task != trtmc::internal::IDecisionRecordToScoredAnswers::kTask)
        throw std::invalid_argument("unsupported Laya bundle Task");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("laya does not support --kv-cache-size");
    if (context.reader.find_section("router.json"))
        return new trtmc::laya::Router(context);
    return new trtmc::laya::Pipeline(context);
}

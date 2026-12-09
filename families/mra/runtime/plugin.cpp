/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mra/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <variant>

namespace trtmc::mra {
namespace {

constexpr std::size_t kSequence = 512;
constexpr const char* kLogits = "prediction_logits";

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    if (const auto* section = bundle.find_section(name); section && section->length != 0)
        return bundle.read_section(name);
    throw std::runtime_error(std::string("MRA bundle section is missing or empty: ") + name);
}

void validate_engine(const ITrtModule& engine) {
    const std::vector<std::int64_t> input_shape{static_cast<std::int64_t>(kSequence)};
    const std::vector<std::int64_t> output_shape{static_cast<std::int64_t>(kSequence),
                                                 static_cast<std::int64_t>(kVocabulary)};
    if (!engine.ok() || engine.input_info().size() != 2 || engine.output_info().size() != 1 ||
        !engine.has_input("input_ids") || !engine.has_input("attention_mask") ||
        !engine.has_output(kLogits) || engine.tensor_shape("input_ids") != input_shape ||
        engine.tensor_shape("attention_mask") != input_shape ||
        engine.tensor_shape(kLogits) != output_shape ||
        engine.tensor_dtype("input_ids") != DType::kInt32 ||
        engine.tensor_dtype("attention_mask") != DType::kInt32 ||
        engine.tensor_dtype(kLogits) != DType::kFloat32) {
        throw std::runtime_error("MRA engine does not implement its fixed FP32 logits contract");
    }
}

Tensor tensor(std::array<std::int32_t, kSequence>& values) {
    Tensor result;
    result.data = values.data();
    result.shape = {static_cast<std::int64_t>(values.size())};
    result.dtype = DType::kInt32;
    return result;
}

class Pipeline final : public internal::IModel, public internal::IMaskedTextToTokenScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::unique_ptr<Tokenizer> tokenizer)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)) {}

    const char* task() const noexcept override {
        return internal::IMaskedTextToTokenScores::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IMaskedTextToTokenScores>(*this)};
    }

    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("MRA has no runtime options");
        const auto* input = std::get_if<Span<const std::int32_t>>(&request.text);
        std::vector<std::int32_t> ids;
        if (input != nullptr) {
            if (input->size() == 0 || input->size() > kSequence)
                throw std::invalid_argument("MRA needs 1 to 512 input token IDs");
            ids.assign(input->begin(), input->end());
        } else {
            ids = tokenizer_->encode(std::get<std::string_view>(request.text), kSequence - 2);
            ids.insert(ids.begin(), kBos);
            ids.push_back(kEos);
        }
        for (const auto id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= kVocabulary)
                throw std::invalid_argument("MRA input token ID is outside the vocabulary");
        }

        const auto masked = std::find(ids.begin(), ids.end(), kMask) != ids.end();
        internal::VocabularyScoresResult result;
        result.vocabulary_id = "FacebookAI/roberta-base@e2da8e2f811d1448a5b465c236feacd80ffbac7b";
        for (std::size_t index = 0; index < ids.size(); ++index) {
            if (!masked || ids[index] == kMask) {
                const auto inserted = input == nullptr && (index == 0 || index + 1 == ids.size());
                internal::FeatureToken position;
                position.token_id = ids[index];
                position.input_index = inserted ? -1 : 0;
                position.token_index = index;
                result.positions.push_back(position);
            }
        }
        result.logits.rows = result.positions.size();
        result.logits.columns = kVocabulary;
        result.logits.values.reserve(result.positions.size() * kVocabulary);

        std::array<std::int32_t, kSequence> token_ids;
        token_ids.fill(kPad);
        std::copy(ids.begin(), ids.end(), token_ids.begin());
        std::array<std::int32_t, kSequence> attention{};
        std::fill_n(attention.begin(), ids.size(), 1);

        // Forward returns views into module-owned buffers. Keep the lock until
        // all selected rows have been copied.
        const std::lock_guard guard(mutex_);
        const auto outputs = engine_->forward(
            {{"input_ids", tensor(token_ids)}, {"attention_mask", tensor(attention)}});
        const auto& logits = outputs.at(kLogits);
        if (logits.data == nullptr || logits.dtype != DType::kFloat32 ||
            logits.shape != std::vector<std::int64_t>{kSequence, kVocabulary})
            throw std::runtime_error("MRA returned invalid logits");
        const auto* data = static_cast<const float*>(logits.data);
        for (const auto& position : result.positions) {
            const auto* row = data + position.token_index * kVocabulary;
            if (!std::all_of(row, row + kVocabulary,
                             [](float score) { return std::isfinite(score); }))
                throw std::runtime_error("MRA returned nonfinite logits");
            result.logits.values.insert(result.logits.values.end(), row, row + kVocabulary);
        }
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::mra

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mra does not support --kv-cache-size");
    if (context.reader.info().task != internal::IMaskedTextToTokenScores::kTask)
        throw std::invalid_argument("MRA requires the masked-LM task");
    const auto tokenizer_bytes = mra::require_section(context.reader, "tokenizer.json");
    auto tokenizer = std::make_unique<mra::Tokenizer>(
        std::string_view(tokenizer_bytes.data(), tokenizer_bytes.size()));
    const auto plan = mra::require_section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine)
        throw std::runtime_error("MRA engine did not load");
    mra::validate_engine(*engine);
    return new mra::Pipeline(std::move(engine), std::move(tokenizer));
}

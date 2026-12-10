/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nystromformer/runtime/bundle_integer.h"
#include "families/nystromformer/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace trtmc::nystromformer {
namespace {

using Contract = internal::IMaskedTextToTokenScores;

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* info = reader.find_section(name);
    if (info == nullptr || info->length == 0)
        throw std::runtime_error(std::string("nystromformer bundle is missing ") + name);
    return reader.read_section(name);
}

void validate_engine(const ITrtModule& engine, int length, int vocab) {
    const auto outputs = engine.output_info();
    if (engine.optimization_profile_count() != 1 || engine.input_info().size() != 2 ||
        outputs.size() != 1)
        throw std::runtime_error("nystromformer engine has an invalid binding layout");
    for (const std::string name : {"input_ids", "position_ids"}) {
        if (!engine.has_input(name) || engine.input_rank(name) != 1 ||
            engine.tensor_dtype(name) != DType::kInt32 ||
            engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) !=
                std::vector<int64_t>{1} ||
            engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) !=
                std::vector<int64_t>{length})
            throw std::runtime_error("nystromformer engine has an invalid token profile: " + name);
    }
    const auto& output = outputs.front();
    if (output.name != "logits" || output.dtype != DType::kFloat32 || output.shape.size() != 2 ||
        output.shape[1] != vocab)
        throw std::runtime_error("nystromformer engine has an invalid logits shape or type");
}

class Pipeline final : public internal::IModel, public internal::IMaskedTextToTokenScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::unique_ptr<Tokenizer> tokenizer,
             std::size_t max_length)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), max_length_(max_length) {}

    const char* task() const noexcept override { return Contract::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IMaskedTextToTokenScores>(*this)};
    }

    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("nystromformer has no runtime configuration");
        const auto* supplied_ids = std::get_if<Span<const std::int32_t>>(&request.text);
        std::vector<std::int32_t> ids;
        if (supplied_ids != nullptr) {
            if (supplied_ids->size() == 0 || supplied_ids->size() > max_length_)
                throw std::invalid_argument(
                    "nystromformer token count is outside the engine profile");
            ids.assign(supplied_ids->begin(), supplied_ids->end());
        } else {
            const auto text = std::get<std::string_view>(request.text);
            ids = tokenizer_->encode(text, max_length_);
        }
        const int vocabulary = tokenizer_->vocabulary_size();
        if (std::any_of(ids.begin(), ids.end(),
                        [vocabulary](std::int32_t id) { return id < 0 || id >= vocabulary; }))
            throw std::invalid_argument("nystromformer token id is outside the vocabulary");
        std::vector<std::size_t> selected;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == tokenizer_->mask_id())
                selected.push_back(i);
        }
        if (selected.empty()) {
            selected.resize(ids.size());
            std::iota(selected.begin(), selected.end(), 0);
        }
        std::vector<std::int32_t> position_ids(ids.size());
        std::iota(position_ids.begin(), position_ids.end(), 2);
        const auto length = static_cast<std::int64_t>(ids.size());
        Tensor input{ids.data(), {length}, DType::kInt32};
        Tensor positions{position_ids.data(), {length}, DType::kInt32};
        auto outputs = engine_->forward({{"input_ids", input}, {"position_ids", positions}});
        const auto output = outputs.find("logits");
        const std::vector<std::int64_t> shape{length, vocabulary};
        if (output == outputs.end() || output->second.data == nullptr ||
            output->second.dtype != DType::kFloat32 || output->second.shape != shape)
            throw std::runtime_error("nystromformer engine returned invalid logits");

        internal::VocabularyScoresResult result;
        result.vocabulary_id = "nystromformer";
        result.logits.rows = selected.size();
        result.logits.columns = vocabulary;
        result.logits.values.reserve(selected.size() * static_cast<std::size_t>(vocabulary));
        result.positions.reserve(selected.size());
        const auto* logits = static_cast<const float*>(output->second.data);
        for (const auto index : selected) {
            const auto* row = logits + index * static_cast<std::size_t>(vocabulary);
            result.logits.values.insert(result.logits.values.end(), row, row + vocabulary);
            internal::FeatureToken token{};
            token.token_id = ids[index];
            token.token_index = index;
            if (supplied_ids == nullptr && (index == 0 || index == ids.size() - 1))
                token.input_index = -1;
            result.positions.push_back(token);
        }
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::size_t max_length_;
};

} // namespace
} // namespace trtmc::nystromformer

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::nystromformer;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("nystromformer does not support --kv-cache-size");
    if (context.reader.info().task != Contract::kTask)
        throw std::invalid_argument("invalid request for a nystromformer masked text bundle");
    const auto runtime = section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(runtime);
    const auto length = bundle_integer(config.at("max_length"), "max_length", 2,
                                       std::numeric_limits<std::int32_t>::max() - 2);
    const auto vocabulary = section(context.reader, "tokenizer.json");
    auto tokenizer = make_tokenizer(std::string_view(vocabulary.data(), vocabulary.size()));
    const auto width =
        bundle_integer(config.at("vocabulary"), "vocabulary", 1, std::numeric_limits<int>::max());
    if (tokenizer->vocabulary_size() != width)
        throw std::runtime_error(
            "nystromformer vocabulary size differs from the bundle configuration");
    const auto plan = section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("nystromformer engine failed to load");
    validate_engine(*engine, length, width);
    return new Pipeline(std::move(engine), std::move(tokenizer), static_cast<std::size_t>(length));
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/luke/runtime/relation_input.h"
#include "families/luke/runtime/token_id.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
namespace trtmc::luke {
namespace {
class Pipeline final : public internal::IModel, public internal::ITextEntityPairToRelationScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::unique_ptr<ITokenizer> tokenizer,
             nlohmann::json cfg)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), cfg_(std::move(cfg)) {}
    const char* task() const noexcept override { return "text_entity_pair_to_relation_scores"; }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextEntityPairToRelationScores>(*this)};
    }
    internal::LabelScoresResult run(const internal::TextEntityPairToRelationScoresRequest& input,
                                    internal::ConfigView config) override {
        internal::validate_config({}, config);
        auto encoded = encode_relation(*tokenizer_, input, cfg_);
        const int64_t length = cfg_.at("sequence_length"), mention = cfg_.at("max_mention_length");
        const auto tensor = [](std::vector<int32_t>& values, std::vector<int64_t> shape) {
            Tensor result;
            result.data = values.data();
            result.shape = std::move(shape);
            result.dtype = DType::kInt32;
            return result;
        };
        const auto outputs = engine_->forward(
            {{"input_ids", tensor(encoded.ids, {length})},
             {"attention_mask", tensor(encoded.valid, {length})},
             {"position_ids", tensor(encoded.positions, {length})},
             {"entity_position_ids", tensor(encoded.entity_positions, {2, mention})}});
        const auto found = outputs.find("relation_logits");
        const auto labels = cfg_.at("labels").get<std::vector<std::string>>();
        if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
            found->second.numel() != labels.size() || !found->second.data)
            throw std::runtime_error("Invalid LUKE relation score output");
        const auto* data = static_cast<const float*>(found->second.data);
        internal::LabelScoresResult result;
        result.scores.assign(data, data + labels.size());
        result.labels = labels;
        result.kind = internal::ScoreKind::Logit;
        for (const float score : result.scores)
            if (!std::isfinite(score))
                throw std::runtime_error("Nonfinite LUKE relation score");
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::unique_ptr<ITokenizer> tokenizer_;
    nlohmann::json cfg_;
};
std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || !found->length)
        throw std::runtime_error(std::string("LUKE bundle lacks ") + name);
    return reader.read_section(name);
}
} // namespace
} // namespace trtmc::luke
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("luke does not support --kv-cache-size");
    using namespace trtmc;
    if (context.kv_cache_size_bytes ||
        context.reader.info().task != "text_entity_pair_to_relation_scores")
        throw std::invalid_argument(
            "LUKE requires entity relation scores without an external cache");
    const auto raw = luke::section(context.reader, "runtime.json");
    const auto cfg = nlohmann::json::parse(raw.begin(), raw.end());
    const int64_t length = cfg.at("sequence_length"), mention = cfg.at("max_mention_length"),
                  vocab = cfg.at("vocab_size");
    if (length < 8 || length > 512 || mention < 1 || mention > 512 || vocab <= 0 ||
        vocab > INT32_MAX || cfg.at("labels").empty())
        throw std::runtime_error("Invalid LUKE relation profile");
    const auto& markers = cfg.at("entity_markers");
    if (!markers.is_array() || markers.size() != 2)
        throw std::runtime_error("LUKE entity_markers must be an array of two token IDs");
    for (const auto& marker : markers)
        luke::checked_token_id(marker, vocab, "Invalid LUKE entity marker ID");
    for (const auto field : {"bos_token_id", "eos_token_id", "pad_token_id"})
        luke::checked_token_id(cfg.at(field), vocab, "Invalid LUKE special token");
    const auto plan = luke::section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("LUKE engine failed to load");
    const auto data = luke::section(context.reader, "tokenizer.json");
    auto tokenizer = CreateBpeTokenizer(data.data(), data.size(), false);
    return new luke::Pipeline(std::move(engine), std::move(tokenizer), cfg);
}

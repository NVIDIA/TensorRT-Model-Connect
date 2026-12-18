/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/ranking.h"
#include "trtmc/runtime/family_factory.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace {
using namespace trtmc::internal;
class RankingModel final : public IModel, public IStructuredRanking {
  public:
    explicit RankingModel(std::string mode) : mode_(std::move(mode)) {}
    const char* task() const noexcept override { return mode_.c_str(); }
    std::vector<TaskInstance> task_bindings() override {
        if (mode_ == "disabled")
            return {};
        if (mode_ == "legacy_only")
            return {bind_single_score_ranking_v1(*this, {fields_, 1})};
        std::vector<TaskInstance> tasks{bind<IStructuredRanking>(*this, {fields_, 1})};
        if (mode_ == "structured_ranking" || mode_ == "bad_v1")
            tasks.push_back(bind_single_score_ranking_v1(*this, {fields_, 1}));
        return tasks;
    }
    StructuredRankingResult run(const StructuredRankingRequest& request,
                                ConfigView config) override {
        if (mode_ == "must_not_run")
            throw std::runtime_error("invalid input reached fixture execution");
        const auto scale = config_get<double>(config, {fields_, 1}, "scale").value();
        const RankingFeatureView *continuous = nullptr, *counts = nullptr, *times = nullptr;
        for (const auto& f : request.features) {
            if (f.name == "continuous")
                continuous = &f;
            if (f.name == "counts")
                counts = &f;
            if (f.name == "times")
                times = &f;
        }
        if (!continuous || !counts || !times || continuous->type != RankingFeatureType::Float32 ||
            counts->type != RankingFeatureType::Int32 || times->type != RankingFeatureType::Int64 ||
            continuous->bytes.size() != 16 || counts->bytes.size() != 8 ||
            times->bytes.size() != 16)
            throw std::invalid_argument("fixture requires three mixed typed features");
        float x[4];
        std::int32_t n[2];
        std::int64_t t[2];
        std::memcpy(x, continuous->bytes.data(), sizeof(x));
        std::memcpy(n, counts->bytes.data(), sizeof(n));
        std::memcpy(t, times->bytes.data(), sizeof(t));
        RankingScores scores{{}, ScoreKind::Logit};
        for (std::size_t i = 0; i < 4; ++i)
            scores.values.push_back(float(scale * (x[i] + n[i / 2] + (t[i / 2] >> 40))));
        stats_.peak_bytes = 128;
        if (mode_ == "bad_kind")
            scores.kind = static_cast<ScoreKind>(77);
        if (mode_ == "bad_scores")
            scores.values[0] = std::numeric_limits<float>::quiet_NaN();
        StructuredRankingResult result;
        if (mode_ == "empty")
            return result;
        auto& outputs = result.outputs;
        if (mode_ == "indices") {
            outputs.push_back({"indices", {2}, std::vector<std::int64_t>{t[0], t[1]}});
            return result;
        }
        outputs.push_back({"logits", {2, 2}, std::move(scores)});
        if (mode_ == "no_axes")
            outputs[0].shape.clear();
        if (mode_ == "bad_shape")
            outputs[0].shape = {2, 3};
        if (mode_ == "overflow")
            outputs[0].shape = {INT64_MAX, INT64_MAX};
        if (mode_ == "zero_extent")
            outputs[0].shape = {2, 0};
        if (mode_ == "empty_name")
            outputs[0].name.clear();
        if (mode_ == "mixed" || mode_ == "bad_v1")
            outputs.push_back({"ids", {2, 1}, std::vector<std::int64_t>{t[0], -1}});
        if (mode_ == "duplicate")
            outputs.push_back({"logits", {2}, std::vector<std::int32_t>{1, 0}});
        if (mode_ == "bad_probability")
            outputs.push_back({"prob", {2}, RankingScores{{0.5F, 1.1F}, ScoreKind::Probability}});
        if (mode_ == "heads") {
            for (int head = 1; head <= 12; ++head)
                outputs.push_back({"head" + std::to_string(head),
                                   {2, 2},
                                   RankingScores{{0, .5F, 1, .25F}, ScoreKind::Probability}});
            outputs.push_back({"positions", {2, 2}, std::vector<std::int32_t>{1, 0, 0, 1}});
            outputs.push_back({"mask", {2, 2}, std::vector<std::int32_t>{1, 1, 0, 1}});
        }
        return result;
    }
    RankingCacheStats ranking_cache_stats() const override {
        return mode_ == "no_cache" ? RankingCacheStats{} : stats_;
    }
    void configure_cache_budget(std::uint64_t bytes, double ratio) override {
        if (mode_ == "no_cache")
            throw UnsupportedTask("fixture has no cache");
        if (!std::isfinite(ratio) || ratio < 0 || ratio > 1 || (bytes && ratio))
            throw std::invalid_argument("invalid fixture cache budget");
        const auto budget = bytes ? bytes : ratio ? std::uint64_t(1000000 * ratio) : 1024;
        if (budget < stats_.reserved_bytes)
            throw std::invalid_argument("fixture cache budget too small");
        stats_.budget_bytes = budget;
    }

  private:
    std::string mode_;
    ConfigField fields_[1] = {
        {"scale", ConfigKind::F64, ConfigValue{1.0}, "Fixture score multiplier"}};
    RankingCacheStats stats_{true, 1024, 128, 0, 0, 0, 0};
};
} // namespace
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new RankingModel(context.reader.info().task);
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/ranking.h"

#include "api_internal.h"
#include "trtmc/ranking.h"

#include <cmath>
#include <limits>
#include <set>

namespace trtmc::api {
namespace {
internal::RankingFeatureView feature_view(const trtmc_ranking_feature_v1& input) {
    const auto name = string_view(input.name);
    require(!name.empty(), "ranking feature name is empty");
    std::uint64_t size = input.type == TRTMC_RANKING_INT64 ? 8 : 4;
    require(input.type == TRTMC_RANKING_FLOAT32 || input.type == TRTMC_RANKING_INT32 ||
                input.type == TRTMC_RANKING_INT64,
            "unknown ranking feature type");
    const auto shape = checked_span(input.shape, input.rank);
    require(!shape.empty(), "ranking feature rank is zero");
    for (const auto extent : shape) {
        require(extent >= 0, "ranking feature extent is negative");
        require(!extent || size <= std::numeric_limits<std::uint64_t>::max() /
                                       static_cast<std::uint64_t>(extent),
                "ranking feature shape overflows");
        size *= static_cast<std::uint64_t>(extent);
    }
    require(size == input.byte_size, "ranking feature byte size differs from shape");
    const auto bytes = checked_span(static_cast<const std::uint8_t*>(input.data), input.byte_size);
    return {name, static_cast<internal::RankingFeatureType>(input.type), shape, bytes};
}

void require_valid_scores(const internal::RankingScores& scores) {
    if (scores.kind != internal::ScoreKind::Logit &&
        scores.kind != internal::ScoreKind::Probability &&
        scores.kind != internal::ScoreKind::Unbounded)
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned an invalid ranking score kind"};
    for (float score : scores.values)
        if (!std::isfinite(score) ||
            (scores.kind == internal::ScoreKind::Probability && (score < 0 || score > 1)))
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned an invalid ranking score"};
}

trtmc_ranking_output_v2 output_view(const internal::RankingOutput& output) {
    if (output.shape.empty())
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned a ranking output without axes"};
    std::uint64_t count = 1;
    for (const auto extent : output.shape) {
        if (extent <= 0 || count > std::numeric_limits<std::uint64_t>::max() / extent)
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "invalid ranking output shape"};
        count *= extent;
    }
    trtmc_ranking_output_v2 view{};
    view.name = borrowed_string(output.name);
    view.shape = output.shape.data();
    view.rank = output.shape.size();
    const auto set_data = [&](const auto& values, std::uint32_t type) {
        if (values.size() != count)
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "ranking output size differs from shape"};
        view.type = type;
        view.data = values.data();
        view.byte_size = values.size() * sizeof(values[0]);
    };
    if (const auto* scores = std::get_if<internal::RankingScores>(&output.data)) {
        set_data(scores->values, TRTMC_RANKING_FLOAT32);
        require_valid_scores(*scores);
        view.score_kind = static_cast<std::uint32_t>(scores->kind);
    } else if (const auto* values = std::get_if<std::vector<std::int32_t>>(&output.data)) {
        set_data(*values, TRTMC_RANKING_INT32);
    } else {
        set_data(std::get<std::vector<std::int64_t>>(output.data), TRTMC_RANKING_INT64);
    }
    return view;
}

struct RankingStorage final : ResultStorage {
    explicit RankingStorage(internal::StructuredRankingResult result, bool single_score)
        : value(std::move(result)) {
        if (value.outputs.empty())
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned no ranking outputs"};
        views.reserve(value.outputs.size());
        std::set<std::string_view> names;
        for (const auto& output : value.outputs) {
            if (output.name.empty() || !names.insert(output.name).second)
                throw ApiFailure{TRTMC_INTERNAL_ERROR, "empty or duplicate ranking output name"};
            views.push_back(output_view(output));
        }
        if (single_score && !is_score_matrix())
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "ranking v1 requires one score matrix"};
    }
    bool is_score_matrix() const {
        return views.size() == 1 && views.front().type == TRTMC_RANKING_FLOAT32 &&
               views.front().rank == 2;
    }
    internal::StructuredRankingResult value;
    std::vector<trtmc_ranking_output_v2> views;
};

// Both tables use the current family implementation. A v1-only plugin may
// have been built with the old C++ result layout, so never call it as v2.
template <std::uint32_t Major>
constexpr internal::TaskKey ranking_key{internal::IStructuredRanking::kTask, Major, 0};

template <std::uint32_t Major>
internal::IStructuredRanking& ranking_family(trtmc_model* model) {
    auto& family = require_interface<internal::IStructuredRanking>(model, ranking_key<Major>.id);
    if constexpr (Major == 1) {
        if (task_implementation(model_owner(model), ranking_key<1>) != &family)
            throw ApiFailure{TRTMC_VERSION_MISMATCH, "incompatible ranking v1 binding"};
    }
    return family;
}

template <std::uint32_t Major>
trtmc_status TRTMC_CALL run_ranking(trtmc_model* model,
                                    const trtmc_structured_ranking_request_v1* request,
                                    const trtmc_config_view_v1* config, trtmc_result** out,
                                    trtmc_error** error) noexcept {
    if (out)
        *out = nullptr;
    return guarded(error, [&] {
        require(request && out, "ranking request or result output is null");
        const std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = ranking_family<Major>(model);
        const ConvertedConfig options(config);
        validate_task_config(model_owner(model), ranking_key<Major>, options.view());
        const auto inputs = checked_span(request->features, request->feature_count);
        require(!inputs.empty(), "ranking features are required");
        std::vector<internal::RankingFeatureView> features;
        std::set<std::string_view> names;
        features.reserve(inputs.size());
        for (const auto& input : inputs) {
            auto feature = feature_view(input);
            require(names.insert(feature.name).second, "duplicate ranking feature name");
            features.push_back(feature);
        }
        *out = make_result<RankingStorage>(
            family.run({{features.data(), features.size()}}, options.view()), Major == 1);
    });
}
trtmc_status TRTMC_CALL ranking_view(const trtmc_result* result,
                                     trtmc_candidate_scores_view_v1* out,
                                     trtmc_error** error) noexcept {
    if (out)
        *out = {};
    return guarded(error, [&] {
        require(out, "ranking result view output is null");
        const auto& storage = require_result<RankingStorage>(result);
        require(storage.is_score_matrix(), "ranking result is not a single score matrix");
        const auto& scores = storage.views.front();
        out->scores = {static_cast<const float*>(scores.data), scores.byte_size / sizeof(float),
                       static_cast<std::uint64_t>(scores.shape[0]),
                       static_cast<std::uint64_t>(scores.shape[1])};
        out->kind = scores.score_kind;
    });
}
trtmc_status TRTMC_CALL ranking_outputs(const trtmc_result* result,
                                        trtmc_structured_ranking_result_view_v2* out,
                                        trtmc_error** error) noexcept {
    if (out)
        *out = {};
    return guarded(error, [&] {
        require(out, "ranking outputs view is null");
        const auto& views = require_result<RankingStorage>(result).views;
        *out = {views.data(), views.size()};
    });
}
template <std::uint32_t Major>
trtmc_status TRTMC_CALL cache_stats(trtmc_model* model, trtmc_ranking_cache_stats_v1* out,
                                    trtmc_error** error) noexcept {
    if (out)
        *out = {};
    return guarded(error, [&] {
        require(out, "ranking cache statistics output is null");
        const std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = ranking_family<Major>(model);
        const auto stats = family.ranking_cache_stats();
        *out = {stats.supported ? 1U : 0U, stats.budget_bytes, stats.reserved_bytes,
                stats.used_bytes,          stats.peak_bytes,   stats.active_sequences,
                stats.allocation_failures};
    });
}
template <std::uint32_t Major>
trtmc_status TRTMC_CALL configure_cache(trtmc_model* model, std::uint64_t bytes, double ratio,
                                        trtmc_error** error) noexcept {
    return guarded(error, [&] {
        const std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = ranking_family<Major>(model);
        family.configure_cache_budget(bytes, ratio);
    });
}
const trtmc_structured_ranking_api_v1 ranking_api = {
    {1, 0, sizeof(trtmc_structured_ranking_api_v1)},
    run_ranking<1>,
    ranking_view,
    cache_stats<1>,
    configure_cache<1>};
const trtmc_structured_ranking_api_v2 ranking_api_v2 = {
    {2, 0, sizeof(trtmc_structured_ranking_api_v2)},
    run_ranking<2>,
    ranking_outputs,
    cache_stats<2>,
    configure_cache<2>};
} // namespace
Span<const TaskBinding> ranking_task_bindings() noexcept {
    static const TaskBinding bindings[] = {
        {internal::IStructuredRanking::kTask, 1, 0, &ranking_api.header},
        {internal::IStructuredRanking::kTask, 2, 0, &ranking_api_v2.header}};
    return {bindings};
}
} // namespace trtmc::api

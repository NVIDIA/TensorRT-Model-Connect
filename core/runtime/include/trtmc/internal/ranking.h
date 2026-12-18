/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/config.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/scores.h"

#include <variant>

namespace trtmc::internal {

enum class RankingFeatureType : std::uint32_t { Float32 = 1, Int32 = 2, Int64 = 3 };
struct RankingFeatureView {
    std::string_view name;
    RankingFeatureType type;
    Span<const std::int64_t> shape;
    Span<const std::uint8_t> bytes; // Contiguous host storage, borrowed through run.
};
struct StructuredRankingRequest {
    // One native scoring operation. The family owns required feature names,
    // tensor axes, batch/profile constraints, padding and preprocessing.
    Span<const RankingFeatureView> features;
};
struct RankingScores {
    std::vector<float> values;
    ScoreKind kind{ScoreKind::Unbounded};
};
struct RankingOutput {
    std::string name;
    std::vector<std::int64_t> shape;
    // Each score head has its own interpretation. Integer selections and layouts
    // retain their exact type and can have different axes from the scores.
    std::variant<RankingScores, std::vector<std::int32_t>, std::vector<std::int64_t>> data;
};
struct StructuredRankingResult {
    std::vector<RankingOutput> outputs;
};
struct RankingCacheStats {
    bool supported{false};
    std::uint64_t budget_bytes{}, reserved_bytes{}, used_bytes{}, peak_bytes{};
    std::uint64_t active_sequences{}, allocation_failures{};
};
class IStructuredRanking {
  public:
    using TaskInterface = IStructuredRanking;
    static constexpr std::string_view kTask = "structured_ranking";
    virtual ~IStructuredRanking() = default;
    virtual StructuredRankingResult run(const StructuredRankingRequest&, ConfigView) = 0;
    virtual RankingCacheStats ranking_cache_stats() const { return {}; }
    // Exactly one nonzero cap, or both zero to use the family default. The
    // family owns ratio accounting, range checks, admission and lifecycle.
    virtual void configure_cache_budget(std::uint64_t, double) {
        throw UnsupportedTask("ranking cache configuration is unsupported");
    }
};

template <>
constexpr TaskKey contract_key<IStructuredRanking>() noexcept {
    return {IStructuredRanking::kTask, 2, 0};
}

// Opt in only when the complete result is one FP32 [row, candidate] matrix.
inline TaskInstance bind_single_score_ranking_v1(IStructuredRanking& implementation,
                                                 Span<const ConfigField> fields = {}) noexcept {
    return {{IStructuredRanking::kTask, 1, 0}, &implementation, fields};
}
} // namespace trtmc::internal

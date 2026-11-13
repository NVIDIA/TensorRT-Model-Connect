/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/luke/runtime/tokenizer.h"
#include "trtmc/internal/features.h"

#include <nlohmann/json.hpp>
namespace trtmc::luke {
struct EncodedRelation {
    std::vector<int32_t> ids, valid, positions, entity_positions;
};
EncodedRelation encode_relation(const ITokenizer&,
                                const internal::TextEntityPairToRelationScoresRequest&,
                                const nlohmann::json&);
} // namespace trtmc::luke

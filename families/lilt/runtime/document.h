/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/lilt/runtime/tokenizer.h"
#include "trtmc/internal/features.h"

namespace trtmc::lilt {

struct Document {
    std::vector<int32_t> ids, mask, positions, layout;
    std::vector<internal::DocumentFeatureToken> tokens;
};

Document encode_document(const Tokenizer& tokenizer,
                         const internal::DocumentWordsToTokenFeaturesRequest& input, size_t length);

} // namespace trtmc::lilt

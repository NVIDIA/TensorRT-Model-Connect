/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/musicflamingo/runtime/runtime_config.h"
#include "families/musicflamingo/runtime/tokenizer.h"
#include "trtmc/internal/language.h"

namespace trtmc::musicflamingo {

struct Clip {
    internal::AudioView view;
    std::int64_t conv_frames;
    std::int64_t tokens;
};

struct Prompt {
    std::vector<std::int32_t> ids;
    std::vector<Clip> clips;
};

Prompt make_prompt(const internal::AudioTextToTextRequest& request, const RuntimeConfig& config,
                   const ITokenizer& tokenizer);

} // namespace trtmc::musicflamingo

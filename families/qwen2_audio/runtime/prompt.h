/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/qwen2_audio/runtime/runtime_config.h"
#include "families/qwen2_audio/runtime/tokenizer.h"
#include "trtmc/internal/language.h"

namespace trtmc::qwen2_audio {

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

} // namespace trtmc::qwen2_audio

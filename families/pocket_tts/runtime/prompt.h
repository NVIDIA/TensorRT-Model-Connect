/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace trtmc::pocket_tts {

struct Prompt {
    std::string text;
    std::int64_t words;
};

Prompt prepare_prompt(std::string_view input);

} // namespace trtmc::pocket_tts

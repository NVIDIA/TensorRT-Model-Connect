/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "tokenizer.h"
#include "trtmc/runtime/trt_module.h"

#include <string_view>

namespace trtmc::cosmos2_5 {

void require_safe_label(std::string_view response);
void check_guard_prompt(ITrtModule& module, const Tokenizer& tokenizer, std::string_view prefix,
                        std::string_view suffix, std::string_view prompt);

} // namespace trtmc::cosmos2_5

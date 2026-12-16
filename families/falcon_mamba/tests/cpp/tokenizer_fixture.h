/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct TokenizerFixture {
    std::vector<std::vector<std::int32_t>> prefixes;
    std::string overflow_prompt;
    std::int64_t overflow_budget{};
};
TokenizerFixture read_tokenizer_fixture(const char* bundle_path,
                                        const std::vector<std::string>& prompts);

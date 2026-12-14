/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <trtmc/trtmc.h>
#ifdef __cplusplus
#include <nlohmann/json.hpp>
void check_gptj_sdk(const char*, const char*, const nlohmann::json&, const nlohmann::json&);
extern "C" {
#endif
typedef struct {
    trtmc_i32_view prefix, generated;
    trtmc_string_view text;
    int64_t limit;
} GptjSample;
int check_gptj_c(const char*, const char*, const GptjSample*, size_t);
#ifdef __cplusplus
}
#endif

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <trtmc/trtmc.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    trtmc_string_view prompt, negative;
    int64_t steps;
    double guidance;
    trtmc_f32_view initial, expected;
} AnimaReplay;

int verify_anima_c(const char* path, const char* root, const AnimaReplay* cases, size_t count);
#ifdef __cplusplus
}
#endif

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <trtmc/trtmc.h>
#ifdef __cplusplus
extern "C" {
#endif
int flint_check_c(const char* bundle, const char* root, trtmc_i32_view prefix,
                  trtmc_i32_view expected, trtmc_string_view expected_text, int64_t budget);
#ifdef __cplusplus
}
#endif

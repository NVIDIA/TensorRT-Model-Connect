/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    trtmc_i32_view ids;
    trtmc_image_input_v1 image;
    trtmc_f32_matrix_view_v1 expected;
} ColQwen2Case;
int colqwen2_check_c(const char*, const char*, const ColQwen2Case*, size_t);
#ifdef __cplusplus
}
#endif

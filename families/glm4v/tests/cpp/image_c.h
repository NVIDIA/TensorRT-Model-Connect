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
    trtmc_image_input_v1 image;
    trtmc_string_view prompt, system;
    int64_t limit;
    int chat;
    trtmc_i32_view ids;
    trtmc_string_view text;
} ImageCase;

int verify_image_c(const char* path, const char* root, const ImageCase* cases, size_t count);
#ifdef __cplusplus
}
#endif

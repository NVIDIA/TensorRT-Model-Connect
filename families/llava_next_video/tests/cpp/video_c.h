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
    trtmc_image_input_v1 frames[2];
    trtmc_string_view prompt;
    int64_t limit;
    trtmc_i32_view ids;
    trtmc_string_view text;
} VideoCase;

int verify_video_c(const char* path, const char* root, const VideoCase* cases, size_t count);
#ifdef __cplusplus
}
#endif

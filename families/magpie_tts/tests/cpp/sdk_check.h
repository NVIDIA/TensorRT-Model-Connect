/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int magpie_check_c(const char* bundle, const char* runtime, const char* prompt, int64_t budget,
                   int64_t seed, int chunk_frames, const float* data, size_t size);
#ifdef __cplusplus
}
#endif

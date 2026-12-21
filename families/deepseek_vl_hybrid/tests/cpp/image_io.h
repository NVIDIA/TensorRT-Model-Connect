/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif
unsigned char* deepseek_vl_hybrid_load_rgb(const char* path, int* width, int* height);
void deepseek_vl_hybrid_free_rgb(unsigned char* pixels);
#ifdef __cplusplus
}
#endif

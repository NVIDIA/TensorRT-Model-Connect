/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <trtmc/decision.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef int (*clef_check_view)(void*, size_t, const char*, const trtmc_scored_decision_view_v1*);
int check_clef_c(const char* path, const char* root,
                 const trtmc_visual_decision_record_request_v1* cases, size_t count, void* data,
                 clef_check_view check);
#ifdef __cplusplus
}
#endif

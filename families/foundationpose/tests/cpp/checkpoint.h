/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/perception.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed from the legacy qualification capture for this test process. */
typedef struct {
    const float *poses, *rendered, *observed;
    size_t hypotheses;
    uint32_t stage;
    size_t iteration;
} foundationpose_batch;
typedef struct {
    const foundationpose_batch* registration;
    size_t batch_count;
    foundationpose_batch update;
    const float *refined, *scores, *tracked;
    int64_t best;
    float diameter;
} foundationpose_capture;

int foundationpose_check_c(const char* bundle, const char* runtime,
                           const foundationpose_capture* capture);
#ifdef __cplusplus
}
#endif

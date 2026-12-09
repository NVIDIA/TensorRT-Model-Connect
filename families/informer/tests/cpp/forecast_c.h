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
    trtmc_series_covariates_request_v1 request;
    const float* expected;
} InformerForecastCase;
int check_informer_c(const char* path, const char* runtime_root, const InformerForecastCase* cases,
                     size_t count);
#ifdef __cplusplus
}
#endif

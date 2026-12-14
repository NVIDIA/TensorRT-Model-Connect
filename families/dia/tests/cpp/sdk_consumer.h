/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <trtmc/audio.h>
#include <trtmc/trtmc.h>
#ifdef __cplusplus
#include <nlohmann/json_fwd.hpp>
void check_dia_sdk(const char*, const char*, const nlohmann::json&, const nlohmann::json&,
                   const char*);
extern "C" {
#endif
struct DiaSample {
    trtmc_string_view text;
    int32_t budget;
    int32_t seed;
    trtmc_f32_view expected;
};
int check_dia_c(const char* bundle, const char* root, const struct DiaSample* cases, size_t count);
#ifdef __cplusplus
}
#endif

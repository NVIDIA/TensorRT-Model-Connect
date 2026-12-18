/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <trtmc/trtmc.h>
#ifdef __cplusplus
#include <nlohmann/json.hpp>
void check_encodec_sdk(const char*, const char*, const nlohmann::json&, const nlohmann::json&);
extern "C" {
#endif
struct EncodecSample {
    trtmc_f32_view input, expected_pcm;
    trtmc_i32_view expected_codes;
};
int check_encodec_c(const char* bundle, const char* root, const struct EncodecSample* samples,
                    size_t count, trtmc_string_view expected_id);
#ifdef __cplusplus
}
#endif

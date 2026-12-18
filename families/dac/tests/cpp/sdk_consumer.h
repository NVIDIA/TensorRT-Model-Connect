/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <trtmc/trtmc.h>
#ifdef __cplusplus
#include <nlohmann/json.hpp>
std::string check_dac_sdk(const char*, const char*, const nlohmann::json&, const nlohmann::json&);
extern "C" {
#endif
struct DacSample {
    trtmc_f32_view input, expected_pcm;
    trtmc_i32_view expected_codes;
};
int check_dac_c(const char* bundle, const char* root, const struct DacSample* samples, size_t count,
                trtmc_string_view expected_id);
#ifdef __cplusplus
}
#endif

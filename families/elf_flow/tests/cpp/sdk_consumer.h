/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <trtmc/numeric.h>
#include <trtmc/text.h>
#include <trtmc/trtmc.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    trtmc_i32_view ids;
    trtmc_string_view text;
} ElfExpected;

typedef struct {
    trtmc_string_view source;
    trtmc_latent_conditioned_text_request_v1 replay;
    trtmc_config_view_v1 primary_options, replay_options;
    ElfExpected primary_output, replay_output;
} ElfSample;

int check_elf_c(const char* path, const char* runtime_root, const ElfSample* sample);
#ifdef __cplusplus
}
#endif

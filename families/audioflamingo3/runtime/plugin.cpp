/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/audioflamingo3/runtime/model.h"
#include "trtmc/runtime/family_factory.h"

#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("audioflamingo3 does not support --kv-cache-size");
    return trtmc::audioflamingo3::create_model(context);
}

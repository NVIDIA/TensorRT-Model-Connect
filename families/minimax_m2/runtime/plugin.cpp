/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("minimax_m2 does not support --kv-cache-size");
    return new trtmc::minimax_m2::Pipeline(context.reader, context.backend);
}

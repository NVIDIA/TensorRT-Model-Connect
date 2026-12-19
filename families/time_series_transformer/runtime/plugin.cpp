/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/time_series_transformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("time_series_transformer does not support --kv-cache-size");
    const auto load = [&](const char* name) {
        const auto* entry = context.reader.find_section(name);
        if (!entry || !entry->length)
            throw std::runtime_error(std::string("time series forecast bundle missing ") + name);
        const auto data = context.reader.read_section(name);
        return context.backend.create_module(data.data(), data.size(), {});
    };
    auto encoder = load("encoder.plan");
    auto decoder = load("decoder.plan");
    return new trtmc::time_series_transformer::Pipeline(std::move(encoder), std::move(decoder));
}

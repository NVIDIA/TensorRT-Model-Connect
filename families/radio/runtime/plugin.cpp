/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/radio/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <utility>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("radio does not support --kv-cache-size");
    const auto* section = context.reader.find_section("model.plan");
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("C-RADIO bundle requires a model.plan section");
    const auto plan = context.reader.read_section("model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    return new trtmc::radio::Pipeline(std::move(engine), context.reader.info().task);
}

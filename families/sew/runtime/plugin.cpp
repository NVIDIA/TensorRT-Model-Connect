/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sew/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("sew does not support --kv-cache-size");
    if (context.reader.info().task != "audio_to_frame_features")
        throw std::invalid_argument("sew bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::sew::RuntimeConfig config{j.at("input_samples").get<int32_t>(),
                                     j.at("sample_rate").get<int32_t>(),
                                     j.at("frames").get<int32_t>(),
                                     j.at("width").get<int32_t>(),
                                     j.at("frame_stride_samples").get<uint64_t>(),
                                     j.at("first_frame_center_samples").get<double>()};
    const auto plan = context.reader.read_section("engine.plan");
    return new trtmc::sew::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                    config);
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/voice_isolator/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().task != trtmc::internal::IAudioToAudio::kTask)
        throw std::invalid_argument("voice_isolator requires the audio_to_audio task");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("voice_isolator does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("voice_isolator missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
    for (const auto& item : {std::pair{"schema_version", 1},
                             {"sample_rate", 48000},
                             {"samples", 384000},
                             {"n_fft", 2048},
                             {"hop_length", 480},
                             {"frames", 801}}) {
        const auto& value = config.at(item.first);
        if (!value.is_number_integer() || value != item.second)
            throw std::invalid_argument("voice_isolator unsupported runtime geometry");
    }
    if (config.at("mode") != "offline" || config.at("correction_bound") != 0.5)
        throw std::invalid_argument("voice_isolator unsupported runtime semantics");
    const auto plan = section("isolate.plan");
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    return new trtmc::voice_isolator::Pipeline(std::move(module));
}

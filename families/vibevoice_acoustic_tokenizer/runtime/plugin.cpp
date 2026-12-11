/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vibevoice_acoustic_tokenizer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    // clang-format off
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("vibevoice_acoustic_tokenizer does not support --kv-cache-size");
    // clang-format on
    const auto& info = context.reader.info();
    if (info.task != trtmc::internal::IAudioToAudio::kTask)
        throw std::invalid_argument(
            "vibevoice_acoustic_tokenizer requires the audio_to_audio task");
    const auto* encode = context.reader.find_section("encode.plan");
    const auto* decode = context.reader.find_section("decode.plan");
    // Public builds also carry the core-owned provenance record.
    const auto unexpected_section = std::any_of(
        info.sections.begin(), info.sections.end(), [](const trtmc::BundleSectionInfo& entry) {
            return entry.name != "encode.plan" && entry.name != "decode.plan" &&
                   entry.name != "trtmc.provenance.json";
        });
    if (!encode || encode->length == 0 || !decode || decode->length == 0 || unexpected_section)
        throw std::runtime_error(
            "vibevoice_acoustic_tokenizer requires nonempty encode.plan and decode.plan sections");

    const auto load = [&](const trtmc::BundleSectionInfo& section) {
        const auto plan = context.reader.read_section(section.name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    auto encoder = load(*encode);
    auto decoder = load(*decode);
    return new trtmc::vibevoice_acoustic_tokenizer::Pipeline(std::move(encoder),
                                                             std::move(decoder));
}

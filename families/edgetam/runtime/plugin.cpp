/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/edgetam/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::edgetam {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

} // namespace
} // namespace trtmc::edgetam

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("edgetam does not support --kv-cache-size");
    const auto metadata = trtmc::edgetam::parse_runtime_json(
        trtmc::edgetam::require_section(context.reader, "runtime.json"));
    const auto vision_plan = trtmc::edgetam::require_section(context.reader, "vision_encoder.plan");
    const auto decoder_plan = trtmc::edgetam::require_section(context.reader, "mask_decoder.plan");

    trtmc::ModuleCreateOptions options{};
    auto vision_engine =
        context.backend.create_module(vision_plan.data(), vision_plan.size(), options);
    if (!vision_engine || !vision_engine->ok())
        throw std::runtime_error("EdgeTAM vision encoder engine failed to load");
    vision_engine->set_timing_label("edgetam.vision_encoder");

    auto decoder_engine =
        context.backend.create_module(decoder_plan.data(), decoder_plan.size(), options);
    if (!decoder_engine || !decoder_engine->ok())
        throw std::runtime_error("EdgeTAM mask decoder engine failed to load");
    decoder_engine->set_timing_label("edgetam.mask_decoder");

    return new trtmc::edgetam::EdgeTamPipeline(std::move(vision_engine), std::move(decoder_engine),
                                               metadata, context.reader.info().task);
}

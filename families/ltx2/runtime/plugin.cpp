/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::ltx2 {
namespace {

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* entry = bundle.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("LTX-2 missing bundle section: ") + name);
    return bundle.read_section(name);
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    const auto plan = section(context.reader, name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("LTX-2 cannot load engine: ") + name);
    module->set_timing_label(name);
    return module;
}

} // namespace
} // namespace trtmc::ltx2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::ltx2;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ltx2 does not support --kv-cache-size");
    if (context.reader.info().family != "ltx2" ||
        context.reader.info().task != "text_to_audio_video")
        throw std::invalid_argument("LTX-2 requires its text_to_audio_video bundle");
    auto config = parse_runtime_config(section(context.reader, "runtime.json"));
    const auto tokenizer = section(context.reader, "tokenizer.json");
    Modules modules{load(context, "text.plan"), load(context, "connectors.plan"),
                    load(context, "joint.plan"), load(context, "video_decode.plan"),
                    load(context, "audio_decode.plan")};
    return new Pipeline(std::move(modules), std::move(config),
                        Tokenizer(std::string(tokenizer.begin(), tokenizer.end())));
}

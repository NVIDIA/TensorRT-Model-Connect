/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/donut/runtime/bundle_config.h"
#include "families/donut/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <utility>

namespace trtmc::donut {
namespace {

std::vector<char> require_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("missing Donut bundle section: ") + name);
    return reader.read_section(name);
}

std::vector<std::string> read_labels(const BundleReader& reader) {
    const auto bytes = require_section(reader, "runtime.json");
    return parse_labels({bytes.data(), bytes.size()});
}

} // namespace
} // namespace trtmc::donut

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("donut does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToClassScores::kTask)
        throw std::invalid_argument("Donut requires its image classification task");
    auto labels = trtmc::donut::read_labels(context.reader);
    const auto plan = trtmc::donut::require_section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    return new trtmc::donut::Pipeline(std::move(engine), std::move(labels));
}

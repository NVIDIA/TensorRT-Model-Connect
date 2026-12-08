/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mgp_str/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::mgp_str {
namespace {

constexpr std::size_t kMaxPlanBytes = std::size_t{4} << 30;

void validate_bundle_envelope(const BundleInfo& info) {
    if (info.family != "mgp_str")
        throw std::runtime_error("mgp_str plugin received bundle for family: " + info.family);
    if (info.backend != "trt")
        throw std::runtime_error("mgp_str plugin requires backend 'trt', got: " + info.backend);
    if (info.task != trtmc::internal::IImagesTextToText::kTask)
        throw std::runtime_error("mgp_str bundle declares unsupported task: " + info.task);

    const std::unordered_set<std::string> allowed{
        "model.plan", "runtime.json",           "vocabularies.json", "vocabulary_provenance.json",
        "NOTICE",     "APACHE_LICENSE_2_0.txt", "_trtmc.provenance",
    };
    std::unordered_set<std::string> seen;
    for (const auto& sec : info.sections) {
        if (sec.length == 0 || allowed.count(sec.name) == 0 || !seen.insert(sec.name).second)
            throw std::runtime_error("mgp_str bundle has unexpected or empty section: " + sec.name);
    }
}

std::vector<char> require_section(const BundleReader& bundle, const char* name,
                                  std::size_t max_bytes) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("mgp_str bundle section is missing or empty: ") +
                                 name);
    if (section->length > max_bytes)
        throw std::runtime_error(std::string("mgp_str bundle section exceeds maximum size: ") +
                                 name);
    return bundle.read_section(name);
}

} // namespace
} // namespace trtmc::mgp_str

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::mgp_str;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mgp_str does not support --kv-cache-size");
    if (std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("mgp_str requires the TensorRT backend");
    validate_bundle_envelope(context.reader.info());

    const auto runtime_bytes =
        require_section(context.reader, "runtime.json", kMaxRuntimeJsonBytes);
    auto config =
        parse_runtime_config(std::string_view(runtime_bytes.data(), runtime_bytes.size()));

    const auto vocab_bytes =
        require_section(context.reader, "vocabularies.json", kMaxVocabJsonBytes);
    auto decoder =
        parse_vocabularies(std::string_view(vocab_bytes.data(), vocab_bytes.size()), config);

    const auto plan_bytes = require_section(context.reader, "model.plan", kMaxPlanBytes);
    auto engine = context.backend.create_module(plan_bytes.data(), plan_bytes.size(),
                                                trtmc::ModuleCreateOptions{});
    if (!engine || !engine->ok())
        throw std::runtime_error("mgp_str TensorRT engine failed to load");

    verify_engine_io(*engine, config);
    return new MgpstrPipeline(std::move(config), std::move(engine), std::move(decoder));
}

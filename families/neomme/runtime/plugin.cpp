/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/neomme/runtime/pipeline.h"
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

namespace trtmc::neomme {
namespace {

void validate_bundle_envelope(const BundleInfo& info, const IBackend& backend) {
    if (info.family != "neomme")
        throw std::invalid_argument("neomme factory received bundle for family: " + info.family);
    if (info.backend != "trt" || std::string_view(backend.name()) != "trt")
        throw std::invalid_argument("neomme supports only the trt backend");
    if (info.task != internal::IImageToTokenFeatures::kTask &&
        info.task != internal::ITextToTokenFeatures::kTask &&
        info.task != internal::IMaskedTextToTokenScores::kTask) {
        throw std::invalid_argument("neomme bundle declares unsupported task: " + info.task);
    }

    const std::unordered_set<std::string> required{"runtime.json", "tokenizer.json", "engine.plan"};
    std::unordered_set<std::string> seen;
    std::size_t required_seen = 0;
    for (const auto& sec : info.sections) {
        if (sec.length == 0 || !seen.insert(sec.name).second)
            throw std::runtime_error("neomme bundle has duplicate or empty section: " + sec.name);
        if (required.count(sec.name) != 0) {
            ++required_seen;
        } else if (sec.name != "trtmc.provenance.json") {
            throw std::runtime_error("neomme bundle has unexpected section: " + sec.name);
        }
    }
    if (required_seen != required.size())
        throw std::runtime_error("neomme bundle is missing required sections");
}

std::vector<char> require_section(const BundleReader& reader, const char* name,
                                  std::uint64_t maximum_bytes) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0 || section->length > maximum_bytes) {
        throw std::runtime_error("neomme bundle section is missing, empty, or oversized: " +
                                 std::string(name));
    }
    return reader.read_section(name);
}

} // namespace
} // namespace trtmc::neomme

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("neomme does not support --kv-cache-size");
    const auto& info = context.reader.info();
    neomme::validate_bundle_envelope(info, context.backend);

    const auto runtime_bytes = neomme::require_section(context.reader, "runtime.json", 1ULL << 20);
    auto config = neomme::parse_runtime_config(runtime_bytes.data(), runtime_bytes.size());

    const auto tok_bytes = neomme::require_section(context.reader, "tokenizer.json", 64ULL << 20);
    auto tokenizer = std::make_shared<neomme::NeoMMETokenizer>(
        neomme::NeoMMETokenizer::from_json_bytes(tok_bytes.data(), tok_bytes.size()));

    const auto plan_bytes = neomme::require_section(context.reader, "engine.plan", 8ULL << 30);
    ModuleCreateOptions options;
    auto engine = context.backend.create_module(plan_bytes.data(), plan_bytes.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("neomme TensorRT engine failed to load");

    return new neomme::NeoMMEPipeline(std::move(engine), std::move(tokenizer), std::move(config),
                                      info.task);
}

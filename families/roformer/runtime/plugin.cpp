/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::roformer {
namespace {

constexpr std::uint64_t kMaxConfigSectionBytes = 64ULL * 1024ULL;
constexpr std::uint64_t kMaxVocabSectionBytes = 16ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxSplitsSectionBytes = 8ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxPlanSectionBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;

std::vector<char> require_section(const BundleReader& bundle, const char* name,
                                  std::uint64_t max_bytes) {
    const auto* entry = bundle.find_section(name);
    if (entry == nullptr || entry->length == 0)
        throw std::invalid_argument(std::string("Missing RoFormer bundle section: ") + name);
    if (entry->length > max_bytes)
        throw std::invalid_argument(std::string("Oversized RoFormer bundle section: ") + name);
    return bundle.read_section(name);
}

} // namespace
} // namespace trtmc::roformer

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::roformer;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("roformer does not support --kv-cache-size");
    const auto& info = context.reader.info();
    if (info.family != "roformer" || info.backend != "trt" ||
        info.task != trtmc::internal::IMaskedTextToTokenScores::kTask ||
        std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("Unsupported RoFormer bundle header or backend: " + info.task);
    std::size_t family_sections = 0;
    for (const auto& sec : info.sections) {
        if (std::string_view(sec.name).substr(0, 6) == "trtmc.")
            continue;
        ++family_sections;
    }
    if (family_sections != 4)
        throw std::invalid_argument("Unexpected RoFormer bundle section count");

    const auto config_bytes =
        require_section(context.reader, "runtime.json", kMaxConfigSectionBytes);
    const auto config = parse_runtime_config({config_bytes.data(), config_bytes.size()});

    const auto vocab_bytes = require_section(context.reader, "vocab.txt", kMaxVocabSectionBytes);
    const auto splits_bytes = require_section(context.reader, "splits.txt", kMaxSplitsSectionBytes);
    auto tokenizer = SmilesSpeTokenizer::create({vocab_bytes.data(), vocab_bytes.size()},
                                                {splits_bytes.data(), splits_bytes.size()}, config);

    const auto plan_bytes = require_section(context.reader, "model.plan", kMaxPlanSectionBytes);
    auto encoder = context.backend.create_module(plan_bytes.data(), plan_bytes.size(), {});
    return new RoFormerPipeline(std::move(encoder), std::move(tokenizer), config);
}

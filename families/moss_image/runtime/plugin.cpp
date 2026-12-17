/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr int32_t kVocabLimit = 248320;
constexpr std::uint64_t kMaxTokenizerBytes = 64ULL * 1024ULL * 1024ULL;

bool is_allowed_section(std::string_view name) {
    return name == "tokenizer.json" || name == "text_encoder.plan" || name == "transformer.plan" ||
           name == "vae.plan" || name.rfind("trtmc.", 0) == 0;
}

std::vector<char> require_section(const trtmc::BundleReader& bundle, const std::string& name,
                                  std::uint64_t max_bytes = 0) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("MOSS-Image bundle section is missing or empty: " + name);
    if (max_bytes != 0 && section->length > max_bytes)
        throw std::runtime_error("MOSS-Image bundle section exceeds limit: " + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("moss_image does not support --kv-cache-size");
    const auto& info = context.reader.info();
    if (info.family != "moss_image")
        throw std::invalid_argument("moss_image plugin requires family moss_image");
    if (info.task != trtmc::internal::ITextToImage::kTask)
        throw std::invalid_argument("moss_image bundles serve only text_to_image");
    if (info.backend != "trt")
        throw std::invalid_argument("moss_image bundles require the trt backend");
    for (const auto& section : info.sections) {
        if (!is_allowed_section(section.name))
            throw std::runtime_error("MOSS-Image bundle contains unexpected section: " +
                                     section.name);
    }
    const auto tokenizer_bytes =
        require_section(context.reader, "tokenizer.json", kMaxTokenizerBytes);
    auto& backend = context.backend;
    const auto& reader = context.reader;
    const trtmc::moss_image::ModuleLoader loader = [&backend, &reader](const std::string& name) {
        const auto plan = require_section(reader, name);
        auto module = backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("MOSS-Image could not deserialize " + name);
        module->set_timing_label("moss_image." + name);
        return module;
    };
    trtmc::moss_image::Qwen3BpeTokenizer tokenizer(
        std::string_view(tokenizer_bytes.data(), tokenizer_bytes.size()), kVocabLimit);
    return new trtmc::moss_image::Pipeline(loader, std::move(tokenizer));
}

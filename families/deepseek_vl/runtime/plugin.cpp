/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl/runtime/geometry.h"
#include "families/deepseek_vl/runtime/pipeline.h"
#include "families/deepseek_vl/runtime/runtime_config.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>

namespace trtmc::deepseek_vl {
namespace {

std::vector<char> read(const BundleReader& reader, const char* name, std::uint64_t limit,
                       bool exact = false) {
    const auto* item = reader.find_section(name);
    if (!item || !item->length || item->length > limit || (exact && item->length != limit))
        throw std::runtime_error(std::string("DeepSeek-VL invalid bundle section: ") + name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> load(IBackend& backend, const BundleReader& reader, const char* name) {
    auto plan = read(reader, name, 8ULL << 30U);
    auto module = backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("DeepSeek-VL engine failed to load: ") + name);
    module->set_timing_label(std::string("deepseek_vl/") + name);
    return module;
}

} // namespace
} // namespace trtmc::deepseek_vl

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::deepseek_vl;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deepseek_vl does not support --kv-cache-size");
    if (context.reader.info().family != "deepseek_vl" ||
        context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("DeepSeek-VL invalid family or task");
    const auto runtime = read(context.reader, "runtime.json", 4096);
    const auto options = parse_runtime_config({runtime.data(), runtime.size()});
    const auto data = read(context.reader, "tokenizer.json", 16U << 20U);
    Tokenizer tokenizer({data.data(), data.size()});
    auto embedding = read(context.reader, "embedding.bin",
                          static_cast<std::uint64_t>(kVocabulary) * kWidth * 2, true);
    auto vision = load(context.backend, context.reader, "vision.plan");
    auto decoder = load(context.backend, context.reader, "decoder.plan");
    return new Pipeline(std::move(vision), std::move(decoder), std::move(embedding),
                        std::move(tokenizer), options.capacity, options.default_output_tokens);
}

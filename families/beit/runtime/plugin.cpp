/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/beit/runtime/image_preprocess.h"
#include "families/beit/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace trtmc::beit {
namespace {

std::vector<char> require_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("missing BEiT bundle section: ") + name);
    return reader.read_section(name);
}

std::vector<std::string> read_labels(const BundleReader& reader) {
    const auto bytes = require_section(reader, "runtime.json");
    const auto spec = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto& image_size = spec.at("image_size");
    if (!image_size.is_number_unsigned() || image_size.get<std::uint64_t>() != kImageSize ||
        spec.at("vocabulary_id") != kVocabularyId)
        throw std::runtime_error("BEiT bundle has invalid image size or class vocabulary");
    auto labels = spec.at("labels").get<std::vector<std::string>>();
    const std::unordered_set<std::string> unique(labels.begin(), labels.end());
    if (labels.size() != kClassCount || unique.size() != kClassCount || unique.count("") != 0)
        throw std::runtime_error("BEiT bundle must declare 16 distinct class names");
    return labels;
}

} // namespace
} // namespace trtmc::beit

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("beit does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToClassScores::kTask)
        throw std::invalid_argument("BEiT requires its image classification task");
    auto labels = trtmc::beit::read_labels(context.reader);
    const auto plan = trtmc::beit::require_section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    return new trtmc::beit::Pipeline(std::move(engine), std::move(labels));
}

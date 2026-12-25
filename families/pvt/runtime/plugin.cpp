/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pvt does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToClassScores::kTask)
        throw std::invalid_argument("pvt requires image_to_class_scores, rebuild the bundle");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("pvt missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    auto positive_int = [&](const char* name) {
        const auto& value = json.at(name);
        if (!value.is_number_unsigned() || value == 0 ||
            value.get<std::uint64_t>() > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument(std::string("pvt invalid runtime field: ") + name);
        return value.get<std::int32_t>();
    };
    if (positive_int("schema_version") != 1)
        throw std::invalid_argument("pvt unsupported runtime schema");

    trtmc::PvtPreprocessConfig preprocess;
    preprocess.input_image_h = preprocess.input_image_w = positive_int("image_size");
    preprocess.resample = static_cast<trtmc::PvtResample>(positive_int("resample"));
    if (preprocess.resample != trtmc::PvtResample::kBilinear &&
        preprocess.resample != trtmc::PvtResample::kBicubic)
        throw std::invalid_argument("pvt unsupported resize filter");
    preprocess.image_mean = json.at("image_mean").get<std::vector<float>>();
    preprocess.image_std = json.at("image_std").get<std::vector<float>>();
    if (preprocess.image_mean.size() != 3 || preprocess.image_std.size() != 3 ||
        !std::all_of(preprocess.image_mean.begin(), preprocess.image_mean.end(),
                     [](float x) { return std::isfinite(x); }) ||
        !std::all_of(preprocess.image_std.begin(), preprocess.image_std.end(),
                     [](float x) { return std::isfinite(x) && x > 0; }))
        throw std::invalid_argument("pvt invalid RGB normalization");

    const auto classes = positive_int("num_classes");
    auto labels = json.at("labels").get<std::vector<std::string>>();
    auto vocabulary_id = json.at("vocabulary_id").get<std::string>();
    const auto plan = section("classifier.plan");
    return new trtmc::pvt::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                    std::move(preprocess), classes, std::move(labels),
                                    std::move(vocabulary_id));
}

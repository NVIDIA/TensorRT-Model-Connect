/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt_v2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pvt_v2 does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToClassScores::kTask)
        throw std::invalid_argument("pvt_v2 requires image_to_class_scores");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("pvt_v2 missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    if (std::find(data.begin(), data.end(), 0) != data.end())
        throw std::invalid_argument("pvt_v2 runtime metadata contains a NUL byte");
    using Json = nlohmann::json;
    std::set<std::string> keys;
    const auto json = Json::parse(
        data.begin(), data.end(), [&](int depth, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::key &&
                (depth != 1 || !keys.insert(value.get<std::string>()).second))
                throw std::invalid_argument(
                    "pvt_v2 runtime metadata requires unique top-level keys");
            return true;
        });
    const auto require = [&](const char* key, std::uint64_t expected) {
        const auto& value = json.at(key);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() != expected)
            throw std::invalid_argument(std::string("pvt_v2 invalid metadata field: ") + key);
    };
    require("schema_version", 1);
    require("image_size", 224);
    require("num_classes", 1000);
    require("resample", 2);
    const auto channels = [&](const char* field) {
        const auto& array = json.at(field);
        if (!array.is_array() || array.size() != 3)
            throw std::invalid_argument(std::string("pvt_v2 requires three channels for ") + field);
        std::vector<float> result;
        result.reserve(3);
        for (const auto& element : array) {
            if (!element.is_number())
                throw std::invalid_argument(std::string("pvt_v2 requires numbers for ") + field);
            const auto value = element.get<double>();
            if (!std::isfinite(value) || value < -4.0 || value > 4.0)
                throw std::invalid_argument(std::string("pvt_v2 normalization out of range for ") +
                                            field);
            result.push_back(static_cast<float>(value));
        }
        return result;
    };
    trtmc::PvtV2PreprocessConfig preprocess;
    preprocess.image_mean = channels("image_mean");
    preprocess.image_std = channels("image_std");
    trtmc::validate_pvt_v2_preprocess(preprocess);
    const auto plan = section("classifier.plan");
    return new trtmc::pvt_v2::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                       std::move(preprocess));
}

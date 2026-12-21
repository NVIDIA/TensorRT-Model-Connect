/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ijepa/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::ijepa {
namespace {

constexpr std::int32_t kBilinear = 2;
constexpr std::uint64_t kMaxImageSide = 4096;
constexpr std::uint64_t kMaxHiddenSize = 16384;
constexpr double kExpectedRescale = 1.0 / 255.0;

nlohmann::json parse_unique_json(const char* data, std::size_t size) {
    struct DuplicateKeyGuard {
        std::vector<std::unordered_set<std::string>> key_stack;

        bool operator()(int, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
            if (event == nlohmann::json::parse_event_t::object_start) {
                key_stack.emplace_back();
            } else if (event == nlohmann::json::parse_event_t::object_end) {
                if (!key_stack.empty())
                    key_stack.pop_back();
            } else if (event == nlohmann::json::parse_event_t::key) {
                const auto key = parsed.get<std::string>();
                if (!key_stack.empty() && !key_stack.back().insert(key).second)
                    throw std::runtime_error("ijepa runtime.json contains duplicate key: " + key);
            }
            return true;
        }
    };

    DuplicateKeyGuard guard;
    return nlohmann::json::parse(data, data + size, std::ref(guard));
}

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t require_uint_range(const nlohmann::json& json, const char* name, std::uint64_t minimum,
                                std::uint64_t maximum) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned())
        throw std::runtime_error(std::string("ijepa runtime.json has invalid ") + name);
    const auto parsed = value.get<std::uint64_t>();
    if (parsed < minimum || parsed > maximum)
        throw std::runtime_error(std::string("ijepa runtime.json has out-of-range ") + name);
    return static_cast<std::int32_t>(parsed);
}

std::vector<float> require_triple(const nlohmann::json& json, const char* name, double minimum,
                                  double maximum) {
    const auto& entries = json.at(name);
    if (!entries.is_array() || entries.size() != 3)
        throw std::runtime_error(std::string("ijepa runtime.json has invalid ") + name);
    std::vector<float> values;
    values.reserve(3);
    for (const auto& entry : entries) {
        if (!entry.is_number())
            throw std::runtime_error(std::string("ijepa runtime.json has invalid ") + name);
        const auto value = entry.get<double>();
        if (!std::isfinite(value) || value < minimum || value > maximum)
            throw std::runtime_error(std::string("ijepa runtime.json has invalid ") + name);
        values.push_back(static_cast<float>(value));
    }
    return values;
}

double require_rescale_factor(const nlohmann::json& json) {
    const auto& value = json.at("rescale_factor");
    if (!value.is_number())
        throw std::runtime_error("ijepa runtime.json has invalid rescale_factor");
    const double parsed = value.get<double>();
    if (!std::isfinite(parsed) || std::abs(parsed - kExpectedRescale) > 1e-12)
        throw std::runtime_error("ijepa runtime.json has unsupported rescale_factor");
    return parsed;
}

std::string require_task(const BundleReader& bundle) {
    const auto& task = bundle.info().task;
    if (task != internal::IImageToTokenAndPooledFeatures::kTask &&
        task != internal::IImageToTokenFeatures::kTask &&
        task != internal::IImageToPooledFeatures::kTask) {
        throw std::runtime_error("ijepa bundle declares an unsupported task: " + task);
    }
    return task;
}

} // namespace

RuntimeConfig parse_runtime_config(const char* data, std::size_t size) {
    const auto json = parse_unique_json(data, size);
    if (!json.is_object())
        throw std::runtime_error("ijepa runtime.json must be a JSON object");

    RuntimeConfig config;
    config.preprocess.input_image_h = require_uint_range(json, "input_image_h", 1, kMaxImageSide);
    config.preprocess.input_image_w = require_uint_range(json, "input_image_w", 1, kMaxImageSide);
    config.patch_h = require_uint_range(json, "patch_h", 1, kMaxImageSide);
    config.patch_w = require_uint_range(json, "patch_w", 1, kMaxImageSide);
    config.grid_rows = require_uint_range(json, "grid_rows", 1, kMaxImageSide);
    config.grid_cols = require_uint_range(json, "grid_cols", 1, kMaxImageSide);
    config.hidden_size = require_uint_range(json, "hidden_size", 1, kMaxHiddenSize);
    config.resample = require_uint_range(json, "resample", kBilinear, kBilinear);
    config.preprocess.image_mean = require_triple(json, "image_mean", 0.0, 1.0);
    config.preprocess.image_std = require_triple(json, "image_std", 1e-6, 1.0);
    config.preprocess.rescale_factor = require_rescale_factor(json);

    if (static_cast<std::int64_t>(config.grid_rows) * config.patch_h !=
            config.preprocess.input_image_h ||
        static_cast<std::int64_t>(config.grid_cols) * config.patch_w !=
            config.preprocess.input_image_w) {
        throw std::runtime_error(
            "ijepa runtime.json grid and patch sizes disagree with image size");
    }
    return config;
}

} // namespace trtmc::ijepa

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ijepa does not support --kv-cache-size");
    const auto config_data = trtmc::ijepa::require_section(context.reader, "runtime.json");
    const auto plan = trtmc::ijepa::require_section(context.reader, "model.plan");

    auto config = trtmc::ijepa::parse_runtime_config(config_data.data(), config_data.size());
    auto primary_task = trtmc::ijepa::require_task(context.reader);
    trtmc::ModuleCreateOptions options{};
    auto engine = context.backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("ijepa engine failed to load");
    return new trtmc::ijepa::Pipeline(std::move(engine), std::move(config),
                                      std::move(primary_task));
}

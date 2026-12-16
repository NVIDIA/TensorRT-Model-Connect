/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mobilenet_v1/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::mobilenet_v1 {
namespace {

constexpr std::uint64_t kBilinear = 2;
constexpr std::uint64_t kMaxEdge = 4096;
constexpr std::uint64_t kMaxClasses = 100000;

struct DuplicateKeyChecker : nlohmann::json_sax<nlohmann::json> {
    std::vector<std::unordered_set<std::string>> object_keys;
    bool duplicate_found{false};

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        object_keys.emplace_back();
        return true;
    }
    bool key(string_t& val) override {
        if (!object_keys.empty() && !object_keys.back().insert(val).second) {
            duplicate_found = true;
            return false;
        }
        return true;
    }
    bool end_object() override {
        if (!object_keys.empty())
            object_keys.pop_back();
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override {
        return false;
    }
};

nlohmann::json parse_strict_json(const std::vector<char>& data) {
    DuplicateKeyChecker checker;
    if (!nlohmann::json::sax_parse(data.begin(), data.end(), &checker)) {
        if (checker.duplicate_found)
            throw std::runtime_error("mobilenet_v1 runtime.json contains duplicate keys");
        throw std::runtime_error("mobilenet_v1 runtime.json is not valid JSON");
    }
    return nlohmann::json::parse(data.begin(), data.end());
}

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

bool require_bool(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_boolean())
        throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
    return value.get<bool>();
}

std::int32_t require_uint_range(const nlohmann::json& json, const char* name, std::uint64_t minimum,
                                std::uint64_t maximum) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned())
        throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
    const auto parsed = value.get<std::uint64_t>();
    if (parsed < minimum || parsed > maximum)
        throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
    return static_cast<std::int32_t>(parsed);
}

double require_number_range(const nlohmann::json& json, const char* name, double minimum,
                            double maximum, bool strict_min) {
    const auto& value = json.at(name);
    if (!value.is_number() || value.is_boolean())
        throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
    const auto parsed = value.get<double>();
    if (!std::isfinite(parsed) || (strict_min ? parsed <= minimum : parsed < minimum) ||
        parsed > maximum) {
        throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
    }
    return parsed;
}

std::vector<float> require_rgb_triple(const nlohmann::json& json, const char* name, double minimum,
                                      double maximum) {
    const auto& entries = json.at(name);
    if (!entries.is_array() || entries.size() != 3)
        throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
    std::vector<float> values;
    values.reserve(3);
    for (const auto& entry : entries) {
        if (!entry.is_number() || entry.is_boolean())
            throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
        const auto value = entry.get<double>();
        if (!std::isfinite(value) || value < minimum || value > maximum)
            throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
        const auto as_float = static_cast<float>(value);
        if (!std::isfinite(as_float) || as_float < static_cast<float>(minimum) ||
            as_float > static_cast<float>(maximum)) {
            throw std::runtime_error(std::string("mobilenet_v1 runtime.json has invalid ") + name);
        }
        values.push_back(as_float);
    }
    return values;
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    const auto json = parse_strict_json(data);
    if (!json.is_object())
        throw std::runtime_error("mobilenet_v1 runtime.json must be a JSON object");

    static const std::unordered_set<std::string> kAllowedKeys = {
        "input_image_h", "input_image_w", "do_resize",  "resize_shortest_edge",
        "resize_height", "resize_width",  "resample",   "do_center_crop",
        "crop_height",   "crop_width",    "do_rescale", "rescale_factor",
        "do_normalize",  "image_mean",    "image_std",  "num_classes",
        "labels",        "vocabulary_id",
    };
    for (const auto& [key, _] : json.items()) {
        if (kAllowedKeys.find(key) == kAllowedKeys.end())
            throw std::runtime_error("mobilenet_v1 runtime.json has unknown key: " + key);
    }

    RuntimeConfig config;
    config.preprocess.input_image_h = require_uint_range(json, "input_image_h", 1, kMaxEdge);
    config.preprocess.input_image_w = require_uint_range(json, "input_image_w", 1, kMaxEdge);
    config.preprocess.do_resize = require_bool(json, "do_resize");
    config.preprocess.resize_shortest_edge =
        require_uint_range(json, "resize_shortest_edge", 0, kMaxEdge);
    config.preprocess.resize_height = require_uint_range(json, "resize_height", 0, kMaxEdge);
    config.preprocess.resize_width = require_uint_range(json, "resize_width", 0, kMaxEdge);
    (void)require_uint_range(json, "resample", kBilinear, kBilinear);
    config.preprocess.do_center_crop = require_bool(json, "do_center_crop");
    config.preprocess.crop_height = require_uint_range(json, "crop_height", 1, kMaxEdge);
    config.preprocess.crop_width = require_uint_range(json, "crop_width", 1, kMaxEdge);
    config.preprocess.do_rescale = require_bool(json, "do_rescale");
    config.preprocess.rescale_factor = require_number_range(json, "rescale_factor", 0.0, 1.0, true);
    config.preprocess.do_normalize = require_bool(json, "do_normalize");
    config.preprocess.image_mean = require_rgb_triple(json, "image_mean", -10.0, 10.0);
    config.preprocess.image_std = require_rgb_triple(json, "image_std", 1e-6, 10.0);

    if (config.preprocess.do_resize) {
        const bool by_shortest = config.preprocess.resize_shortest_edge > 0 &&
                                 config.preprocess.resize_height == 0 &&
                                 config.preprocess.resize_width == 0;
        const bool by_hw = config.preprocess.resize_shortest_edge == 0 &&
                           config.preprocess.resize_height > 0 &&
                           config.preprocess.resize_width > 0;
        if (!by_shortest && !by_hw)
            throw std::runtime_error("mobilenet_v1 runtime.json has invalid resize mode");
    }
    if (config.preprocess.do_center_crop) {
        if (config.preprocess.crop_height != config.preprocess.input_image_h ||
            config.preprocess.crop_width != config.preprocess.input_image_w) {
            throw std::runtime_error("mobilenet_v1 runtime.json crop_size mismatches input size");
        }
    } else if (!config.preprocess.do_resize ||
               config.preprocess.resize_height != config.preprocess.input_image_h ||
               config.preprocess.resize_width != config.preprocess.input_image_w) {
        throw std::runtime_error("mobilenet_v1 runtime.json lacks fixed input geometry");
    }

    config.num_classes = require_uint_range(json, "num_classes", 1, kMaxClasses);
    const auto& labels_json = json.at("labels");
    if (!labels_json.is_array() ||
        labels_json.size() != static_cast<std::size_t>(config.num_classes)) {
        throw std::runtime_error("mobilenet_v1 runtime.json has invalid labels");
    }
    config.labels.reserve(labels_json.size());
    for (const auto& entry : labels_json) {
        if (!entry.is_string())
            throw std::runtime_error("mobilenet_v1 runtime.json has non-string label");
        auto label = entry.get<std::string>();
        if (label.empty())
            throw std::runtime_error("mobilenet_v1 runtime.json has empty label");
        config.labels.push_back(std::move(label));
    }
    const auto& vocab_json = json.at("vocabulary_id");
    if (!vocab_json.is_string())
        throw std::runtime_error("mobilenet_v1 runtime.json has invalid vocabulary_id");
    config.vocabulary_id = vocab_json.get<std::string>();
    if (config.vocabulary_id.empty())
        throw std::runtime_error("mobilenet_v1 runtime.json has empty vocabulary_id");
    return config;
}

std::string require_task(const BundleReader& bundle) {
    const auto& task = bundle.info().task;
    if (task != internal::IImageToClassScores::kTask)
        throw std::runtime_error("mobilenet_v1 bundle declares an unsupported task: " + task);
    return task;
}

} // namespace
} // namespace trtmc::mobilenet_v1

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mobilenet_v1 does not support --kv-cache-size");
    const auto config_data = trtmc::mobilenet_v1::require_section(context.reader, "runtime.json");
    const auto plan = trtmc::mobilenet_v1::require_section(context.reader, "model.plan");

    auto config = trtmc::mobilenet_v1::parse_config(config_data);
    auto primary_task = trtmc::mobilenet_v1::require_task(context.reader);
    trtmc::ModuleCreateOptions options{};
    auto engine = context.backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("mobilenet_v1 engine failed to load");
    return new trtmc::mobilenet_v1::Pipeline(std::move(engine), std::move(config),
                                             std::move(primary_task));
}

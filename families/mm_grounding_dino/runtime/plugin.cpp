/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mm_grounding_dino/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::mm_grounding_dino {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t positive_dimension(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned() || value == 0 ||
        value.get<std::uint64_t>() > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error(std::string("Invalid MM Grounding DINO dimension: ") + name);
    }
    return value.get<std::int32_t>();
}

float finite_float(const nlohmann::json& value, const char* name) {
    if (!value.is_number())
        throw std::runtime_error(std::string("Invalid MM Grounding DINO number: ") + name);
    const auto number = value.get<double>();
    if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max())
        throw std::runtime_error(std::string("Invalid MM Grounding DINO float range: ") + name);
    return static_cast<float>(number);
}

std::array<float, 3> triple(const nlohmann::json& json, const char* name) {
    const auto& values = json.at(name);
    if (!values.is_array() || values.size() != 3)
        throw std::runtime_error(std::string("Invalid MM Grounding DINO RGB values: ") + name);
    return {finite_float(values[0], name), finite_float(values[1], name),
            finite_float(values[2], name)};
}

MMGroundingDinoRuntimeConfig parse_config(const std::vector<char>& data) {
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    MMGroundingDinoRuntimeConfig config;
    config.preprocess.input_image_h = positive_dimension(json, "input_image_h");
    config.preprocess.input_image_w = positive_dimension(json, "input_image_w");
    config.preprocess.image_mean = triple(json, "image_mean");
    config.preprocess.image_std = triple(json, "image_std");
    config.max_text_len = positive_dimension(json, "max_text_len");
    config.num_queries = positive_dimension(json, "num_queries");
    config.d_model = positive_dimension(json, "d_model");
    config.box_threshold = finite_float(json.at("box_threshold"), "box_threshold");
    config.text_threshold = finite_float(json.at("text_threshold"), "text_threshold");
    for (std::size_t i = 0; i < config.preprocess.image_std.size(); ++i) {
        const float deviation = config.preprocess.image_std[i];
        const float mean = config.preprocess.image_mean[i];
        const float low = 0.0F - mean;
        const float high = 1.0F - mean;
        if (deviation <= 0.0F || !std::isfinite(low / deviation) ||
            !std::isfinite(high / deviation))
            throw std::runtime_error("MM Grounding DINO image_std must give finite normalization");
    }
    if (config.max_text_len < 4 || config.d_model % 2 != 0 || config.box_threshold < 0.0F ||
        config.box_threshold > 1.0F || config.text_threshold < 0.0F ||
        config.text_threshold > 1.0F) {
        throw std::runtime_error(
            "mm_grounding_dino runtime.json does not match its runtime contract");
    }
    return config;
}

void validate_bindings(const ITrtModule& engine, const MMGroundingDinoRuntimeConfig& config) {
    const auto check = [&engine](const char* name, DType dtype,
                                 const std::vector<std::int64_t>& shape, bool input) {
        const bool exists = input ? engine.has_input(name) : engine.has_output(name);
        if (!exists || engine.tensor_dtype(name) != dtype || engine.tensor_shape(name) != shape)
            throw std::runtime_error(std::string("Invalid MM Grounding DINO binding: ") + name);
    };
    if (engine.input_info().size() != 7 || engine.output_info().size() != 2)
        throw std::runtime_error("Invalid MM Grounding DINO binding count");

    const auto length = config.max_text_len;
    const auto floats = DType::kFloat32;
    check("pixel_values", floats,
          {1, 3, config.preprocess.input_image_h, config.preprocess.input_image_w}, true);
    for (const auto* name : {"input_ids", "token_type_ids", "position_ids"})
        check(name, DType::kInt32, {length}, true);
    check("text_self_attention_mask", floats, {1, length, length}, true);
    check("text_key_mask", floats, {1, 1, length}, true);
    check("text_position_embedding", floats, {1, length, config.d_model}, true);
    check("logits", floats, {1, config.num_queries, length}, false);
    check("pred_boxes", floats, {1, config.num_queries, 4}, false);
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const std::vector<char>& plan) {
    ModuleCreateOptions options{};
    auto engine = backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("mm_grounding_dino engine failed to load");
    return engine;
}

} // namespace
} // namespace trtmc::mm_grounding_dino

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mm_grounding_dino does not support --kv-cache-size");
    const auto config_data =
        trtmc::mm_grounding_dino::require_section(context.reader, "runtime.json");
    const auto plan = trtmc::mm_grounding_dino::require_section(context.reader, "detector.plan");
    const auto tokenizer_data =
        trtmc::mm_grounding_dino::require_section(context.reader, "tokenizer.json");

    auto config = trtmc::mm_grounding_dino::parse_config(config_data);
    auto tokenizer =
        trtmc::CreateMMGroundingDinoTokenizer(tokenizer_data.data(), tokenizer_data.size(),
                                              /*add_special_tokens=*/true);
    if (!tokenizer)
        throw std::runtime_error("mm_grounding_dino tokenizer failed to load");
    if (tokenizer->id_for_token("[CLS]") != 101 || tokenizer->id_for_token("[SEP]") != 102 ||
        tokenizer->id_for_token(".") != 1012 || tokenizer->id_for_token("?") != 1029)
        throw std::runtime_error("Unexpected MM Grounding DINO phrase delimiter IDs");
    auto engine = trtmc::mm_grounding_dino::load_engine(context.backend, plan);
    trtmc::mm_grounding_dino::validate_bindings(*engine, config);
    return new trtmc::MMGroundingDinoPipeline(
        std::move(engine), std::shared_ptr<trtmc::ITokenizer>(std::move(tokenizer)),
        std::move(config));
}

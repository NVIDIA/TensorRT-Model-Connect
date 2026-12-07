/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "engine_contract.h"
#include "pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "unique_json.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::cohere_compass {
namespace {

int integer(const nlohmann::json& object, const char* name, int min, int max) {
    const auto& value = object.at(name);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() < std::uint64_t(min) ||
        value.get<std::uint64_t>() > std::uint64_t(max))
        throw std::invalid_argument(std::string("invalid Cohere Compass runtime field ") + name);
    return value.get<int>();
}

std::vector<char> section(const BundleReader& reader, const char* name, std::uint64_t max) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0 || entry->length > max)
        throw std::invalid_argument(std::string("invalid Cohere Compass bundle section ") + name);
    return reader.read_section(name);
}

RuntimeConfig config(const nlohmann::json& object) {
    RuntimeConfig result{};
    auto& vision = result.vision;
    vision.patch = integer(object, "patch_size", 1, 64);
    vision.temporal = integer(object, "temporal_patch_size", 1, 8);
    vision.merge = integer(object, "merge_size", 1, 8);
    vision.position_side = integer(object, "position_side", 1, 512);
    vision.head_dim = integer(object, "vision_head_dim", 4, 256);
    vision.max_pixels = integer(object, "max_pixels", 1, 16777216);
    vision.min_pixels = integer(object, "min_pixels", 1, vision.max_pixels);
    vision.max_patches = integer(object, "max_patches", vision.merge * vision.merge, 4096);
    if (vision.head_dim % 4 != 0 ||
        vision.min_pixels > vision.max_patches * vision.patch * vision.patch)
        throw std::invalid_argument("invalid Cohere Compass vision profile");

    result.max_tokens = integer(object, "max_tokens", 2, 2048);
    result.width = integer(object, "text_width", 1, 8192);
    result.head_dim = integer(object, "text_head_dim", 2, 256);
    result.sliding_window = integer(object, "sliding_window", 1, 524288);
    result.deepstack = integer(object, "deepstack", 1, 8);
    result.vocab = integer(object, "vocab", 256, 1 << 20);
    result.bos = integer(object, "bos", 0, result.vocab - 1);
    result.eos = integer(object, "eos", 0, result.vocab - 1);
    result.image_id = integer(object, "image_id", 0, result.vocab - 1);
    result.full_attention = object.at("full_attention").get<bool>();
    result.sliding_attention = object.at("sliding_attention").get<bool>();
    if (!result.sliding_attention)
        throw std::invalid_argument("Cohere Compass expects sliding-attention layers");
    result.theta = object.at("rope_theta").get<float>();
    if (!std::isfinite(result.theta) || result.theta < 1)
        throw std::invalid_argument("invalid Cohere Compass rotary base");
    const auto& axes = object.at("rope_axes");
    if (!axes.is_array() || axes.size() * 2 != std::size_t(result.head_dim))
        throw std::invalid_argument("invalid Cohere Compass rotary axis count");
    for (const auto& axis : axes) {
        if (!axis.is_number_unsigned() || axis.get<std::uint64_t>() > 2)
            throw std::invalid_argument("invalid Cohere Compass rotary axis");
        result.axes.push_back(axis.get<int>());
    }
    return result;
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    const auto bytes = section(context.reader, name, 32ULL << 30);
    auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("failed to load Cohere Compass engine ") + name);
    return module;
}

void validate_engine(const ITrtModule& module, const std::vector<Binding>& inputs,
                     const std::vector<Binding>& outputs) {
    if (module.input_info().size() != inputs.size() ||
        module.output_info().size() != outputs.size() || module.optimization_profile_count() != 1 ||
        module.profile_idx() != 0)
        throw std::invalid_argument(
            "Cohere Compass engine has an unexpected I/O inventory or profile");
    for (const auto& input : inputs) {
        if (!module.has_input(input.name))
            throw std::invalid_argument("Cohere Compass engine input is missing: " + input.name);
        if (module.input_is_dynamic(input.name)) {
            require_binding(input, module.tensor_dtype(input.name),
                            module.input_profile_shape(input.name, 0, ProfileShapeSelector::kMin),
                            module.input_profile_shape(input.name, 0, ProfileShapeSelector::kMax));
        } else {
            const auto shape = module.tensor_shape(input.name);
            require_binding(input, module.tensor_dtype(input.name), shape, shape);
        }
    }
    for (const auto& output : outputs) {
        if (!module.has_output(output.name))
            throw std::invalid_argument("Cohere Compass engine output is missing: " + output.name);
        const auto shape = module.tensor_shape(output.name);
        require_binding(output, module.tensor_dtype(output.name), shape, shape);
    }
}

void validate_vision(const ITrtModule& engine, const RuntimeConfig& cfg) {
    const auto& vision = cfg.vision;
    const int unit = vision.merge * vision.merge;
    const int maximum = vision.max_patches;
    const int patch_width = 3 * vision.temporal * vision.patch * vision.patch;
    const auto rows = [&](std::string name, DType dtype, int columns) {
        return Binding{std::move(name), dtype, {unit, columns}, {maximum, columns}};
    };
    const std::vector<Binding> inputs{
        rows("patches", DType::kFloat32, patch_width),
        rows("position_indices", DType::kInt32, 4),
        rows("position_factors", DType::kFloat32, 4),
        rows("vision_cos", DType::kFloat32, vision.head_dim),
        rows("vision_sin", DType::kFloat32, vision.head_dim),
    };
    const Shape feature_shape{maximum / unit, cfg.width};
    std::vector<Binding> outputs{{"features", DType::kFloat32, feature_shape, feature_shape}};
    for (int i = 0; i < cfg.deepstack; ++i)
        outputs.push_back(
            {"deepstack_" + std::to_string(i), DType::kFloat32, feature_shape, feature_shape});
    validate_engine(engine, inputs, outputs);
}

void validate_decoder(const ITrtModule& engine, const RuntimeConfig& cfg) {
    const int max = cfg.max_tokens;
    const auto rows = [&](std::string name, DType dtype, int columns) {
        return Binding{std::move(name), dtype, {1, columns}, {max, columns}};
    };
    std::vector<Binding> inputs{
        {"token_ids", DType::kInt32, {1}, {max}},
        {"last_token", DType::kInt32, {1}, {1}},
        rows("image_mask", DType::kInt32, 1),
        rows("image_features", DType::kFloat32, cfg.width),
        rows("text_cos", DType::kFloat32, cfg.head_dim),
        rows("text_sin", DType::kFloat32, cfg.head_dim),
    };
    for (int i = 0; i < cfg.deepstack; ++i)
        inputs.push_back(rows("deepstack_" + std::to_string(i), DType::kFloat32, cfg.width));
    if (cfg.full_attention)
        inputs.push_back({"causal_mask", DType::kFloat32, {1, 1, 1}, {1, max, max}});
    if (cfg.sliding_attention)
        inputs.push_back({"sliding_mask", DType::kFloat32, {1, 1, 1}, {1, max, max}});
    const Shape logits{1, cfg.vocab};
    validate_engine(engine, inputs, {{"logits", DType::kFloat32, logits, logits}});
}

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cohere_compass does not support --kv-cache-size");
    if (context.reader.info().task != internal::IImagesTextToText::kTask)
        throw std::invalid_argument("unexpected Cohere Compass bundle task or cache configuration");
    const auto raw = section(context.reader, "runtime.json", 8192);
    auto settings = config(parse_unique_json({raw.data(), raw.size()}));
    const auto tables = section(context.reader, "tokenizer.json", 64ULL << 20);
    auto tokenizer = std::make_unique<Tokenizer>(std::string_view(tables.data(), tables.size()),
                                                 settings.vocab, settings.bos);
    if (settings.eos >= tokenizer->vocabulary_size() ||
        settings.image_id >= tokenizer->vocabulary_size())
        throw std::invalid_argument("Cohere Compass special token is outside the tokenizer");
    auto vision = load(context, "vision.plan");
    validate_vision(*vision, settings);
    auto decoder = load(context, "decoder.plan");
    validate_decoder(*decoder, settings);
    return new Pipeline(std::move(vision), std::move(decoder), std::move(tokenizer),
                        std::move(settings));
}

} // namespace
} // namespace trtmc::cohere_compass

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::cohere_compass::create(context);
}

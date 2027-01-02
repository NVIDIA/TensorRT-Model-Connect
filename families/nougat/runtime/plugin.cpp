/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nougat/runtime/bundle_json.h"
#include "families/nougat/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::nougat {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("nougat bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t integer(const nlohmann::json& value, std::int32_t lower, std::int32_t upper,
                     const char* name) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(lower) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(upper))
        throw std::runtime_error(std::string("nougat runtime.json has invalid ") + name);
    return value.get<std::int32_t>();
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    const auto json = parse_bundle_json(data);
    RuntimeConfig config;
    for (const auto& [name, expected] : {
             std::pair{"image_height", config.preprocess.height},
             {"image_width", config.preprocess.width},
             {"resample", 2},
             {"decoder_start_token_id", config.decoder_start_token_id},
             {"eos_token_id", config.eos_token_id},
             {"vocab_size", config.vocab_size},
             {"decoder_layers", config.layers},
             {"decoder_heads", config.heads},
             {"head_dim", config.head_dim},
             {"encoder_sequence_length", config.encoder_sequence_length},
         }) {
        integer(json.at(name), expected, expected, name);
    }
    const auto& precision = json.at("precision");
    if (precision == "fp16")
        config.work_dtype = DType::kFloat16;
    else if (precision != "fp32")
        throw std::runtime_error("nougat runtime.json names an unsupported precision");
    if (json.at("rescale_factor") != config.preprocess.rescale_factor ||
        json.at("image_mean") != nlohmann::json({0.485, 0.456, 0.406}) ||
        json.at("image_std") != nlohmann::json({0.229, 0.224, 0.225}))
        throw std::runtime_error("nougat runtime.json names unsupported image settings");

    config.max_sequence_length =
        integer(json.at("max_sequence_length"), 2, 4096, "max_sequence_length");
    const auto& special = json.at("special_token_ids");
    if (!special.is_array() || special.size() < 4 ||
        special.size() > static_cast<std::size_t>(config.vocab_size))
        throw std::runtime_error("nougat runtime.json has invalid special token ids");
    for (const auto& value : special) {
        const auto id = integer(value, 0, config.vocab_size - 1, "special_token_ids");
        if (!config.special_token_ids.empty() && id <= config.special_token_ids.back())
            throw std::runtime_error("nougat special token ids must be sorted and unique");
        config.special_token_ids.push_back(id);
    }
    for (std::int32_t control = 0; control < 4; ++control) {
        if (config.special_token_ids[control] != control)
            throw std::runtime_error(
                "nougat vocabulary must mark BOS, PAD, EOS and UNK as special");
    }
    return config;
}

std::vector<std::string> parse_vocabulary(const std::vector<char>& data) {
    return parse_bundle_json(data).get<std::vector<std::string>>();
}

ModuleExternalBinding binding(const char* name, DeviceTensor& tensor) {
    return {name, tensor.data(), tensor.nbytes()};
}

std::unique_ptr<ITrtModule> load(IBackend& backend, const std::vector<char>& plan,
                                 const std::vector<ModuleExternalBinding>& bindings,
                                 const char* name) {
    auto module =
        backend.create_module_prebound(plan.data(), plan.size(), ModuleCreateOptions{}, bindings);
    if (!module || !module->ok())
        throw std::runtime_error(std::string("nougat ") + name + " engine failed to load");
    return module;
}

// The engines must agree with runtime.json, which sizes every shared buffer
// and the cache rows the runtime writes.
void check_tensor(const ITrtModule& module, const std::string& name,
                  const std::vector<int64_t>& shape, DType dtype) {
    if (module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::runtime_error("nougat engine tensor " + name +
                                 " does not match the bundle's runtime.json");
}

void check_engines(const ITrtModule& encoder, const ITrtModule& decoder,
                   const RuntimeConfig& config) {
    const std::int64_t layers = config.layers, heads = config.heads, dim = config.head_dim;
    const std::vector<int64_t> cross{layers, heads, config.encoder_sequence_length, dim};
    const std::vector<int64_t> cache{layers, heads, config.max_sequence_length, dim};
    const std::vector<int64_t> row{layers, heads, 1, dim};
    check_tensor(encoder, "pixel_values", {1, 3, config.preprocess.height, config.preprocess.width},
                 DType::kFloat32);
    for (const auto* name : {"cross_key", "cross_value"}) {
        check_tensor(encoder, name, cross, config.work_dtype);
        check_tensor(decoder, name, cross, config.work_dtype);
    }
    for (const auto* name : {"cache_key", "cache_value"})
        check_tensor(decoder, name, cache, config.work_dtype);
    for (const auto* name : {"new_key", "new_value"})
        check_tensor(decoder, name, row, config.work_dtype);
    check_tensor(decoder, "token_id", {1}, DType::kInt32);
    check_tensor(decoder, "position", {1}, DType::kInt32);
    check_tensor(decoder, "logits", {1, config.vocab_size}, DType::kFloat32);
}

} // namespace
} // namespace trtmc::nougat

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::nougat;
    // The decode cache is sized when the bundle is built (max_sequence_length).
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("nougat does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::runtime_error("nougat bundle declares an unsupported task: " +
                                 context.reader.info().task);
    auto config = parse_config(require_section(context.reader, "runtime.json"));
    ByteLevelDetokenizer detokenizer(
        parse_vocabulary(require_section(context.reader, "id_to_token.json")),
        config.special_token_ids);
    const auto encoder_plan = require_section(context.reader, "encoder.plan");
    const auto decoder_plan = require_section(context.reader, "decoder.plan");

    auto buffers = std::make_unique<DecodeBuffers>(allocate_buffers(config));
    auto encoder = load(
        context.backend, encoder_plan,
        {binding("cross_key", buffers->cross_key), binding("cross_value", buffers->cross_value)},
        "encoder");
    auto decoder = load(
        context.backend, decoder_plan,
        {binding("cache_key", buffers->cache_key), binding("cache_value", buffers->cache_value),
         binding("cross_key", buffers->cross_key), binding("cross_value", buffers->cross_value),
         binding("new_key", buffers->new_key), binding("new_value", buffers->new_value)},
        "decoder");
    check_engines(*encoder, *decoder, config);
    return new NougatPipeline(std::move(config), std::move(buffers), std::move(encoder),
                              std::move(decoder), std::move(detokenizer));
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/granitemoehybrid/runtime/pipeline.h"
#include "families/granitemoehybrid/runtime/unique_json.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace trtmc::granitemoehybrid {
namespace {

std::vector<char> section(const BundleReader& bundle, std::string_view name, std::uint64_t limit) {
    const auto* info = bundle.find_section(name);
    if (!info || !info->length || info->length > limit)
        throw std::invalid_argument("Granite 4.0 Hybrid bundle has invalid " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t integer(const nlohmann::json& json, std::int32_t low, std::int32_t high) {
    if (!json.is_number_unsigned() || json.get<std::uint64_t>() < static_cast<std::uint64_t>(low) ||
        json.get<std::uint64_t>() > static_cast<std::uint64_t>(high))
        throw std::invalid_argument("Granite 4.0 Hybrid runtime integer is out of range");
    return json.get<std::int32_t>();
}

PipelineConfig parse_config(const std::vector<char>& bytes) {
    const auto doc = parse_unique_json({bytes.data(), bytes.size()});
    if (!doc.is_object() || doc.size() != 9)
        throw std::invalid_argument("Granite 4.0 Hybrid runtime metadata has invalid fields");
    PipelineConfig config{};
    config.vocab = integer(doc.at("vocab_size"), 256, 1048576);
    config.capacity = integer(doc.at("max_sequence_length"), 2, 32768);
    config.kv_width = integer(doc.at("kv_width"), 1, 4096);
    config.conv_width = integer(doc.at("conv_width"), 1, 33280);
    config.conv_taps = integer(doc.at("conv_taps"), 2, 16);
    const auto& precision = doc.at("precision");
    if (precision != "bf16" && precision != "fp32")
        throw std::invalid_argument("Granite 4.0 Hybrid bundle has invalid precision");
    config.dtype = precision == "bf16" ? DType::kBFloat16 : DType::kFloat32;

    const auto& types = doc.at("layer_types");
    if (!types.is_array() || types.size() < 2 || types.size() > 64)
        throw std::invalid_argument("Granite 4.0 Hybrid bundle has invalid layer types");
    for (const auto& layer : types) {
        if (layer != "attention" && layer != "mamba")
            throw std::invalid_argument("Granite 4.0 Hybrid bundle has an unknown layer type");
        config.layers.push_back({layer == "attention"});
    }
    const auto attention = std::count_if(config.layers.begin(), config.layers.end(),
                                         [](const LayerConfig& layer) { return layer.attention; });
    if (attention == 0 || static_cast<std::size_t>(attention) == types.size())
        throw std::invalid_argument("Granite 4.0 Hybrid requires both attention and Mamba layers");
    const auto& shape = doc.at("ssm_shape");
    if (!shape.is_array() || shape.size() != 3)
        throw std::invalid_argument("Granite 4.0 Hybrid bundle has invalid SSM state shape");
    for (const auto& dim : shape)
        config.ssm_shape.push_back(integer(dim, 1, 256));
    if (config.ssm_shape[0] * config.ssm_shape[1] + 2 * config.ssm_shape[2] != config.conv_width)
        throw std::invalid_argument("Granite 4.0 Hybrid bundle has inconsistent Mamba dimensions");

    const auto& stop = doc.at("eos_token_ids");
    if (!stop.is_array() || stop.empty() || stop.size() > static_cast<std::size_t>(config.vocab))
        throw std::invalid_argument("Granite 4.0 Hybrid bundle must declare EOS IDs");
    for (const auto& token : stop)
        config.stop_ids.push_back(integer(token, 0, config.vocab - 1));
    std::sort(config.stop_ids.begin(), config.stop_ids.end());
    if (std::adjacent_find(config.stop_ids.begin(), config.stop_ids.end()) != config.stop_ids.end())
        throw std::invalid_argument("Granite 4.0 Hybrid bundle repeats an EOS ID");
    return config;
}

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("granitemoehybrid does not support --kv-cache-size");
    auto config = parse_config(section(context.reader, "runtime.json", 1U << 20));
    const auto tables = section(context.reader, "tokenizer.json", 64U << 20);
    auto tokenizer =
        std::make_unique<Tokenizer>(std::string_view(tables.data(), tables.size()), config.vocab);
    std::unique_ptr<ITrtModule> module;
    {
        const auto plan = section(context.reader, "engine.plan", 8ULL << 30);
        module = context.backend.create_module(plan.data(), plan.size(), {});
    }
    return new Pipeline(std::move(module), std::move(tokenizer), std::move(config));
}

} // namespace trtmc::granitemoehybrid

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::granitemoehybrid::create(context);
}

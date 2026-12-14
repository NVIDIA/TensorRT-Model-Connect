/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nllb_moe/runtime/bundle_metadata.h"
#include "families/nllb_moe/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::nllb_moe {
namespace {

std::vector<char> read_section(const BundleReader& reader, const std::string& name) {
    const auto* section = reader.find_section(name);
    if (!section || section->length == 0)
        throw std::runtime_error("NLLB-MoE missing bundle section " + name);
    return reader.read_section(name);
}

void require_input(const ITrtModule& engine, const std::string& name, DType type,
                   const std::vector<int64_t>& shape, int64_t limit) {
    auto minimum = shape;
    auto maximum = shape;
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (shape[index] == -1) {
            minimum[index] = 1;
            maximum[index] = limit;
        }
    }
    if (!engine.has_input(name) || engine.tensor_dtype(name) != type ||
        engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != minimum ||
        engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != maximum)
        throw std::invalid_argument("NLLB-MoE stage has invalid input " + name);
}

void verify_bindings(const ITrtModule& engine, const RuntimeConfig& config, bool decoder,
                     bool first, bool router_mask) {
    if (engine.optimization_profile_count() != 1)
        throw std::invalid_argument("NLLB-MoE stage must have one optimization profile");
    const int64_t limit = config.max_sequence_length;
    if (first) {
        require_input(engine, "token_ids", DType::kInt32, {1, -1}, limit);
        require_input(engine, "position_ids", DType::kInt32, {1, -1}, limit);
    } else {
        require_input(engine, "hidden", DType::kFloat32, {1, -1, config.width}, limit);
    }
    require_input(engine, "attention_mask", DType::kFloat32, {1, 1, decoder ? -1 : 1, -1}, limit);
    if (decoder) {
        require_input(engine, "encoder_hidden", DType::kFloat32, {1, -1, config.width}, limit);
        require_input(engine, "cross_mask", DType::kFloat32, {1, 1, 1, -1}, limit);
    }
    if (router_mask)
        require_input(engine, "valid", DType::kInt32, {1, -1, 1}, limit);
    const std::size_t expected_count =
        (first ? 2U : 1U) + 1U + (decoder ? 2U : 0U) + (router_mask ? 1U : 0U);
    if (engine.input_info().size() != expected_count || engine.output_info().size() != 1 ||
        !engine.has_output("hidden_output") ||
        engine.tensor_dtype("hidden_output") != DType::kFloat32)
        throw std::invalid_argument("NLLB-MoE stage has an invalid binding set");
    const auto output = engine.tensor_shape("hidden_output");
    if (output.size() != 3 || output.front() != 1 || output.back() != config.width)
        throw std::invalid_argument("NLLB-MoE stage has invalid hidden output dimensions");
}

std::vector<Stage> load_stages(const FamilyContext& context, const nlohmann::json& entries,
                               const std::string& stack, const RuntimeConfig& config) {
    if (!entries.is_array() || entries.empty())
        throw std::invalid_argument("NLLB-MoE bundle requires " + stack + " stages");
    std::vector<Stage> stages;
    stages.reserve(entries.size());
    for (const auto& entry : entries) {
        const auto expected = stack + "-" + std::to_string(stages.size()) + ".plan";
        if (entry.at("section") != expected)
            throw std::invalid_argument("NLLB-MoE bundle has an invalid stage order");
        const auto plan = read_section(context.reader, expected);
        auto engine = context.backend.create_module(plan.data(), plan.size(), {});
        if (!engine || !engine->ok())
            throw std::runtime_error("NLLB-MoE could not create " + expected);
        const bool router_mask = entry.at("needs_router_mask").get<bool>();
        verify_bindings(*engine, config, stack == "decoder", stages.empty(), router_mask);
        stages.push_back({std::move(engine), router_mask});
    }
    return stages;
}

} // namespace
} // namespace trtmc::nllb_moe

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::nllb_moe;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("nllb_moe does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextEncoderDecoderHiddenStates::kTask)
        throw std::invalid_argument("NLLB-MoE bundle declares an unsupported task");
    const auto raw = read_section(context.reader, "runtime.json");
    const auto cfg = parse_metadata({raw.data(), raw.size()});
    const RuntimeConfig config{
        checked_dimension(cfg, "width"),
        checked_dimension(cfg, "vocab_size"),
        checked_dimension(cfg, "pad_id"),
        checked_dimension(cfg, "max_sequence_length"),
    };
    auto encoder = load_stages(context, cfg.at("encoder"), "encoder", config);
    auto decoder = load_stages(context, cfg.at("decoder"), "decoder", config);
    return new Pipeline(config, std::move(encoder), std::move(decoder));
}

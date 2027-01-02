/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/elf_flow/runtime/pipeline.h"
#include "families/elf_flow/runtime/plugin_helpers.h"
#include "families/elf_flow/runtime/runtime_config.h"
#include "trtmc/runtime/family_factory.h"

#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace trtmc::elf_flow {

namespace {

struct RuntimeConfig {
    std::int32_t max_length;
    std::int32_t max_input_length;
    std::int32_t input_dim;
    std::int32_t text_encoder_dim;
    std::int32_t vocab_size;
    float denoiser_noise_scale;
    float denoiser_p_mean;
    float denoiser_p_std;
    float timestep_epsilon;
    float latent_mean;
    float latent_std;
    std::int32_t encoder_pad_token_id;
};

constexpr std::array<std::string_view, 12> kRuntimeFields = {
    "max_length",       "max_input_length",     "input_dim",       "text_encoder_dim",
    "vocab_size",       "denoiser_noise_scale", "denoiser_p_mean", "denoiser_p_std",
    "timestep_epsilon", "latent_mean",          "latent_std",      "encoder_pad_token_id",
};

void require_exact_fields(const nlohmann::json& json) {
    if (!json.is_object())
        throw std::runtime_error("elf_flow runtime.json must be an object");
    if (json.size() != kRuntimeFields.size())
        throw std::runtime_error("elf_flow runtime.json has an unexpected field set");
    for (const auto field : kRuntimeFields) {
        if (!json.contains(std::string(field)))
            throw std::runtime_error("elf_flow runtime.json missing '" + std::string(field) + "'");
    }
}

RuntimeConfig parse_runtime_config(const std::string& text) {
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("elf_flow invalid runtime.json: " + std::string(error.what()));
    }
    require_exact_fields(json);

    const auto integer = [&](const char* name) {
        const auto& value = json.at(name);
        if (value.is_number_unsigned() && value.get<std::uint64_t>() <= INT32_MAX)
            return value.get<std::int32_t>();
        if (!value.is_number_unsigned() && value.is_number_integer()) {
            const auto n = value.get<std::int64_t>();
            if (n >= 0 && n <= INT32_MAX)
                return static_cast<std::int32_t>(n);
        }
        throw std::runtime_error(std::string("elf_flow invalid integer field: ") + name);
    };
    const auto number = [&](const char* name) {
        const auto& value = json.at(name);
        if (!value.is_number())
            throw std::runtime_error(std::string("elf_flow invalid real field: ") + name);
        const double wide = value.get<double>();
        if (!std::isfinite(wide) || std::abs(wide) > std::numeric_limits<float>::max())
            throw std::runtime_error(std::string("elf_flow field outside FP32: ") + name);
        return static_cast<float>(wide);
    };
    RuntimeConfig config{
        integer("max_length"),       integer("max_input_length"), integer("input_dim"),
        integer("text_encoder_dim"), integer("vocab_size"),       number("denoiser_noise_scale"),
        number("denoiser_p_mean"),   number("denoiser_p_std"),    number("timestep_epsilon"),
        number("latent_mean"),       number("latent_std"),        integer("encoder_pad_token_id"),
    };
    if (config.max_length <= 0 || config.max_input_length < 0 || config.input_dim <= 0 ||
        config.text_encoder_dim <= 0 || config.vocab_size <= 0 ||
        config.encoder_pad_token_id >= config.vocab_size ||
        config.max_length > INT32_MAX / config.input_dim ||
        (config.input_dim != config.text_encoder_dim &&
         config.input_dim != 2LL * config.text_encoder_dim) ||
        config.denoiser_noise_scale <= 0.0F || config.denoiser_p_std <= 0.0F ||
        config.timestep_epsilon <= 0.0F || config.latent_std <= 0.0F) {
        throw std::runtime_error("elf_flow runtime.json contains invalid dimensions or scales");
    }
    return config;
}

} // namespace

void validate_primary_task(std::string_view task) {
    if (task != ITextGeneration::kTask && task != internal::IConditionalTextGeneration::kTask &&
        task != internal::IUnconditionalTextGeneration::kTask)
        throw std::invalid_argument("elf_flow requires a supported text generation Task");
}

void validate_runtime_config_json(std::string_view json) {
    (void)parse_runtime_config(std::string(json));
}

ITask* create(const FamilyContext& context) {
    validate_primary_task(context.reader.info().task);
    const RuntimeConfig config =
        parse_runtime_config(require_text_section(context.reader, "runtime.json"));
    auto model = load_engine(context.backend, require_section(context.reader, "engine.plan"),
                             "elf_flow engine");
    auto text_encoder =
        load_engine(context.backend, require_section(context.reader, "text_encoder.plan"),
                    "elf_flow text encoder");
    auto tokenizer = create_tokenizer(context.reader);
    return new ElfFlowPipeline(
        std::move(model), config.max_length, config.max_input_length, config.input_dim,
        config.text_encoder_dim, config.vocab_size, config.denoiser_noise_scale,
        config.denoiser_p_mean, config.denoiser_p_std, config.timestep_epsilon,
        std::move(tokenizer), std::string{}, std::move(text_encoder), config.latent_mean,
        config.latent_std, config.encoder_pad_token_id, context.reader.info().task);
}

} // namespace trtmc::elf_flow

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("elf_flow does not support --kv-cache-size");
    return trtmc::elf_flow::create(context);
}

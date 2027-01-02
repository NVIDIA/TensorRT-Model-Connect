/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "diffusion_helpers.h"

#include "families/flux/runtime/profile_int.h"

#include <iostream>
#include <nlohmann/json.hpp>

namespace trtmc {
namespace {

nlohmann::json parse_runtime_object(const std::string& text) {
    auto document = nlohmann::json::parse(text);
    if (!document.is_object())
        throw std::runtime_error("runtime.json must be a JSON object");
    return document;
}

const nlohmann::json& require_member(const nlohmann::json& document, const char* key) {
    const auto found = document.find(key);
    if (found == document.end())
        throw std::runtime_error(std::string("runtime.json is missing '") + key + "'");
    return *found;
}

int32_t require_int(const nlohmann::json& document, const char* key) {
    return flux::profile_int(require_member(document, key), key);
}

int32_t optional_int(const nlohmann::json& document, const char* key, int32_t default_value) {
    return document.contains(key) ? require_int(document, key) : default_value;
}

float require_number(const nlohmann::json& document, const char* key) {
    const auto& value = require_member(document, key);
    if (!value.is_number())
        throw std::runtime_error(std::string("runtime.json '") + key + "' must be numeric");
    return value.get<float>();
}

float optional_number(const nlohmann::json& document, const char* key, float default_value) {
    return document.contains(key) ? require_number(document, key) : default_value;
}

std::string require_string(const nlohmann::json& document, const char* key) {
    const auto& value = require_member(document, key);
    if (!value.is_string())
        throw std::runtime_error(std::string("runtime.json '") + key + "' must be a string");
    return value.get<std::string>();
}

std::vector<int32_t> require_int_array(const nlohmann::json& document, const char* key) {
    const auto& value = require_member(document, key);
    if (!value.is_array())
        throw std::runtime_error(std::string("runtime.json '") + key + "' must be an array");
    std::vector<int32_t> result;
    result.reserve(value.size());
    for (const auto& element : value) {
        if (!element.is_number_integer() && !element.is_number_unsigned())
            throw std::runtime_error(std::string("runtime.json '") + key +
                                     "' must contain only integers");
        result.push_back(flux::profile_int(element, key));
    }
    return result;
}

std::vector<int32_t> optional_int_array(const nlohmann::json& document, const char* key) {
    return document.contains(key) ? require_int_array(document, key) : std::vector<int32_t>{};
}

std::string optional_string(const nlohmann::json& document, const char* key,
                            const std::string& default_value) {
    const auto it = document.find(key);
    if (it == document.end())
        return default_value;
    if (!it->is_string())
        throw std::runtime_error(std::string("runtime.json field must be a string: ") + key);
    return it->get<std::string>();
}

bool optional_int_flag(const nlohmann::json& document, const char* key, bool default_value) {
    if (!document.contains(key))
        return default_value;
    const int32_t value = require_int(document, key);
    if (value != 0 && value != 1)
        throw std::runtime_error(std::string("runtime.json '") + key + "' must be 0 or 1");
    return value != 0;
}

void load_preprocessor_weights(const nlohmann::json& index_json, const char* blob,
                               std::size_t blob_size, FluxPreprocessorWeights& w) {
    flux_preprocessor_weights::load_preprocessor_floats(
        index_json, blob, blob_size, "patch_embedding.weight", w.patch_embed_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "patch_embedding.bias", w.patch_embed_bias);
    flux_preprocessor_weights::load_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.time_embedding.0.weight",
        w.time_emb_0_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.time_embedding.0.bias", w.time_emb_0_bias);
    flux_preprocessor_weights::load_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.time_embedding.2.weight",
        w.time_emb_2_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.time_embedding.2.bias", w.time_emb_2_bias);

    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.text_embedding.weight",
        w.text_proj_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.text_embedding.bias", w.text_proj_bias);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.text_embedding_2.weight",
        w.text_proj_2_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.text_embedding_2.bias",
        w.text_proj_2_bias);

    flux_preprocessor_weights::load_preprocessor_floats(
        index_json, blob, blob_size, "context_embedder.weight", w.context_embed_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "context_embedder.bias", w.context_embed_bias);

    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.guidance_embedding.0.weight",
        w.guidance_emb_0_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.guidance_embedding.0.bias",
        w.guidance_emb_0_bias);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.guidance_embedding.2.weight",
        w.guidance_emb_2_weight);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "condition_embedder.guidance_embedding.2.bias",
        w.guidance_emb_2_bias);

    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "vae_bn.running_mean", w.vae_bn_mean);
    flux_preprocessor_weights::load_optional_preprocessor_floats(
        index_json, blob, blob_size, "vae_bn.running_var", w.vae_bn_var);
}

void finalize_preprocessor_weights(FluxPreprocessorWeights& w) {
    if (w.text_proj_weight.empty() != w.text_proj_2_weight.empty())
        throw std::runtime_error("FLUX preprocessor text embedding weights are incomplete");
    if (w.guidance_emb_0_weight.empty() != w.guidance_emb_2_weight.empty())
        throw std::runtime_error("FLUX preprocessor guidance embedding weights are incomplete");
    if (w.vae_bn_mean.empty() != w.vae_bn_var.empty())
        throw std::runtime_error(
            "FLUX preprocessor VAE batch normalization weights are incomplete");
    if (!w.patch_embed_weight.empty() && !w.patch_embed_bias.empty()) {
        const auto dit_dim = w.patch_embed_bias.size();
        if (dit_dim > INT32_MAX)
            throw std::runtime_error("FLUX patch embedding dimension exceeds int32");
        const auto width = w.patch_embed_weight.size() / static_cast<std::size_t>(dit_dim);
        if (width > INT32_MAX || w.patch_embed_weight.size() % static_cast<std::size_t>(dit_dim))
            throw std::runtime_error("FLUX invalid patch embedding dimensions");
        w.patch_dim = static_cast<int32_t>(width);
    }
    w.valid = !w.patch_embed_weight.empty() && !w.time_emb_0_weight.empty() &&
              !w.time_emb_2_weight.empty() && !w.context_embed_weight.empty();
}

FluxPreprocessorWeights parse_preprocessor_weights(const std::vector<char>& data) {
    FluxPreprocessorWeights w;
    const char* blob = nullptr;
    std::size_t blob_size = 0;
    const auto index_json =
        flux_preprocessor_weights::extract_preprocessor_index(data, blob, blob_size);
    load_preprocessor_weights(index_json, blob, blob_size, w);
    finalize_preprocessor_weights(w);

    std::cerr << "[flux] Preprocessor weights loaded: " << (w.valid ? "OK" : "INCOMPLETE")
              << " (patch_dim=" << w.patch_dim << ")\n";
    return w;
}

} // namespace

FluxDiffusionConfig make_diffusion_config(const std::string& json) {
    const auto document = parse_runtime_object(json);
    FluxDiffusionConfig dc;
    dc.scheduler = require_string(document, "scheduler");
    dc.num_inference_steps = require_int(document, "num_inference_steps");
    dc.guidance_scale = require_number(document, "guidance_scale");
    dc.flow_shift = optional_number(document, "flow_shift", 1.0F);
    dc.use_dynamic_shifting = optional_int_flag(document, "use_dynamic_shifting", false);
    dc.base_shift = optional_number(document, "base_shift", 0.5F);
    dc.max_shift = optional_number(document, "max_shift", 1.15F);
    dc.base_image_seq_len = optional_int(document, "base_image_seq_len", 256);
    dc.max_image_seq_len = optional_int(document, "max_image_seq_len", 4096);
    dc.shift_terminal = optional_number(document, "shift_terminal", 0.0F);
    dc.video_height = require_int(document, "video_height");
    dc.video_width = require_int(document, "video_width");
    dc.video_num_frames = require_int(document, "video_num_frames");
    dc.z_dim = require_int(document, "z_dim");
    dc.scale_factor_temporal = require_int(document, "scale_factor_temporal");
    dc.scale_factor_spatial = require_int(document, "scale_factor_spatial");
    dc.dit_dim = require_int(document, "dit_dim");
    dc.dit_num_heads = require_int(document, "dit_num_heads");
    dc.freq_dim = require_int(document, "freq_dim");
    dc.text_seq_len = require_int(document, "text_seq_len");
    dc.text_encoder_dim = require_int(document, "text_encoder_dim");
    dc.num_vae_caches = require_int(document, "num_vae_caches");
    dc.patch_size = require_int_array(document, "patch_size");
    dc.axes_dims_rope = optional_int_array(document, "axes_dims_rope");
    dc.rope_theta = optional_number(document, "rope_theta", 10000.0F);
    dc.guidance_embeds = optional_int_flag(document, "guidance_embeds", false);
    dc.use_rope = optional_int_flag(document, "use_rope", true);
    dc.text_template = optional_string(document, "text_template", "");
    dc.pad_token = optional_string(document, "pad_token", "<pad>");
    dc.true_cfg = optional_int_flag(document, "true_cfg", false);
    dc.vae_scaling_factor = optional_number(document, "vae_scaling_factor", 0.0F);
    dc.diffusion_backend_type = require_string(document, "diffusion_backend_type");
    return dc;
}

DiffusionParts load_diffusion_parts(IBackend* backend, const BundleReader& bundle,
                                    const std::string& json, const flux::PlanSections& plans,
                                    const ModuleCreateOptions& options,
                                    const std::string& denoiser_section_name,
                                    const ModuleCreateOptions* denoiser_options) {
    DiffusionParts parts;

    const ModuleCreateOptions& effective_denoiser_options =
        denoiser_options != nullptr ? *denoiser_options : options;
    const auto load_weights = [&] {
        const auto* weights = bundle.find_section("preprocessor.weights");
        if (weights && weights->length)
            parts.weights = parse_preprocessor_weights(bundle.read_section("preprocessor.weights"));
    };
    if (plans.chunked()) {
        load_weights();
        if (parts.weights.vae_bn_mean.empty())
            throw std::runtime_error("FLUX chunked plans require FLUX.2 preprocessor weights");
    }
    parts.denoiser = plans.load(backend, denoiser_section_name, effective_denoiser_options);
    parts.vae = plans.load(backend, "vae.plan", options);

    const auto text_encoder_count =
        flux::profile_int(nlohmann::json::parse(json).at("num_text_encoders"), "num_text_encoders");
    if (text_encoder_count <= 0 || text_encoder_count > 2)
        throw std::runtime_error("FLUX requires one or two text encoders");
    for (std::int32_t index = 0; index < text_encoder_count; ++index)
        parts.text_encoders.push_back(
            plans.load(backend, "text_encoder." + std::to_string(index) + ".plan", options));

    parts.config = make_diffusion_config(json);
    if (!plans.chunked())
        load_weights();
    parts.tokenizer = create_tokenizer_from_bundle(bundle);
    return parts;
}

} // namespace trtmc

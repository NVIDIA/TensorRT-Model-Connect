/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx_video/runtime/diffusion_helpers.h"
#include "families/ltx_video/runtime/pipeline.h"
#include "families/ltx_video/runtime/plugin_helpers.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::ltx_video_factory {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::string section_text(const BundleReader& bundle, const char* name) {
    const auto& data = require_section(bundle, name);
    return std::string(data.begin(), data.end());
}

void require_tensor(const ITrtModule& module, const char* name, bool input,
                    std::vector<int64_t> shape, std::optional<DType> fixed = std::nullopt) {
    const auto present = input ? module.has_input(name) : module.has_output(name);
    if (!present || module.tensor_shape(name) != shape)
        throw std::runtime_error(std::string("LTX engine tensor geometry mismatch: ") + name);
    const auto dtype = module.tensor_dtype(name);
    if (fixed ? dtype != *fixed
              : (dtype != DType::kFloat32 && dtype != DType::kFloat16 && dtype != DType::kBFloat16))
        throw std::runtime_error(std::string("LTX engine tensor dtype mismatch: ") + name);
}
void validate_engines(const ITrtModule& text, const ITrtModule& denoiser, const ITrtModule& vae,
                      const LTXVideoDiffusionConfig& c) {
    const int64_t lf = (c.video_num_frames - 1) / c.scale_factor_temporal + 1,
                  lh = c.video_height / c.scale_factor_spatial,
                  lw = c.video_width / c.scale_factor_spatial;
    const int64_t seq = lf * lh * lw;
    require_tensor(text, "input_ids", true, {1, c.text_seq_len}, DType::kInt32);
    require_tensor(text, "attention_mask", true, {1, c.text_seq_len}, DType::kFloat32);
    require_tensor(text, "text_embeddings", false, {1, c.text_seq_len, c.text_encoder_dim});
    require_tensor(denoiser, "hidden_states", true, {1, seq, c.z_dim});
    require_tensor(denoiser, "encoder_hidden_states", true, {1, c.text_seq_len, c.text_encoder_dim},
                   denoiser.tensor_dtype("hidden_states"));
    require_tensor(denoiser, "encoder_attention_mask", true, {1, c.text_seq_len}, DType::kFloat32);
    require_tensor(denoiser, "timestep", true, {1}, DType::kFloat32);
    require_tensor(denoiser, "sample", false, {1, seq, c.z_dim});
    require_tensor(vae, "latents", true, {1, c.z_dim, lf, lh, lw});
    require_tensor(vae, "sample", false, {1, 3, c.video_num_frames, c.video_height, c.video_width});
}
} // namespace
} // namespace trtmc::ltx_video_factory

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ltx_video does not support --kv-cache-size");
    using namespace trtmc;
    const auto runtime = ltx_video_factory::section_text(context.reader, "runtime.json");
    const auto& primary = context.reader.info().task;
    if (context.reader.info().family != "ltx_video" ||
        (primary != "text_to_video" && primary != "text_to_image" && primary != "image_generation"))
        throw std::runtime_error("Invalid LTX video family or primary Task");
    auto config = make_diffusion_config(runtime);
    const auto video_options = parse_ltx_video_options(runtime);
    validate_ltx_profile(config, video_options);
    if (primary == "text_to_image" && config.video_num_frames != 1)
        throw std::runtime_error("LTX image Task requires a one-frame bundle");
    const auto batch = nlohmann::json::parse(runtime).at("max_batch_size");
    for (const char* stage : {"dit", "text_encoder", "vae"})
        if (!batch.at(stage).is_number_integer() || batch.at(stage) != 1)
            throw std::runtime_error("LTX video requires a single fixed sample");
    ModuleCreateOptions options{};
    const auto& text_plan =
        ltx_video_factory::require_section(context.reader, "text_encoder.0.plan");
    const auto& denoiser_plan = ltx_video_factory::require_section(context.reader, "denoiser.plan");
    const auto& vae_plan = ltx_video_factory::require_section(context.reader, "vae.plan");
    auto text =
        load_trt_module_from_plan(&context.backend, &text_plan, "text_encoder.0.plan", options);
    auto denoiser =
        load_trt_module_from_plan(&context.backend, &denoiser_plan, "denoiser.plan", options);
    auto vae = load_trt_module_from_plan(&context.backend, &vae_plan, "vae.plan", options);
    auto tokenizer = create_tokenizer_from_bundle(context.reader);
    if (!tokenizer)
        throw std::runtime_error("LTX-Video bundle does not contain its required tokenizer");
    ltx_video_factory::validate_engines(*text.module, *denoiser.module, *vae.module, config);
    return new LTXVideoPipeline(std::move(text.module), std::move(denoiser.module),
                                std::move(vae.module), std::move(config), video_options,
                                std::move(tokenizer), "", primary);
}

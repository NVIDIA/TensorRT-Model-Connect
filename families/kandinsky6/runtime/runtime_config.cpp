/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/runtime_config.h"

#include "families/kandinsky6/runtime/json_utils.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace trtmc::kandinsky6 {
namespace {

std::string require_str(const nlohmann::json& obj, const char* key, bool allow_empty = false) {
    if (!obj.contains(key) || !obj.at(key).is_string())
        throw std::invalid_argument(std::string("Missing or non-string field: ") + key);
    auto s = obj.at(key).get<std::string>();
    if (!allow_empty && s.empty())
        throw std::invalid_argument(std::string("Empty string field: ") + key);
    return s;
}

std::vector<std::int32_t> require_i32_vec(const nlohmann::json& obj, const char* key,
                                          std::int32_t min_val, std::int32_t max_val) {
    if (!obj.contains(key) || !obj.at(key).is_array() || obj.at(key).empty())
        throw std::invalid_argument(std::string("Expected non-empty integer array: ") + key);
    std::vector<std::int32_t> out;
    out.reserve(obj.at(key).size());
    for (const auto& el : obj.at(key)) {
        if (el.is_boolean() || !el.is_number_integer())
            throw std::invalid_argument(std::string("Non-integer element in ") + key);
        const auto v = el.get<std::int64_t>();
        if (v < min_val || v > max_val)
            throw std::invalid_argument(std::string("Array element out of range in ") + key);
        out.push_back(static_cast<std::int32_t>(v));
    }
    return out;
}

void validate_derived_geometry(const RuntimeConfig& cfg) {
    const std::int32_t spatial_mult =
        cfg.vae_spatial_compression * std::max(cfg.patch_size[1], cfg.patch_size[2]);
    const std::int32_t height_mult = cfg.vae_spatial_compression * cfg.patch_size[1];
    const std::int32_t width_mult = cfg.vae_spatial_compression * cfg.patch_size[2];
    if (cfg.height % spatial_mult != 0 || cfg.width % spatial_mult != 0 ||
        cfg.height % height_mult != 0 || cfg.width % width_mult != 0)
        throw std::invalid_argument(
            "Runtime height/width not divisible by spatial and per-axis patch multiples");
    if (cfg.height > 1024 || cfg.width > 1024 || cfg.latent_height * cfg.latent_width > 8192)
        throw std::invalid_argument(
            "Runtime spatial dimensions exceed bounded VAE attention limits");
    if ((cfg.num_frames - 1) % cfg.vae_temporal_compression != 0)
        throw std::invalid_argument("Runtime num_frames - 1 not divisible by temporal compression");
    if (cfg.num_latent_frames != (cfg.num_frames - 1) / cfg.vae_temporal_compression + 1 ||
        cfg.latent_height != cfg.height / cfg.vae_spatial_compression ||
        cfg.latent_width != cfg.width / cfg.vae_spatial_compression) {
        throw std::invalid_argument("Runtime latent dimensions disagree with pixel dimensions");
    }
    const std::int32_t hp = cfg.latent_height / cfg.patch_size[1];
    const std::int32_t wp = cfg.latent_width / cfg.patch_size[2];
    if (cfg.patch_size[0] != 1 || cfg.num_latent_frames + 1 > 128 || hp > 128 || wp > 128)
        throw std::invalid_argument("Runtime patch grid exceeds Kandinsky 6 RoPE3D limits");
    const double raw_audio_lat = std::ceil(static_cast<double>(cfg.num_frames) / cfg.default_fps *
                                           static_cast<double>(cfg.audio_sample_rate) /
                                           static_cast<double>(2 * cfg.audio_hop_length));
    if (!std::isfinite(raw_audio_lat) || raw_audio_lat < 1.0 || raw_audio_lat > 2048.0 ||
        cfg.audio_latent_length != static_cast<std::int32_t>(raw_audio_lat)) {
        throw std::invalid_argument("Runtime audio_latent_length disagrees with derived duration");
    }
    std::int64_t rate_prod = 1;
    for (const auto r : cfg.vocoder_upsample_rates) {
        if (rate_prod > static_cast<std::int64_t>(cfg.audio_hop_length) / r)
            throw std::invalid_argument(
                "Runtime vocoder upsample rate product overflows hop_length");
        rate_prod *= r;
    }
    const std::int64_t expected_samples = static_cast<std::int64_t>(cfg.audio_latent_length) * 2 *
                                          static_cast<std::int64_t>(cfg.audio_hop_length);
    if (rate_prod != cfg.audio_hop_length || expected_samples > 32LL * 1024LL * 1024LL ||
        cfg.audio_samples != static_cast<std::int32_t>(expected_samples)) {
        throw std::invalid_argument("Runtime vocoder upsample rates disagree with audio_samples");
    }
    if (cfg.vocoder_initial_channel % (1 << cfg.vocoder_stages) != 0)
        throw std::invalid_argument("vocoder_initial_channel not divisible by 2^vocoder_stages");
    if (cfg.out_visual_dim != cfg.in_visual_dim * cfg.piflow_n_grid ||
        cfg.out_audio_dim != cfg.in_audio_dim * cfg.piflow_n_grid) {
        throw std::invalid_argument("Runtime widened output dims disagree with piflow_n_grid");
    }
    std::vector<std::int32_t> expected_tiles;
    if (cfg.num_latent_frames <= 4) {
        expected_tiles.push_back(cfg.num_latent_frames);
    } else {
        for (std::int32_t start = 0; start < cfg.num_latent_frames; start += 3) {
            const std::int32_t tl = std::min<std::int32_t>(5, cfg.num_latent_frames - start);
            if (start > 0 && tl == 1)
                continue;
            bool dup = false;
            for (const auto existing : expected_tiles) {
                if (existing == tl)
                    dup = true;
            }
            if (!dup)
                expected_tiles.push_back(tl);
        }
    }
    if (cfg.vae_decoder_tile_lengths != expected_tiles)
        throw std::invalid_argument(
            "Runtime vae_decoder_tile_lengths disagree with num_latent_frames");
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view json_text) {
    const auto root = parse_strict_json(json_text, "kandinsky6 runtime.json");
    if (!root.is_object() || require_i32(root, "version", 1, 1) != 1 ||
        require_str(root, "family") != "kandinsky6" || require_str(root, "precision") != "bf16") {
        throw std::invalid_argument("Invalid kandinsky6 runtime.json header");
    }

    RuntimeConfig cfg;
    cfg.task = require_str(root, "task");
    if (cfg.task != "text_to_audio_video" && cfg.task != "initial_image_text_to_audio_video")
        throw std::invalid_argument("Unsupported task in kandinsky6 runtime.json: " + cfg.task);

    cfg.height = require_i32(root, "height", 16, 1024);
    cfg.width = require_i32(root, "width", 16, 1024);
    cfg.num_frames = require_i32(root, "num_frames", 1, 241);
    cfg.num_latent_frames = require_i32(root, "num_latent_frames", 1, 127);
    cfg.latent_height = require_i32(root, "latent_height", 2, 256);
    cfg.latent_width = require_i32(root, "latent_width", 2, 256);
    cfg.audio_latent_length = require_i32(root, "audio_latent_length", 1, 2048);
    cfg.audio_samples = require_i32(root, "audio_samples", 8, 32 * 1024 * 1024);
    cfg.default_fps = require_finite_f64(root, "default_fps", true);
    if (cfg.default_fps > 240.0)
        throw std::invalid_argument("default_fps out of range");
    cfg.default_steps = require_i32(root, "default_steps", 1, 1000);
    cfg.default_guidance_scale = require_finite_f64(root, "default_guidance_scale", true);
    if (cfg.default_guidance_scale != 1.0)
        throw std::invalid_argument(
            "kandinsky6 PiflowScheduler requires default_guidance_scale==1.0");
    cfg.max_sequence_length = require_i32(root, "max_sequence_length", 1, 1024);
    cfg.qwen_template_prefix_tokens = require_i32(root, "qwen_template_prefix_tokens", 1, 512);
    cfg.prompt_template = require_str(root, "prompt_template");
    if (cfg.prompt_template.find("{}") == std::string::npos)
        throw std::invalid_argument("prompt_template missing '{}' placeholder");
    cfg.default_negative_prompt = require_str(root, "default_negative_prompt", true);

    cfg.qwen_chunks = require_i32(root, "qwen_chunks", 1, 128);
    cfg.dit_chunks = require_i32(root, "dit_chunks", 1, 128);
    cfg.vae_decoder_tile_lengths = require_i32_vec(root, "vae_decoder_tile_lengths", 1, 16);
    cfg.vocoder_stages = require_i32(root, "vocoder_stages", 1, 16);
    cfg.vocoder_initial_channel = require_i32(root, "vocoder_initial_channel", 32, 16384);
    cfg.vocoder_upsample_rates = require_i32_vec(root, "vocoder_upsample_rates", 2, 64);
    if (static_cast<std::int32_t>(cfg.vocoder_upsample_rates.size()) != cfg.vocoder_stages)
        throw std::invalid_argument("vocoder_upsample_rates length != vocoder_stages");

    const auto& qwen = root.at("qwen");
    cfg.qwen_vocab_size = require_i32(qwen, "vocab_size", 151665, 524288);
    cfg.qwen_hidden_size = require_i32(qwen, "hidden_size", 16, 16384);
    cfg.qwen_pad_token_id = require_i32(qwen, "pad_token_id", 0, cfg.qwen_vocab_size - 1);

    const auto& clip = root.at("clip");
    cfg.clip_vocab_size = require_i32(clip, "vocab_size", 260, 262144);
    cfg.clip_hidden_size = require_i32(clip, "hidden_size", 16, 8192);
    cfg.clip_max_length = require_i32(clip, "max_position_embeddings", 77, 77);

    const auto& tr = root.at("transformer");
    cfg.in_visual_dim = require_i32(tr, "in_visual_dim", 1, 256);
    cfg.out_visual_dim = require_i32(tr, "out_visual_dim", 2, 4096);
    cfg.in_audio_dim = require_i32(tr, "in_audio_dim", 1, 256);
    cfg.out_audio_dim = require_i32(tr, "out_audio_dim", 2, 4096);
    cfg.model_dim = require_i32(tr, "model_dim", 16, 16384);
    cfg.model_dim_a = require_i32(tr, "model_dim_a", 16, 16384);
    cfg.time_dim = require_i32(tr, "time_dim", 16, 8192);
    cfg.time_dim_a = require_i32(tr, "time_dim_a", 16, 8192);
    const auto p_vec = require_i32_vec(tr, "patch_size", 1, 16);
    const auto ax_vec = require_i32_vec(tr, "axes_dims", 2, 512);
    if (p_vec.size() != 3 || ax_vec.size() != 3)
        throw std::invalid_argument("patch_size and axes_dims must have length 3");
    for (std::size_t i = 0; i < 3; ++i) {
        if (ax_vec[i] % 2 != 0)
            throw std::invalid_argument("axes_dims entries must be even");
        cfg.patch_size[i] = p_vec[i];
        cfg.axes_dims[i] = ax_vec[i];
    }
    if (cfg.model_dim % cfg.head_dim() != 0)
        throw std::invalid_argument("model_dim not divisible by sum(axes_dims)");
    const auto& sf = tr.at("scale_factor");
    if (!sf.is_array() || sf.size() != 3)
        throw std::invalid_argument("scale_factor must have length 3");
    for (std::size_t i = 0; i < 3; ++i) {
        if (sf[i].is_boolean() || !sf[i].is_number())
            throw std::invalid_argument("scale_factor entry is not numeric");
        const double sv = sf[i].get<double>();
        if (!std::isfinite(sv) || sv <= 0.0 ||
            sv > static_cast<double>(std::numeric_limits<float>::max())) {
            throw std::invalid_argument("scale_factor entry out of positive FP32 range");
        }
        const auto sf32 = static_cast<float>(sv);
        if (!std::isfinite(sf32) || !(sf32 > 0.0F) || !std::isfinite(1.0F / sf32) ||
            !std::isfinite(128.0F / sf32)) {
            throw std::invalid_argument("scale_factor entry must be positive finite in FP32");
        }
        cfg.scale_factor[i] = sv;
    }
    cfg.visual_cond = require_bool(tr, "visual_cond");
    cfg.visual_token_type_num_embeddings =
        require_i32(tr, "visual_token_type_num_embeddings", 2, 16);
    if (!cfg.visual_cond)
        throw std::invalid_argument("kandinsky6 requires visual_cond=true");

    const auto& vae = root.at("vae");
    cfg.vae_scaling_factor = require_finite_f64(vae, "scaling_factor", true);
    if (!(cfg.vae_scaling_factor >= 1.0e-4 && cfg.vae_scaling_factor <= 1.0e4) ||
        !std::isfinite(1.0F / static_cast<float>(cfg.vae_scaling_factor))) {
        throw std::invalid_argument("vae scaling_factor must lie in [1e-4, 1e4]");
    }
    cfg.vae_spatial_compression = require_i32(vae, "spatial_compression_ratio", 2, 64);
    cfg.vae_temporal_compression = require_i32(vae, "temporal_compression_ratio", 4, 4);

    const auto& avae = root.at("audio_vae");
    cfg.audio_sample_rate = require_i32(avae, "sample_rate", 8000, 192000);
    cfg.audio_mel_bins = require_i32(avae, "mel_bins", 8, 512);
    cfg.audio_hop_length = require_i32(avae, "hop_length", 4, 8192);
    cfg.audio_scaling_factor = require_finite_f64(avae, "scaling_factor", true);
    if (!(cfg.audio_scaling_factor >= 1.0e-4 && cfg.audio_scaling_factor <= 1.0e4) ||
        !std::isfinite(1.0F / static_cast<float>(cfg.audio_scaling_factor))) {
        throw std::invalid_argument("audio_vae scaling_factor must lie in [1e-4, 1e4]");
    }

    const auto& sched = root.at("scheduler");
    cfg.num_train_timesteps = require_i32(sched, "num_train_timesteps", 1, 100000);
    cfg.piflow_shift = require_finite_f64(sched, "shift", true);
    cfg.piflow_n_grid = require_i32(sched, "n_grid", 2, 64);
    cfg.piflow_eps = require_finite_f64(sched, "eps", true);
    cfg.piflow_final_step_size_scale = require_finite_f64(sched, "final_step_size_scale", true);
    const auto sh_f32 = static_cast<float>(cfg.piflow_shift);
    const auto eps_f32 = static_cast<float>(cfg.piflow_eps);
    const auto fsc_f32 = static_cast<float>(cfg.piflow_final_step_size_scale);
    if (!(cfg.piflow_shift >= 0.5 && cfg.piflow_shift <= 1000.0) || !(sh_f32 >= 0.5F) ||
        !std::isfinite(1.0F / sh_f32) || !(cfg.piflow_eps >= 1.0e-6 && cfg.piflow_eps <= 0.5) ||
        !(eps_f32 >= 1.0e-6F) || !std::isfinite(1.0F / eps_f32) ||
        !(cfg.piflow_final_step_size_scale >= 1.0e-6 && cfg.piflow_final_step_size_scale <= 1.0) ||
        !(fsc_f32 >= 1.0e-6F)) {
        throw std::invalid_argument("Invalid PiFlow shift, eps, or final_step_size_scale");
    }
    cfg.piflow_num_policy_substeps = require_i32(sched, "num_policy_substeps", 1, 4096);

    validate_derived_geometry(cfg);
    return cfg;
}

} // namespace trtmc::kandinsky6

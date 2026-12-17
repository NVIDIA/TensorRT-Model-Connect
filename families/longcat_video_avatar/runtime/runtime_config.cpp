/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/runtime_config.h"

#include "families/longcat_video_avatar/runtime/json_utils.h"
#include "families/longcat_video_avatar/runtime/scheduler.h"

#include <algorithm>
#include <stdexcept>

namespace trtmc::longcat_video_avatar {

std::vector<std::vector<std::int64_t>> compute_vae_decoder_cache_shapes(const RuntimeConfig& cfg) {
    if (cfg.vae_dim_mult.size() < 2U ||
        cfg.vae_temperal_downsample.size() != cfg.vae_dim_mult.size() - 1U ||
        cfg.vae_base_dim <= 0 || (cfg.vae_base_dim % 2) != 0 || cfg.vae_num_res_blocks < 1 ||
        cfg.h_lat <= 0 || cfg.w_lat <= 0) {
        throw std::runtime_error("Invalid Wan VAE decoder topology in RuntimeConfig");
    }

    const std::size_t num_levels = cfg.vae_dim_mult.size();
    std::vector<std::int64_t> dec_channels(num_levels);
    for (std::size_t i = 0; i < num_levels; ++i) {
        dec_channels[i] = static_cast<std::int64_t>(cfg.vae_base_dim) *
                          static_cast<std::int64_t>(cfg.vae_dim_mult[num_levels - 1U - i]);
    }
    std::vector<bool> temp_up(cfg.vae_temperal_downsample.rbegin(),
                              cfg.vae_temperal_downsample.rend());

    std::vector<std::vector<std::int64_t>> shapes;
    auto push_cache = [&](std::int64_t c, std::int64_t h, std::int64_t w) {
        shapes.push_back({1, c, 2, h, w});
    };

    std::int64_t cur_h = cfg.h_lat;
    std::int64_t cur_w = cfg.w_lat;
    const std::int64_t mid_ch = dec_channels[0];

    push_cache(cfg.vae_z_dim, cur_h, cur_w); // conv_in
    for (int mi = 0; mi < 2; ++mi) {
        push_cache(mid_ch, cur_h, cur_w);
        push_cache(mid_ch, cur_h, cur_w);
    }

    std::int64_t prev_ch = mid_ch;
    for (std::size_t level = 0; level < num_levels; ++level) {
        const std::int64_t out_ch = dec_channels[level];
        const bool has_spatial = (level + 1U) < num_levels;
        const bool has_temporal = has_spatial && temp_up[level];
        for (std::int32_t blk = 0; blk < cfg.vae_num_res_blocks + 1; ++blk) {
            const std::int64_t in_ch = (blk == 0) ? prev_ch : out_ch;
            push_cache(in_ch, cur_h, cur_w);
            push_cache(out_ch, cur_h, cur_w);
        }
        prev_ch = out_ch;
        if (has_temporal) {
            push_cache(prev_ch, cur_h, cur_w);
        }
        if (has_spatial) {
            if ((prev_ch % 2) != 0) {
                throw std::runtime_error("Wan VAE upsampler input channels must be even");
            }
            cur_h *= 2;
            cur_w *= 2;
            prev_ch /= 2;
        }
    }

    push_cache(prev_ch, cur_h, cur_w); // conv_out
    return shapes;
}

RuntimeConfig parse_runtime_config(std::string_view raw_json) {
    const auto doc = parse_strict_json(raw_json, "runtime.json");
    if (!doc.is_object()) {
        throw std::runtime_error("runtime.json root must be an object");
    }

    RuntimeConfig cfg{};
    cfg.schema_version = require_i32(doc, "schema_version", 1, 1);
    cfg.family = require_string(doc, "family");
    cfg.task = require_string(doc, "task");
    cfg.precision = require_string(doc, "precision");

    if (cfg.family != "longcat_video_avatar") {
        throw std::runtime_error("runtime.json family must be 'longcat_video_avatar'");
    }
    if (cfg.task != "audio_image_text_to_video") {
        throw std::runtime_error("runtime.json task must be 'audio_image_text_to_video'");
    }
    if (cfg.precision != "bf16") {
        throw std::runtime_error("runtime.json precision must be 'bf16'");
    }

    cfg.height = require_i32(doc, "height", 16, 2048);
    cfg.width = require_i32(doc, "width", 16, 2048);
    cfg.num_frames = require_i32(doc, "num_frames", 5, 481);
    cfg.num_latent_frames = require_i32(doc, "num_latent_frames", 2, 121);
    cfg.h_lat = require_i32(doc, "h_lat", 2, 256);
    cfg.w_lat = require_i32(doc, "w_lat", 2, 256);
    cfg.fps = static_cast<float>(require_f64(doc, "fps", 1.0, 120.0));

    cfg.default_num_steps = require_i32(doc, "default_num_steps", 1, 200);
    cfg.distill_mix_steps = require_i32(doc, "distill_mix_steps", 0, 200);
    cfg.distill_mix_alpha = static_cast<float>(require_f64(doc, "distill_mix_alpha", 0.0, 1.0));
    cfg.num_train_timesteps = require_i32(doc, "num_train_timesteps", 10, 10000);
    cfg.flow_shift = static_cast<float>(require_f64(doc, "flow_shift", 0.01, 100.0));

    cfg.max_sequence_length = require_i32(doc, "max_sequence_length", 16, 512);
    cfg.umt5_vocab_size = require_i32(doc, "umt5_vocab_size", 16, 1000000);
    cfg.umt5_d_model = require_i32(doc, "umt5_d_model", 16, 16384);
    cfg.umt5_eos_id = require_i32(doc, "umt5_eos_id", 0, cfg.umt5_vocab_size - 1);
    cfg.umt5_pad_id = require_i32(doc, "umt5_pad_id", 0, cfg.umt5_vocab_size - 1);
    cfg.umt5_chunks = require_i32(doc, "umt5_chunks", 1, 32);

    cfg.whisper_d_model = require_i32(doc, "whisper_d_model", 16, 8192);
    cfg.whisper_num_mel_bins = require_i32(doc, "whisper_num_mel_bins", 16, 512);
    cfg.whisper_max_source_positions = require_i32(doc, "whisper_max_source_positions", 16, 4096);
    cfg.whisper_sampling_rate = require_i32(doc, "whisper_sampling_rate", 8000, 48000);
    cfg.whisper_n_fft = require_i32(doc, "whisper_n_fft", 64, 4096);
    cfg.whisper_hop_length = require_i32(doc, "whisper_hop_length", 16, 2048);
    cfg.whisper_chunk_length_s = require_i32(doc, "whisper_chunk_length_s", 1, 120);

    cfg.audio_window = require_i32(doc, "audio_window", 1, 17);
    cfg.audio_blocks = require_i32(doc, "audio_blocks", 1, 32);
    cfg.audio_channels = require_i32(doc, "audio_channels", 16, 8192);
    cfg.audio_context_tokens = require_i32(doc, "audio_context_tokens", 1, 256);
    cfg.audio_output_dim = require_i32(doc, "audio_output_dim", 16, 8192);

    cfg.vae_z_dim = require_i32(doc, "vae_z_dim", 4, 128);
    cfg.vae_base_dim = require_i32(doc, "vae_base_dim", 8, 256);
    if ((cfg.vae_base_dim % 2) != 0) {
        throw std::runtime_error("runtime.json vae_base_dim must be even");
    }
    if (!doc.contains("vae_dim_mult") || !doc.at("vae_dim_mult").is_array() ||
        doc.at("vae_dim_mult").size() < 2U || doc.at("vae_dim_mult").size() > 6U) {
        throw std::runtime_error("runtime.json vae_dim_mult must be an array of 2..6 integers");
    }
    cfg.vae_dim_mult.clear();
    for (const auto& elem : doc.at("vae_dim_mult")) {
        if (elem.is_boolean() || !elem.is_number_integer()) {
            throw std::runtime_error("runtime.json vae_dim_mult elements must be integers");
        }
        const auto v = elem.get<std::int64_t>();
        if (v < 1 || v > 16) {
            throw std::runtime_error("runtime.json vae_dim_mult element out of range [1, 16]");
        }
        cfg.vae_dim_mult.push_back(static_cast<std::int32_t>(v));
    }
    cfg.vae_num_res_blocks = require_i32(doc, "vae_num_res_blocks", 1, 8);
    if (!doc.contains("vae_temperal_downsample") || !doc.at("vae_temperal_downsample").is_array() ||
        doc.at("vae_temperal_downsample").size() != cfg.vae_dim_mult.size() - 1U) {
        throw std::runtime_error(
            "runtime.json vae_temperal_downsample must have len(vae_dim_mult)-1 booleans");
    }
    cfg.vae_temperal_downsample.clear();
    std::int32_t temporal_ups = 0;
    for (const auto& elem : doc.at("vae_temperal_downsample")) {
        if (!elem.is_boolean()) {
            throw std::runtime_error(
                "runtime.json vae_temperal_downsample elements must be booleans");
        }
        const bool flag = elem.get<bool>();
        cfg.vae_temperal_downsample.push_back(flag);
        if (flag) {
            ++temporal_ups;
        }
    }
    cfg.vae_scale_temporal = require_i32(doc, "vae_scale_temporal", 2, 16);
    cfg.vae_scale_spatial = require_i32(doc, "vae_scale_spatial", 1, 32);
    cfg.vae_decoder_caches = require_i32(doc, "vae_decoder_caches", 1, 128);

    cfg.dit_hidden_size = require_i32(doc, "dit_hidden_size", 32, 16384);
    cfg.dit_adaln_tembed_dim = require_i32(doc, "dit_adaln_tembed_dim", 16, 4096);
    cfg.dit_chunks = require_i32(doc, "dit_chunks", 1, 64);

    if (!doc.contains("dit_patch_size") || !doc.at("dit_patch_size").is_array() ||
        doc.at("dit_patch_size").size() != 3U) {
        throw std::runtime_error("runtime.json dit_patch_size must be a 3-element array");
    }
    for (std::size_t i = 0; i < 3U; ++i) {
        const auto& elem = doc.at("dit_patch_size").at(i);
        if (elem.is_boolean() || !elem.is_number_integer()) {
            throw std::runtime_error("runtime.json dit_patch_size elements must be integers");
        }
        const auto v = elem.get<std::int64_t>();
        if (v < 1 || v > 16) {
            throw std::runtime_error("runtime.json dit_patch_size element out of range");
        }
        cfg.dit_patch_size[i] = static_cast<std::int32_t>(v);
    }

    if (cfg.dit_patch_size[0] != 1) {
        throw std::runtime_error("runtime.json requires dit_patch_size[0] == 1");
    }
    if (cfg.height != cfg.h_lat * cfg.vae_scale_spatial ||
        cfg.width != cfg.w_lat * cfg.vae_scale_spatial) {
        throw std::runtime_error(
            "runtime.json latent spatial dimensions disagree with height/width");
    }
    if (cfg.h_lat % cfg.dit_patch_size[1] != 0 || cfg.w_lat % cfg.dit_patch_size[2] != 0) {
        throw std::runtime_error("runtime.json h_lat/w_lat must be divisible by dit_patch_size");
    }
    if (cfg.num_frames != 1 + (cfg.num_latent_frames - 1) * cfg.vae_scale_temporal) {
        throw std::runtime_error("runtime.json num_frames disagrees with num_latent_frames");
    }
    if ((cfg.audio_window % 2) != 1) {
        throw std::runtime_error("runtime.json audio_window must be odd");
    }
    if (cfg.audio_blocks != 5) {
        throw std::runtime_error("runtime.json audio_blocks must equal 5");
    }
    if (cfg.audio_channels != cfg.whisper_d_model) {
        throw std::runtime_error("runtime.json audio_channels must equal whisper_d_model");
    }
    if ((cfg.whisper_n_fft % 2) != 0) {
        throw std::runtime_error("runtime.json whisper_n_fft must be even");
    }
    const std::int64_t chunk_samples = static_cast<std::int64_t>(cfg.whisper_chunk_length_s) *
                                       static_cast<std::int64_t>(cfg.whisper_sampling_rate);
    const std::int64_t expected_chunk_samples =
        static_cast<std::int64_t>(cfg.whisper_max_source_positions) * 2LL *
        static_cast<std::int64_t>(cfg.whisper_hop_length);
    if (chunk_samples != expected_chunk_samples) {
        throw std::runtime_error("runtime.json Whisper chunk_length_s*sampling_rate disagrees with "
                                 "2*max_source_positions*hop_length");
    }
    const double expected_sampling_rate =
        4.0 * static_cast<double>(cfg.whisper_hop_length) * static_cast<double>(cfg.fps);
    if (!std::isfinite(expected_sampling_rate) ||
        std::abs(static_cast<double>(cfg.whisper_sampling_rate) - expected_sampling_rate) >
            1.0e-3) {
        throw std::runtime_error(
            "runtime.json whisper_sampling_rate must equal 4 * whisper_hop_length * fps "
            "(2 Whisper encoder positions per video frame)");
    }

    if (cfg.distill_mix_steps > cfg.default_num_steps) {
        throw std::runtime_error("runtime.json distill_mix_steps exceeds default_num_steps");
    }
    if (cfg.vae_scale_spatial != (1 << static_cast<int>(cfg.vae_dim_mult.size() - 1U))) {
        throw std::runtime_error("runtime.json vae_scale_spatial disagrees with vae_dim_mult");
    }
    if (cfg.vae_scale_temporal != (1 << temporal_ups)) {
        throw std::runtime_error(
            "runtime.json vae_scale_temporal disagrees with vae_temperal_downsample");
    }
    const auto cache_shapes = compute_vae_decoder_cache_shapes(cfg);
    if (static_cast<std::size_t>(cfg.vae_decoder_caches) != cache_shapes.size()) {
        throw std::runtime_error(
            "runtime.json vae_decoder_caches disagrees with Wan VAE decoder topology");
    }
    std::size_t total_cache_elems = 0U;
    for (const auto& shape : cache_shapes) {
        std::size_t n = 1U;
        for (const auto d : shape) {
            const std::size_t dim = static_cast<std::size_t>(d);
            if (dim == 0U || dim > kMaxVaeCacheElemsPerTensor / n) {
                throw std::runtime_error(
                    "runtime.json VAE decoder cache tensor exceeds element budget");
            }
            n *= dim;
        }
        if (n > kMaxVaeTotalCacheElems - total_cache_elems) {
            throw std::runtime_error(
                "runtime.json total VAE decoder cache allocation exceeds budget");
        }
        total_cache_elems += n;
    }

    validate_bf16_distill_schedule(cfg.default_num_steps, cfg);
    return cfg;
}

} // namespace trtmc::longcat_video_avatar

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/pipeline.h"

#include "families/longcat_video_avatar/runtime/audio_frontend.h"
#include "families/longcat_video_avatar/runtime/image_preprocess.h"
#include "families/longcat_video_avatar/runtime/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::longcat_video_avatar {
namespace {

using Clock = std::chrono::steady_clock;

struct ExpectedTensor {
    std::string name;
    DType dtype;
    std::vector<std::int64_t> shape;
};

void validate_module_io(const ITrtModule& mod, const std::string& plan_name,
                        const std::vector<ExpectedTensor>& expected_inputs,
                        const std::vector<ExpectedTensor>& expected_outputs) {
    if (mod.input_info().size() != expected_inputs.size()) {
        throw std::runtime_error(plan_name + ": unexpected TensorRT input count");
    }
    if (mod.output_info().size() != expected_outputs.size()) {
        throw std::runtime_error(plan_name + ": unexpected TensorRT output count");
    }
    for (const auto& exp : expected_inputs) {
        if (!mod.has_input(exp.name)) {
            throw std::runtime_error(plan_name + ": missing TensorRT input " + exp.name);
        }
        if (mod.tensor_dtype(exp.name) != exp.dtype) {
            throw std::runtime_error(plan_name + ": dtype mismatch for input " + exp.name);
        }
        if (mod.tensor_shape(exp.name) != exp.shape) {
            throw std::runtime_error(plan_name + ": shape mismatch for input " + exp.name);
        }
    }
    for (const auto& exp : expected_outputs) {
        if (!mod.has_output(exp.name)) {
            throw std::runtime_error(plan_name + ": missing TensorRT output " + exp.name);
        }
        if (mod.tensor_dtype(exp.name) != exp.dtype) {
            throw std::runtime_error(plan_name + ": dtype mismatch for output " + exp.name);
        }
        if (mod.tensor_shape(exp.name) != exp.shape) {
            throw std::runtime_error(plan_name + ": shape mismatch for output " + exp.name);
        }
    }
}

std::vector<float> copy_output_f32(const TensorMap& outputs, const std::string& name,
                                   const std::vector<std::int64_t>& expected_shape) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.data == nullptr || it->second.dtype != DType::kFloat32) {
        throw std::runtime_error("Missing or non-FP32 TensorRT output: " + name);
    }
    if (it->second.shape != expected_shape) {
        throw std::runtime_error("TensorRT output shape mismatch for: " + name);
    }
    const std::size_t n = it->second.numel();
    std::vector<float> dst(n);
    std::memcpy(dst.data(), it->second.data, n * sizeof(float));
    for (float v : dst) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("TensorRT FP32 output contains non-finite value for: " + name);
        }
    }
    return dst;
}

std::vector<std::uint16_t> copy_output_bf16(const TensorMap& outputs, const std::string& name,
                                            const std::vector<std::int64_t>& expected_shape) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.data == nullptr || it->second.dtype != DType::kBFloat16) {
        throw std::runtime_error("Missing or non-BF16 TensorRT output: " + name);
    }
    if (it->second.shape != expected_shape) {
        throw std::runtime_error("TensorRT output shape mismatch for: " + name);
    }
    const std::size_t n = it->second.numel();
    std::vector<std::uint16_t> dst(n);
    std::memcpy(dst.data(), it->second.data, n * sizeof(std::uint16_t));
    for (std::uint16_t bits : dst) {
        if ((bits & 0x7F80U) == 0x7F80U) {
            throw std::runtime_error("TensorRT BF16 output contains non-finite value for: " + name);
        }
    }
    return dst;
}

std::vector<float> preflight_conditioning_image(const internal::ImageView& image,
                                                const RuntimeConfig& cfg) {
    constexpr std::uint64_t kMaxImageDim = 16384U;
    constexpr std::uint64_t kMaxImagePixels = 16ULL * 1024ULL * 1024ULL;
    if (image.data == nullptr || image.width == 0U || image.height == 0U ||
        image.width > kMaxImageDim || image.height > kMaxImageDim ||
        (image.channels != 3U && image.channels != 4U)) {
        throw std::invalid_argument(
            "LongCatVideoAvatar requires a valid RGB/RGBA conditioning image (max 16384x16384)");
    }
    const std::uint64_t pixels =
        static_cast<std::uint64_t>(image.width) * static_cast<std::uint64_t>(image.height);
    if (pixels > kMaxImagePixels) {
        throw std::invalid_argument(
            "Conditioning image exceeds maximum supported pixel budget (16 Mi pixels)");
    }
    const std::uint64_t n_u64 = pixels * static_cast<std::uint64_t>(image.channels);
    if (n_u64 > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::invalid_argument("Conditioning image element count overflow");
    }
    const std::size_t n = static_cast<std::size_t>(n_u64);
    std::vector<std::uint8_t> u8_storage;
    const std::uint8_t* u8_ptr = nullptr;
    if (image.format == internal::ImageFormat::UInt8) {
        if (image.byte_size < n) {
            throw std::invalid_argument("Conditioning UInt8 image byte_size is smaller than shape");
        }
        u8_ptr = static_cast<const std::uint8_t*>(image.data);
    } else if (image.format == internal::ImageFormat::Float32) {
        if (image.byte_size < n * sizeof(float)) {
            throw std::invalid_argument(
                "Conditioning Float32 image byte_size is smaller than shape");
        }
        u8_storage.resize(n);
        const auto* f_ptr = static_cast<const float*>(image.data);
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(f_ptr[i])) {
                throw std::invalid_argument("Conditioning Float32 image contains NaN or Inf pixel");
            }
            const float clamped = std::clamp(f_ptr[i], 0.0F, 1.0F);
            u8_storage[i] = static_cast<std::uint8_t>(std::lround(clamped * 255.0F));
        }
        u8_ptr = u8_storage.data();
    } else {
        throw std::invalid_argument("Unsupported ImageFormat for LongCatVideoAvatar");
    }
    return preprocess_conditioning_image(
        u8_ptr, static_cast<std::int32_t>(image.width), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.channels), cfg.width, cfg.height);
}

} // namespace

LongCatVideoAvatarPipeline::LongCatVideoAvatarPipeline(ModuleLoader loader, BundleReader reader,
                                                       Umt5UnigramTokenizer tokenizer,
                                                       std::vector<float> mel_filters,
                                                       RuntimeConfig config)
    : loader_(std::move(loader)), reader_(std::move(reader)), tokenizer_(std::move(tokenizer)),
      mel_filters_(std::move(mel_filters)), cfg_(std::move(config)) {
    fields_ = {
        {"seed", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{42}},
         "Deterministic CPU MT19937 noise seed"},
        {"num_steps", internal::ConfigKind::I64,
         internal::ConfigValue{static_cast<std::int64_t>(cfg_.default_num_steps)},
         "Number of FlowMatchEuler denoising steps (default 8 for distilled v1.6)"},
        {"guidance_scale", internal::ConfigKind::F64, internal::ConfigValue{1.0},
         "Fixed at 1.0 for distilled LongCat-Video-Avatar 1.6"},
        {"fps", internal::ConfigKind::F64, internal::ConfigValue{static_cast<double>(cfg_.fps)},
         "Presentation frame rate in Hz fixed to bundle fps"},
    };
}

std::vector<internal::TaskInstance> LongCatVideoAvatarPipeline::task_bindings() {
    const Span<const internal::ConfigField> schema{fields_.data(), fields_.size()};
    return {
        internal::bind<internal::IAudioImageTextToVideo>(*this, schema),
    };
}

void LongCatVideoAvatarPipeline::validate_all_plans() {
    const std::vector<std::int64_t> hidden_shape{1, cfg_.max_sequence_length, cfg_.umt5_d_model};
    const std::vector<std::int64_t> mask_shape{1, 1, 1, cfg_.max_sequence_length};
    for (std::int32_t c = 0; c < cfg_.umt5_chunks; ++c) {
        const std::string plan = "umt5.chunk." + std::to_string(c) + ".plan";
        auto mod = loader_(plan);
        validate_module_io(*mod, plan,
                           {{"hidden_states", DType::kBFloat16, hidden_shape},
                            {"attention_mask", DType::kFloat32, mask_shape}},
                           {{"hidden_states_out", DType::kBFloat16, hidden_shape}});
    }

    const std::int32_t mel_frames = cfg_.whisper_max_source_positions * 2;
    const std::vector<std::int64_t> mel_shape{1, cfg_.whisper_num_mel_bins, mel_frames};
    const std::vector<std::int64_t> audio_feat_shape{1, cfg_.whisper_max_source_positions,
                                                     cfg_.audio_blocks, cfg_.whisper_d_model};
    {
        auto whisper_mod = loader_("whisper.encoder.plan");
        validate_module_io(*whisper_mod, "whisper.encoder.plan",
                           {{"mel_features", DType::kFloat16, mel_shape}},
                           {{"audio_features", DType::kFloat32, audio_feat_shape}});
    }

    const std::vector<std::int64_t> img_shape{1, 3, 1, cfg_.height, cfg_.width};
    const std::vector<std::int64_t> cond_shape{1, cfg_.vae_z_dim, 1, cfg_.h_lat, cfg_.w_lat};
    {
        auto vae_enc = loader_("vae.encoder.plan");
        validate_module_io(*vae_enc, "vae.encoder.plan", {{"image", DType::kFloat32, img_shape}},
                           {{"cond_latent", DType::kFloat32, cond_shape}});
    }

    const std::int32_t n_t = cfg_.num_latent_frames;
    const std::int32_t n_noise = n_t - 1;
    const std::int32_t seq_vf = cfg_.audio_window - 1 + cfg_.vae_scale_temporal;
    const std::int32_t n_h = cfg_.h_lat / cfg_.dit_patch_size[1];
    const std::int32_t n_w = cfg_.w_lat / cfg_.dit_patch_size[2];
    const std::int32_t n_tokens = n_t * n_h * n_w;

    const std::vector<std::int64_t> prompt_shape{1, cfg_.max_sequence_length, cfg_.umt5_d_model};
    const std::vector<std::int64_t> prompt_mask_shape{1, cfg_.max_sequence_length};
    const std::vector<std::int64_t> audio_first_shape{1, 1, cfg_.audio_window, cfg_.audio_blocks,
                                                      cfg_.audio_channels};
    const std::vector<std::int64_t> audio_latter_shape{1, n_noise, seq_vf, cfg_.audio_blocks,
                                                       cfg_.audio_channels};
    const std::vector<std::int64_t> y_proj_shape{1, cfg_.max_sequence_length, cfg_.dit_hidden_size};
    const std::vector<std::int64_t> audio_hidden_shape{n_noise, cfg_.audio_context_tokens,
                                                       cfg_.audio_output_dim};
    const std::vector<std::int64_t> latent_shape{1, cfg_.vae_z_dim, n_t, cfg_.h_lat, cfg_.w_lat};
    const std::vector<std::int64_t> timestep_shape{1, n_t};
    const std::vector<std::int64_t> x_shape{1, n_tokens, cfg_.dit_hidden_size};
    const std::vector<std::int64_t> t_emb_shape{1, n_t, cfg_.dit_adaln_tembed_dim};
    const std::vector<std::int64_t> scalar_shape{1};

    {
        auto cond_mod = loader_("dit.cond.plan");
        validate_module_io(*cond_mod, "dit.cond.plan",
                           {{"prompt_embeds", DType::kBFloat16, prompt_shape},
                            {"prompt_attention_mask", DType::kFloat32, prompt_mask_shape},
                            {"audio_first", DType::kBFloat16, audio_first_shape},
                            {"audio_latter", DType::kBFloat16, audio_latter_shape}},
                           {{"y_proj", DType::kBFloat16, y_proj_shape},
                            {"audio_hidden", DType::kBFloat16, audio_hidden_shape}});
    }
    {
        auto dit_in = loader_("dit.in.plan");
        validate_module_io(
            *dit_in, "dit.in.plan",
            {{"hidden_states", DType::kBFloat16, latent_shape},
             {"timestep", DType::kFloat32, timestep_shape}},
            {{"x", DType::kBFloat16, x_shape}, {"t_emb", DType::kFloat32, t_emb_shape}});
    }
    for (std::int32_t c = 0; c < cfg_.dit_chunks; ++c) {
        const std::string plan = "dit.chunk." + std::to_string(c) + ".plan";
        auto mod = loader_(plan);
        validate_module_io(*mod, plan,
                           {{"x", DType::kBFloat16, x_shape},
                            {"y", DType::kBFloat16, y_proj_shape},
                            {"t_emb", DType::kFloat32, t_emb_shape},
                            {"audio_hidden", DType::kBFloat16, audio_hidden_shape},
                            {"lora_a_scale", DType::kFloat32, scalar_shape},
                            {"lora_b_scale", DType::kFloat32, scalar_shape}},
                           {{"x_out", DType::kBFloat16, x_shape}});
    }
    {
        auto dit_out = loader_("dit.out.plan");
        validate_module_io(
            *dit_out, "dit.out.plan",
            {{"x", DType::kBFloat16, x_shape}, {"t_emb", DType::kFloat32, t_emb_shape}},
            {{"noise_pred", DType::kFloat32, latent_shape}});
    }

    const std::vector<std::int64_t> latent_frame_shape{1, cfg_.vae_z_dim, 1, cfg_.h_lat,
                                                       cfg_.w_lat};
    const std::vector<std::int64_t> first_video_shape{1, 3, 1, cfg_.height, cfg_.width};
    const std::vector<std::int64_t> step_video_shape{1, 3, cfg_.vae_scale_temporal, cfg_.height,
                                                     cfg_.width};
    const auto expected_cache_shapes = compute_vae_decoder_cache_shapes(cfg_);
    if (expected_cache_shapes.size() != static_cast<std::size_t>(cfg_.vae_decoder_caches)) {
        throw std::runtime_error(
            "vae.decoder cache count disagrees with configured Wan VAE topology");
    }
    std::vector<ExpectedTensor> first_in{{"latent_frame", DType::kFloat32, latent_frame_shape}};
    std::vector<ExpectedTensor> first_out{{"video_frame", DType::kFloat32, first_video_shape}};
    std::vector<ExpectedTensor> step_in{{"latent_frame", DType::kFloat32, latent_frame_shape}};
    std::vector<ExpectedTensor> step_out{{"video_frame", DType::kFloat32, step_video_shape}};
    for (std::int32_t ci = 0; ci < cfg_.vae_decoder_caches; ++ci) {
        const std::string in_name = "cache_" + std::to_string(ci);
        const std::string out_name = "cache_out_" + std::to_string(ci);
        const auto& shape = expected_cache_shapes[static_cast<std::size_t>(ci)];
        first_in.push_back({in_name, DType::kFloat32, shape});
        first_out.push_back({out_name, DType::kFloat32, shape});
        step_in.push_back({in_name, DType::kFloat32, shape});
        step_out.push_back({out_name, DType::kFloat32, shape});
    }
    {
        auto dec_first = loader_("vae.decoder.first.plan");
        validate_module_io(*dec_first, "vae.decoder.first.plan", first_in, first_out);
    }
    {
        auto dec_step = loader_("vae.decoder.step.plan");
        validate_module_io(*dec_step, "vae.decoder.step.plan", step_in, step_out);
    }
}

std::vector<std::uint16_t> LongCatVideoAvatarPipeline::gather_umt5_embeddings(
    const std::vector<std::int32_t>& token_ids) const {
    const std::size_t d_model = static_cast<std::size_t>(cfg_.umt5_d_model);
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(d_model) * sizeof(std::uint16_t);
    std::vector<std::uint16_t> out(token_ids.size() * d_model, 0U);
    for (std::size_t i = 0; i < token_ids.size(); ++i) {
        const std::int32_t id = token_ids[i];
        if (id < 0 || id >= cfg_.umt5_vocab_size) {
            throw std::runtime_error("UMT5 token id out of vocabulary range");
        }
        const auto row = reader_.read_section_range(
            "umt5.embed.bf16", static_cast<std::uint64_t>(id) * row_bytes, row_bytes);
        if (row.size() != row_bytes) {
            throw std::runtime_error("Short read on umt5.embed.bf16");
        }
        std::memcpy(out.data() + i * d_model, row.data(), row_bytes);
    }
    return out;
}

std::vector<std::uint16_t> LongCatVideoAvatarPipeline::encode_prompt(const TokenizedPrompt& tok) {
    auto hidden = gather_umt5_embeddings(tok.ids);

    std::vector<float> attn_bias(static_cast<std::size_t>(cfg_.max_sequence_length), 0.0F);
    for (std::int32_t i = 0; i < cfg_.max_sequence_length; ++i) {
        attn_bias[static_cast<std::size_t>(i)] =
            (tok.attention_mask[static_cast<std::size_t>(i)] > 0.5F) ? 0.0F : -1e9F;
    }

    const std::vector<std::int64_t> hidden_shape{1, cfg_.max_sequence_length, cfg_.umt5_d_model};
    const std::vector<std::int64_t> mask_shape{1, 1, 1, cfg_.max_sequence_length};
    for (std::int32_t c = 0; c < cfg_.umt5_chunks; ++c) {
        const std::string plan = "umt5.chunk." + std::to_string(c) + ".plan";
        auto mod = loader_(plan);
        validate_module_io(*mod, plan,
                           {{"hidden_states", DType::kBFloat16, hidden_shape},
                            {"attention_mask", DType::kFloat32, mask_shape}},
                           {{"hidden_states_out", DType::kBFloat16, hidden_shape}});
        TensorMap inputs;
        inputs["hidden_states"] = Tensor{hidden.data(), hidden_shape, DType::kBFloat16};
        inputs["attention_mask"] = Tensor{attn_bias.data(), mask_shape, DType::kFloat32};
        const auto outputs = mod->forward(inputs);
        hidden = copy_output_bf16(outputs, "hidden_states_out", hidden_shape);
    }
    return hidden;
}

std::vector<float> LongCatVideoAvatarPipeline::encode_audio(const std::vector<float>& speech) {
    const std::int32_t chunk_samples = cfg_.whisper_chunk_length_s * cfg_.whisper_sampling_rate;
    const std::int32_t mel_frames = cfg_.whisper_max_source_positions * 2;
    const std::int32_t n_freq_bins = cfg_.whisper_n_fft / 2 + 1;

    const double audio_duration =
        static_cast<double>(speech.size()) / static_cast<double>(cfg_.whisper_sampling_rate);
    const std::int32_t video_length = std::max<std::int32_t>(
        cfg_.num_frames, static_cast<std::int32_t>(audio_duration * cfg_.fps));
    const std::int32_t target_enc_frames = video_length * 2;

    const std::size_t per_enc_frame = static_cast<std::size_t>(cfg_.audio_blocks) *
                                      static_cast<std::size_t>(cfg_.whisper_d_model);
    std::vector<float> enc_all;

    const std::vector<std::int64_t> mel_shape{1, cfg_.whisper_num_mel_bins, mel_frames};
    const std::vector<std::int64_t> audio_feat_shape{1, cfg_.whisper_max_source_positions,
                                                     cfg_.audio_blocks, cfg_.whisper_d_model};
    const std::size_t expected_mel_elems =
        static_cast<std::size_t>(cfg_.whisper_num_mel_bins) * static_cast<std::size_t>(mel_frames);

    auto whisper_mod = loader_("whisper.encoder.plan");
    validate_module_io(*whisper_mod, "whisper.encoder.plan",
                       {{"mel_features", DType::kFloat16, mel_shape}},
                       {{"audio_features", DType::kFloat32, audio_feat_shape}});
    const std::size_t max_enc_elems = static_cast<std::size_t>(target_enc_frames) * per_enc_frame;
    enc_all.reserve(max_enc_elems);
    for (std::size_t offset = 0; offset < speech.size() && enc_all.size() < max_enc_elems;
         offset += static_cast<std::size_t>(chunk_samples)) {
        const std::int32_t n_avail = static_cast<std::int32_t>(
            std::min<std::size_t>(static_cast<std::size_t>(chunk_samples), speech.size() - offset));
        const auto mel_f32 = extract_whisper_log_mel(
            speech.data() + offset, n_avail, mel_filters_.data(), n_freq_bins,
            cfg_.whisper_num_mel_bins, cfg_.whisper_n_fft, cfg_.whisper_hop_length,
            cfg_.whisper_chunk_length_s, cfg_.whisper_sampling_rate);
        if (mel_f32.size() != expected_mel_elems) {
            throw std::runtime_error("Extracted Whisper mel feature buffer size mismatch");
        }

        std::vector<std::uint16_t> mel_f16(mel_f32.size());
        for (std::size_t i = 0; i < mel_f32.size(); ++i) {
            if (!std::isfinite(mel_f32[i])) {
                throw std::runtime_error("Extracted Whisper mel feature contains non-finite value");
            }
            mel_f16[i] = f32_to_f16(mel_f32[i]);
        }
        TensorMap inputs;
        inputs["mel_features"] = Tensor{mel_f16.data(), mel_shape, DType::kFloat16};
        const auto outputs = whisper_mod->forward(inputs);
        const auto chunk_feats = copy_output_f32(outputs, "audio_features", audio_feat_shape);
        const std::size_t take = std::min(chunk_feats.size(), max_enc_elems - enc_all.size());
        for (std::size_t i = 0; i < take; ++i) {
            if (!std::isfinite(chunk_feats[i])) {
                throw std::runtime_error("Whisper encoder produced non-finite audio feature");
            }
        }
        enc_all.insert(enc_all.end(), chunk_feats.begin(),
                       chunk_feats.begin() + static_cast<std::ptrdiff_t>(take));
    }
    whisper_mod.reset();

    const std::int32_t total_enc_frames = static_cast<std::int32_t>(enc_all.size() / per_enc_frame);
    const std::int32_t usable_enc = std::min(total_enc_frames, target_enc_frames);
    auto interp = interpolate_audio_features(enc_all.data(), usable_enc, video_length,
                                             cfg_.audio_blocks, cfg_.whisper_d_model);
    constexpr float kMaxFiniteBf16 = 3.38953139e38F;
    for (float v : interp) {
        if (!std::isfinite(v) || std::fabs(v) > kMaxFiniteBf16) {
            throw std::runtime_error(
                "Interpolated Whisper audio feature is non-finite or exceeds BF16 range");
        }
    }
    return interp;
}

std::vector<float>
LongCatVideoAvatarPipeline::encode_first_frame(const std::vector<float>& img_chw) {
    const std::vector<std::int64_t> img_shape{1, 3, 1, cfg_.height, cfg_.width};
    const std::vector<std::int64_t> cond_shape{1, cfg_.vae_z_dim, 1, cfg_.h_lat, cfg_.w_lat};
    auto vae_enc = loader_("vae.encoder.plan");
    validate_module_io(*vae_enc, "vae.encoder.plan", {{"image", DType::kFloat32, img_shape}},
                       {{"cond_latent", DType::kFloat32, cond_shape}});
    TensorMap inputs;
    inputs["image"] = Tensor{const_cast<float*>(img_chw.data()), img_shape, DType::kFloat32};
    const auto outputs = vae_enc->forward(inputs);
    auto cond_latent = copy_output_f32(outputs, "cond_latent", cond_shape);
    for (float v : cond_latent) {
        if (!std::isfinite(v) || !std::isfinite(bf16_to_f32(f32_to_bf16(v)))) {
            throw std::runtime_error(
                "VAE encoder produced non-finite or BF16-overflowing conditioning latent");
        }
    }
    return cond_latent;
}

void LongCatVideoAvatarPipeline::run_dit_denoising(
    std::vector<float>& latents, const std::vector<std::uint16_t>& prompt_embeds_bf16,
    const std::vector<float>& prompt_mask, const std::vector<float>& full_audio_emb,
    std::int32_t total_video_frames, std::int32_t num_steps) {
    const std::int32_t n_t = cfg_.num_latent_frames;
    const std::int32_t n_noise = n_t - 1;
    const std::int32_t seq_vf = cfg_.audio_window - 1 + cfg_.vae_scale_temporal;
    const std::int32_t n_h = cfg_.h_lat / cfg_.dit_patch_size[1];
    const std::int32_t n_w = cfg_.w_lat / cfg_.dit_patch_size[2];
    const std::int32_t n_tokens = n_t * n_h * n_w;

    const std::vector<std::int64_t> prompt_shape{1, cfg_.max_sequence_length, cfg_.umt5_d_model};
    const std::vector<std::int64_t> prompt_mask_shape{1, cfg_.max_sequence_length};
    const std::vector<std::int64_t> audio_first_shape{1, 1, cfg_.audio_window, cfg_.audio_blocks,
                                                      cfg_.audio_channels};
    const std::vector<std::int64_t> audio_latter_shape{1, n_noise, seq_vf, cfg_.audio_blocks,
                                                       cfg_.audio_channels};
    const std::vector<std::int64_t> y_proj_shape{1, cfg_.max_sequence_length, cfg_.dit_hidden_size};
    const std::vector<std::int64_t> audio_hidden_shape{n_noise, cfg_.audio_context_tokens,
                                                       cfg_.audio_output_dim};
    const std::vector<std::int64_t> latent_shape{1, cfg_.vae_z_dim, n_t, cfg_.h_lat, cfg_.w_lat};
    const std::vector<std::int64_t> timestep_shape{1, n_t};
    const std::vector<std::int64_t> x_shape{1, n_tokens, cfg_.dit_hidden_size};
    const std::vector<std::int64_t> t_emb_shape{1, n_t, cfg_.dit_adaln_tembed_dim};
    const std::vector<std::int64_t> scalar_shape{1};

    auto windowed_audio =
        build_windowed_audio_inputs(full_audio_emb.data(), total_video_frames, cfg_);

    // 1. Run once-per-generation conditioning projection (y_embedder + audio_proj).
    std::vector<std::uint16_t> y_proj_bf16;
    std::vector<std::uint16_t> audio_hidden_bf16;
    {
        auto cond_mod = loader_("dit.cond.plan");
        validate_module_io(*cond_mod, "dit.cond.plan",
                           {{"prompt_embeds", DType::kBFloat16, prompt_shape},
                            {"prompt_attention_mask", DType::kFloat32, prompt_mask_shape},
                            {"audio_first", DType::kBFloat16, audio_first_shape},
                            {"audio_latter", DType::kBFloat16, audio_latter_shape}},
                           {{"y_proj", DType::kBFloat16, y_proj_shape},
                            {"audio_hidden", DType::kBFloat16, audio_hidden_shape}});
        TensorMap inputs;
        inputs["prompt_embeds"] = Tensor{const_cast<std::uint16_t*>(prompt_embeds_bf16.data()),
                                         prompt_shape, DType::kBFloat16};
        inputs["prompt_attention_mask"] =
            Tensor{const_cast<float*>(prompt_mask.data()), prompt_mask_shape, DType::kFloat32};
        inputs["audio_first"] =
            Tensor{windowed_audio.first_frame_bf16.data(), audio_first_shape, DType::kBFloat16};
        inputs["audio_latter"] =
            Tensor{windowed_audio.latter_frames_bf16.data(), audio_latter_shape, DType::kBFloat16};
        const auto outputs = cond_mod->forward(inputs);
        y_proj_bf16 = copy_output_bf16(outputs, "y_proj", y_proj_shape);
        audio_hidden_bf16 = copy_output_bf16(outputs, "audio_hidden", audio_hidden_shape);
    }

    // 2. Load DiT in/out + chunks once for the denoising loop; released before VAE decoding.
    auto dit_in = loader_("dit.in.plan");
    validate_module_io(*dit_in, "dit.in.plan",
                       {{"hidden_states", DType::kBFloat16, latent_shape},
                        {"timestep", DType::kFloat32, timestep_shape}},
                       {{"x", DType::kBFloat16, x_shape}, {"t_emb", DType::kFloat32, t_emb_shape}});

    auto dit_out = loader_("dit.out.plan");
    validate_module_io(*dit_out, "dit.out.plan",
                       {{"x", DType::kBFloat16, x_shape}, {"t_emb", DType::kFloat32, t_emb_shape}},
                       {{"noise_pred", DType::kFloat32, latent_shape}});

    std::vector<std::unique_ptr<ITrtModule>> dit_chunks;
    dit_chunks.reserve(static_cast<std::size_t>(cfg_.dit_chunks));
    for (std::int32_t c = 0; c < cfg_.dit_chunks; ++c) {
        const std::string plan = "dit.chunk." + std::to_string(c) + ".plan";
        auto mod = loader_(plan);
        validate_module_io(*mod, plan,
                           {{"x", DType::kBFloat16, x_shape},
                            {"y", DType::kBFloat16, y_proj_shape},
                            {"t_emb", DType::kFloat32, t_emb_shape},
                            {"audio_hidden", DType::kBFloat16, audio_hidden_shape},
                            {"lora_a_scale", DType::kFloat32, scalar_shape},
                            {"lora_b_scale", DType::kFloat32, scalar_shape}},
                           {{"x_out", DType::kBFloat16, x_shape}});
        dit_chunks.push_back(std::move(mod));
    }

    const auto schedule = build_distill_schedule(num_steps, cfg_);
    std::vector<std::uint16_t> latents_bf16(latents.size());
    std::vector<float> timestep_vec(static_cast<std::size_t>(n_t), 0.0F);

    for (std::int32_t step = 0; step < num_steps; ++step) {
        for (std::size_t i = 0; i < latents.size(); ++i) {
            latents_bf16[i] = f32_to_bf16(latents[i]);
        }

        // Upstream rounds timestep through dit_dtype (BF16) and sets frame 0 (cond_latent) to 0.
        const float t_bf16 =
            bf16_to_f32(f32_to_bf16(schedule.timesteps[static_cast<std::size_t>(step)]));
        timestep_vec[0] = 0.0F;
        for (std::int32_t f = 1; f < n_t; ++f) {
            timestep_vec[static_cast<std::size_t>(f)] = t_bf16;
        }

        TensorMap in_map;
        in_map["hidden_states"] = Tensor{latents_bf16.data(), latent_shape, DType::kBFloat16};
        in_map["timestep"] = Tensor{timestep_vec.data(), timestep_shape, DType::kFloat32};
        const auto in_out = dit_in->forward(in_map);
        auto x_bf16 = copy_output_bf16(in_out, "x", x_shape);
        auto t_emb_f32 = copy_output_f32(in_out, "t_emb", t_emb_shape);

        const auto [scale_a, scale_b] = lora_mix_scales(step, cfg_);
        float sa = scale_a;
        float sb = scale_b;

        for (std::int32_t c = 0; c < cfg_.dit_chunks; ++c) {
            TensorMap c_map;
            c_map["x"] = Tensor{x_bf16.data(), x_shape, DType::kBFloat16};
            c_map["y"] = Tensor{y_proj_bf16.data(), y_proj_shape, DType::kBFloat16};
            c_map["t_emb"] = Tensor{t_emb_f32.data(), t_emb_shape, DType::kFloat32};
            c_map["audio_hidden"] =
                Tensor{audio_hidden_bf16.data(), audio_hidden_shape, DType::kBFloat16};
            c_map["lora_a_scale"] = Tensor{&sa, scalar_shape, DType::kFloat32};
            c_map["lora_b_scale"] = Tensor{&sb, scalar_shape, DType::kFloat32};
            const auto c_out = dit_chunks[static_cast<std::size_t>(c)]->forward(c_map);
            x_bf16 = copy_output_bf16(c_out, "x_out", x_shape);
        }

        TensorMap out_map;
        out_map["x"] = Tensor{x_bf16.data(), x_shape, DType::kBFloat16};
        out_map["t_emb"] = Tensor{t_emb_f32.data(), t_emb_shape, DType::kFloat32};
        const auto pred_out = dit_out->forward(out_map);
        const auto pred_f32 = copy_output_f32(pred_out, "noise_pred", latent_shape);

        const std::size_t hw =
            static_cast<std::size_t>(cfg_.h_lat) * static_cast<std::size_t>(cfg_.w_lat);
        const std::size_t t_stride = static_cast<std::size_t>(n_t) * hw;
        for (std::int32_t c = 0; c < cfg_.vae_z_dim; ++c) {
            const std::size_t c_base = static_cast<std::size_t>(c) * t_stride;
            for (std::int32_t t = 1; t < n_t; ++t) {
                const std::size_t base = c_base + static_cast<std::size_t>(t) * hw;
                for (std::size_t i = 0; i < hw; ++i) {
                    if (!std::isfinite(pred_f32[base + i])) {
                        throw std::runtime_error(
                            "DiT produced non-finite noise prediction before Euler update");
                    }
                }
            }
        }

        apply_euler_flow_step(latents, pred_f32.data(), cfg_.vae_z_dim, n_t, cfg_.h_lat, cfg_.w_lat,
                              schedule.sigmas[static_cast<std::size_t>(step)],
                              schedule.sigmas[static_cast<std::size_t>(step) + 1U]);
        for (float v : latents) {
            if (!std::isfinite(v) || !std::isfinite(bf16_to_f32(f32_to_bf16(v)))) {
                throw std::runtime_error(
                    "DiT Euler update produced non-finite or BF16-overflowing latent");
            }
        }
    }
}

std::vector<float> LongCatVideoAvatarPipeline::decode_video_f32(const std::vector<float>& latents) {
    auto dec_first = loader_("vae.decoder.first.plan");
    auto dec_step = loader_("vae.decoder.step.plan");

    const std::vector<std::int64_t> latent_frame_shape{1, cfg_.vae_z_dim, 1, cfg_.h_lat,
                                                       cfg_.w_lat};
    const std::vector<std::int64_t> first_video_shape{1, 3, 1, cfg_.height, cfg_.width};
    const std::vector<std::int64_t> step_video_shape{1, 3, cfg_.vae_scale_temporal, cfg_.height,
                                                     cfg_.width};

    // Validate decoder I/O contracts and initialize temporal caches to zero.
    std::vector<ExpectedTensor> first_in{{"latent_frame", DType::kFloat32, latent_frame_shape}};
    std::vector<ExpectedTensor> first_out{{"video_frame", DType::kFloat32, first_video_shape}};
    std::vector<ExpectedTensor> step_in{{"latent_frame", DType::kFloat32, latent_frame_shape}};
    std::vector<ExpectedTensor> step_out{{"video_frame", DType::kFloat32, step_video_shape}};

    const auto expected_cache_shapes = compute_vae_decoder_cache_shapes(cfg_);
    if (expected_cache_shapes.size() != static_cast<std::size_t>(cfg_.vae_decoder_caches)) {
        throw std::runtime_error(
            "vae.decoder cache count disagrees with configured Wan VAE topology");
    }

    std::vector<std::size_t> cache_elem_counts(expected_cache_shapes.size(), 0U);
    std::size_t total_cache_elems = 0U;
    for (std::int32_t ci = 0; ci < cfg_.vae_decoder_caches; ++ci) {
        const std::string in_name = "cache_" + std::to_string(ci);
        const std::string out_name = "cache_out_" + std::to_string(ci);
        if (!dec_first->has_input(in_name) || !dec_first->has_output(out_name) ||
            !dec_step->has_input(in_name) || !dec_step->has_output(out_name)) {
            throw std::runtime_error("vae.decoder plans missing required cache binding " + in_name);
        }
        if (dec_first->tensor_dtype(in_name) != DType::kFloat32 ||
            dec_first->tensor_dtype(out_name) != DType::kFloat32 ||
            dec_step->tensor_dtype(in_name) != DType::kFloat32 ||
            dec_step->tensor_dtype(out_name) != DType::kFloat32) {
            throw std::runtime_error("vae.decoder cache dtype must be Float32 for " + in_name);
        }
        const auto& expected_shape = expected_cache_shapes[static_cast<std::size_t>(ci)];
        const auto shape = dec_first->tensor_shape(in_name);
        if (shape != expected_shape) {
            throw std::runtime_error("vae.decoder.first.plan: invalid cache shape for " + in_name);
        }
        if (dec_first->tensor_shape(out_name) != shape ||
            dec_step->tensor_shape(in_name) != shape || dec_step->tensor_shape(out_name) != shape) {
            throw std::runtime_error("vae.decoder plans disagree on cache shape for " + in_name);
        }
        std::size_t n = 1U;
        for (auto d : shape) {
            const std::size_t dim = static_cast<std::size_t>(d);
            if (dim == 0U || dim > kMaxVaeCacheElemsPerTensor / n) {
                throw std::runtime_error("vae.decoder cache element count exceeds limit for " +
                                         in_name);
            }
            n *= dim;
        }
        if (n > kMaxVaeTotalCacheElems - total_cache_elems) {
            throw std::runtime_error("vae.decoder total cache allocation exceeds limit");
        }
        total_cache_elems += n;
        cache_elem_counts[static_cast<std::size_t>(ci)] = n;
        first_in.push_back({in_name, DType::kFloat32, shape});
        first_out.push_back({out_name, DType::kFloat32, shape});
        step_in.push_back({in_name, DType::kFloat32, shape});
        step_out.push_back({out_name, DType::kFloat32, shape});
    }
    validate_module_io(*dec_first, "vae.decoder.first.plan", first_in, first_out);
    validate_module_io(*dec_step, "vae.decoder.step.plan", step_in, step_out);

    std::vector<std::vector<float>> caches(static_cast<std::size_t>(cfg_.vae_decoder_caches));
    for (std::int32_t ci = 0; ci < cfg_.vae_decoder_caches; ++ci) {
        caches[static_cast<std::size_t>(ci)].assign(cache_elem_counts[static_cast<std::size_t>(ci)],
                                                    0.0F);
    }

    const std::size_t hw =
        static_cast<std::size_t>(cfg_.h_lat) * static_cast<std::size_t>(cfg_.w_lat);
    const std::size_t t_stride = static_cast<std::size_t>(cfg_.num_latent_frames) * hw;
    std::vector<float> latent_frame(static_cast<std::size_t>(cfg_.vae_z_dim) * hw, 0.0F);

    const std::size_t frame_elems =
        static_cast<std::size_t>(cfg_.height) * static_cast<std::size_t>(cfg_.width) * 3U;
    std::vector<float> video_f32(static_cast<std::size_t>(cfg_.num_frames) * frame_elems, 0.0F);
    std::int32_t out_frame_cursor = 0;

    for (std::int32_t f = 0; f < cfg_.num_latent_frames; ++f) {
        for (std::int32_t c = 0; c < cfg_.vae_z_dim; ++c) {
            const float* src = latents.data() + static_cast<std::size_t>(c) * t_stride +
                               static_cast<std::size_t>(f) * hw;
            std::memcpy(latent_frame.data() + static_cast<std::size_t>(c) * hw, src,
                        hw * sizeof(float));
        }

        ITrtModule& mod = (f == 0) ? *dec_first : *dec_step;
        TensorMap inputs;
        inputs["latent_frame"] = Tensor{latent_frame.data(), latent_frame_shape, DType::kFloat32};
        for (std::int32_t ci = 0; ci < cfg_.vae_decoder_caches; ++ci) {
            inputs["cache_" + std::to_string(ci)] =
                Tensor{caches[static_cast<std::size_t>(ci)].data(),
                       expected_cache_shapes[static_cast<std::size_t>(ci)], DType::kFloat32};
        }

        const auto outputs = mod.forward(inputs);
        const auto& expected_vf_shape = (f == 0) ? first_video_shape : step_video_shape;
        const auto vf = copy_output_f32(outputs, "video_frame", expected_vf_shape);
        // video_frame is [1, 3, T_step, H, W] in [-1, 1] -> convert to THWC float32 in [0, 1].
        const std::int32_t t_step = (f == 0) ? 1 : cfg_.vae_scale_temporal;
        const std::size_t plane =
            static_cast<std::size_t>(cfg_.height) * static_cast<std::size_t>(cfg_.width);
        for (std::int32_t t = 0; t < t_step; ++t) {
            float* dst =
                video_f32.data() + static_cast<std::size_t>(out_frame_cursor + t) * frame_elems;
            const float* r_plane = vf.data() + static_cast<std::size_t>(t) * plane;
            const float* g_plane =
                vf.data() +
                (static_cast<std::size_t>(t_step) + static_cast<std::size_t>(t)) * plane;
            const float* b_plane =
                vf.data() +
                (2U * static_cast<std::size_t>(t_step) + static_cast<std::size_t>(t)) * plane;
            for (std::size_t px = 0; px < plane; ++px) {
                const float r = r_plane[px];
                const float g = g_plane[px];
                const float b = b_plane[px];
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                    throw std::runtime_error("vae.decoder produced non-finite pixel value");
                }
                dst[px * 3U + 0U] = std::clamp(r * 0.5F + 0.5F, 0.0F, 1.0F);
                dst[px * 3U + 1U] = std::clamp(g * 0.5F + 0.5F, 0.0F, 1.0F);
                dst[px * 3U + 2U] = std::clamp(b * 0.5F + 0.5F, 0.0F, 1.0F);
            }
        }
        out_frame_cursor += t_step;

        for (std::int32_t ci = 0; ci < cfg_.vae_decoder_caches; ++ci) {
            auto next_cache = copy_output_f32(outputs, "cache_out_" + std::to_string(ci),
                                              expected_cache_shapes[static_cast<std::size_t>(ci)]);
            for (float v : next_cache) {
                if (!std::isfinite(v)) {
                    throw std::runtime_error("vae.decoder produced non-finite cache value for "
                                             "cache_out_" +
                                             std::to_string(ci));
                }
            }
            caches[static_cast<std::size_t>(ci)] = std::move(next_cache);
        }
    }

    return video_f32;
}

internal::VideoResult
LongCatVideoAvatarPipeline::run(const internal::AudioImageTextToVideoRequest& req,
                                internal::ConfigView config) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_start = Clock::now();

    const Span<const internal::ConfigField> schema{fields_.data(), fields_.size()};
    internal::validate_config(schema, config);

    const auto seed_i64 = *internal::config_get<std::int64_t>(config, schema, "seed");
    if (seed_i64 < 0 ||
        seed_i64 > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("longcat_video_avatar seed must lie in [0, 4294967295]");
    }
    const auto num_steps_i64 = *internal::config_get<std::int64_t>(config, schema, "num_steps");
    if (num_steps_i64 < 1 || num_steps_i64 > 1000) {
        throw std::invalid_argument("longcat_video_avatar num_steps must lie in [1, 1000]");
    }
    validate_bf16_distill_schedule(static_cast<std::int32_t>(num_steps_i64), cfg_);
    const double guidance = *internal::config_get<double>(config, schema, "guidance_scale");
    if (guidance != 1.0) {
        throw std::invalid_argument(
            "longcat_video_avatar distilled v1.6 requires guidance_scale == 1.0");
    }
    const double fps = *internal::config_get<double>(config, schema, "fps");
    if (!std::isfinite(fps) || std::abs(fps - static_cast<double>(cfg_.fps)) > 1.0e-4) {
        throw std::invalid_argument(
            "longcat_video_avatar fps is fixed at bundle build time for audio synchronization");
    }

    // Preflight all request inputs before loading any TensorRT engine.
    if (req.prompt.size() > Umt5UnigramTokenizer::kMaxPromptBytes) {
        throw std::invalid_argument("Prompt exceeds maximum supported byte length (65536 bytes)");
    }
    const auto img_chw = preflight_conditioning_image(req.initial_image, cfg_);

    if (req.audio.samples.empty() || req.audio.channels == 0U) {
        throw std::invalid_argument("LongCatVideoAvatar requires non-empty PCM driving audio");
    }
    if (req.audio.sample_rate.has_value() &&
        (*req.audio.sample_rate == 0U ||
         *req.audio.sample_rate >
             static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))) {
        throw std::invalid_argument("Invalid driving audio sample_rate");
    }
    if (req.audio.channels > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Invalid driving audio channel count");
    }
    const std::int32_t sample_rate = req.audio.sample_rate.has_value()
                                         ? static_cast<std::int32_t>(*req.audio.sample_rate)
                                         : cfg_.whisper_sampling_rate;
    const auto speech =
        prepare_speech_pcm(req.audio.samples.data(), req.audio.samples.size(), sample_rate,
                           static_cast<std::int32_t>(req.audio.channels), cfg_);

    const std::size_t hw =
        static_cast<std::size_t>(cfg_.h_lat) * static_cast<std::size_t>(cfg_.w_lat);
    const std::size_t t_stride = static_cast<std::size_t>(cfg_.num_latent_frames) * hw;
    const std::size_t total_latent_elems = static_cast<std::size_t>(cfg_.vae_z_dim) * t_stride;
    std::vector<float> latents;
    if (!req.initial_latents.empty()) {
        if (req.initial_latents.size() != total_latent_elems) {
            throw std::invalid_argument(
                "longcat_video_avatar initial_latents element count does not match bundle shape");
        }
        latents.resize(total_latent_elems);
        for (std::size_t i = 0; i < total_latent_elems; ++i) {
            const float v = req.initial_latents[i];
            if (!std::isfinite(v) || !std::isfinite(bf16_to_f32(f32_to_bf16(v)))) {
                throw std::invalid_argument(
                    "longcat_video_avatar initial_latents contains non-finite or BF16-overflowing "
                    "value");
            }
            latents[i] = v;
        }
    }

    const std::int32_t num_steps = static_cast<std::int32_t>(num_steps_i64);
    const std::uint64_t seed = static_cast<std::uint64_t>(seed_i64);

    // 1. Tokenize & encode prompt with UMT5-XXL
    const auto tok = tokenizer_.encode(req.prompt, cfg_.max_sequence_length);
    const auto prompt_embeds_bf16 = encode_prompt(tok);

    // 2. Encode driving audio with Whisper-large-v3 encoder
    const auto full_audio_emb = encode_audio(speech);
    const std::size_t per_frame_audio = static_cast<std::size_t>(cfg_.audio_blocks) *
                                        static_cast<std::size_t>(cfg_.whisper_d_model);
    const std::int32_t total_video_frames =
        static_cast<std::int32_t>(full_audio_emb.size() / per_frame_audio);

    // 3. Encode first conditioning frame with Wan2.1 VAE encoder
    const auto cond_latent = encode_first_frame(img_chw);

    // 4. Generate RNG latents if not replayed, and pin frame 0 to cond_latent
    if (latents.empty()) {
        latents = torch_cpu_randn(total_latent_elems, seed);
    }
    for (std::int32_t c = 0; c < cfg_.vae_z_dim; ++c) {
        std::memcpy(latents.data() + static_cast<std::size_t>(c) * t_stride,
                    cond_latent.data() + static_cast<std::size_t>(c) * hw, hw * sizeof(float));
    }

    const auto t_infer = Clock::now();

    // 5. Run 8-step distilled DiT denoising (loraA DMD -> loraB OPSD)
    run_dit_denoising(latents, prompt_embeds_bf16, tok.attention_mask, full_audio_emb,
                      total_video_frames, num_steps);

    // 6. Decode latents with Wan2.1 causal 3D VAE
    internal::VideoResult result{};
    result.frames.num_frames = static_cast<std::uint32_t>(cfg_.num_frames);
    result.frames.height = static_cast<std::uint32_t>(cfg_.height);
    result.frames.width = static_cast<std::uint32_t>(cfg_.width);
    result.frames.channels = 3U;
    result.frames.pixels = decode_video_f32(latents);
    result.timestamps_seconds.resize(static_cast<std::size_t>(cfg_.num_frames));
    for (std::int32_t f = 0; f < cfg_.num_frames; ++f) {
        result.timestamps_seconds[static_cast<std::size_t>(f)] = static_cast<double>(f) / fps;
    }
    result.conditioned_prefix_frames = 1U;
    const auto t_end = Clock::now();
    result.setup_ms = std::chrono::duration<double, std::milli>(t_infer - t_start).count();
    result.inference_ms = std::chrono::duration<double, std::milli>(t_end - t_infer).count();
    return result;
}

} // namespace trtmc::longcat_video_avatar

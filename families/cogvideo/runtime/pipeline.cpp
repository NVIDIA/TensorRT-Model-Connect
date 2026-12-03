/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogvideo/runtime/pipeline.h"

#include "families/cogvideo/runtime/torch_random.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::cogvideo {
namespace {

using Clock = std::chrono::steady_clock;
using internal::ConfigError;
using internal::ConfigField;
using internal::ConfigKind;

constexpr const char* kTextEncoderPlan = "text_encoder.plan";
constexpr const char* kTransformerPlan = "transformer.plan";
constexpr const char* kVaeInitPlan = "vae_decoder_init.plan";
constexpr const char* kVaeStepPlan = "vae_decoder_step.plan";

std::size_t shape_numel(const std::vector<std::int64_t>& shape) {
    std::size_t total = 1;
    for (const auto dim : shape) {
        if (dim <= 0)
            throw std::invalid_argument("CogVideoX tensor shape dimension must be positive");
        const auto u = static_cast<std::size_t>(dim);
        if (total > std::numeric_limits<std::size_t>::max() / u)
            throw std::overflow_error("CogVideoX tensor size overflow");
        total *= u;
    }
    return total;
}

void require_input(const ITrtModule& module, const std::string& name,
                   const std::vector<std::int64_t>& shape, DType dtype) {
    if (!module.has_input(name) || module.tensor_shape(name) != shape ||
        module.tensor_dtype(name) != dtype)
        throw std::invalid_argument("CogVideoX engine input contract mismatch: " + name);
}

void require_output(const ITrtModule& module, const std::string& name,
                    const std::vector<std::int64_t>& shape) {
    if (!module.has_output(name) || module.tensor_shape(name) != shape ||
        module.tensor_dtype(name) != DType::kFloat32)
        throw std::invalid_argument("CogVideoX engine output contract mismatch: " + name);
}

std::vector<float> copy_f32_output(const TensorMap& outputs, const std::string& name,
                                   std::size_t count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("CogVideoX engine output mismatch: " + name);
    const auto* data = static_cast<const float*>(found->second.data);
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i]))
            throw std::runtime_error("CogVideoX engine produced non-finite output: " + name);
    }
    return std::vector<float>(data, data + count);
}

} // namespace

CogVideoPipeline::CogVideoPipeline(ModuleLoader loader, T5Tokenizer tokenizer, RuntimeConfig config)
    : loader_(std::move(loader)), tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      scheduler_(config_.num_train_timesteps, config_.beta_start, config_.beta_end,
                 config_.snr_shift_scale) {
    validate_engines();

    static constexpr std::string_view kEmpty{};
    fields_ = {
        {"negative_prompt", ConfigKind::String, internal::ConfigValue{kEmpty},
         "Classifier-free guidance negative prompt (used when guidance_scale > 1)"},
        {"num_steps", ConfigKind::I64, internal::ConfigValue{config_.default_num_inference_steps},
         "CogVideoX DDIM denoising steps, 1 to num_train_timesteps"},
        {"guidance_scale", ConfigKind::F64, internal::ConfigValue{config_.default_guidance_scale},
         "Classifier-free guidance scale; values <= 1 run conditional pass only"},
        {"use_dynamic_cfg", ConfigKind::Bool, internal::ConfigValue{false},
         "Enable CogVideoX cosine dynamic guidance scale schedule"},
        {"seed", ConfigKind::I64, internal::ConfigValue{std::int64_t{0}},
         "Noise seed in [0, 4294967295]; unused when initial_latents are provided"},
        {"height", ConfigKind::I64, internal::ConfigValue{std::int64_t{config_.height}},
         "Video height in pixels; fixed by the bundle"},
        {"width", ConfigKind::I64, internal::ConfigValue{std::int64_t{config_.width}},
         "Video width in pixels; fixed by the bundle"},
        {"num_frames", ConfigKind::I64, internal::ConfigValue{std::int64_t{config_.num_frames}},
         "Video frame count; fixed by the bundle"},
        {"fps", ConfigKind::F64, internal::ConfigValue{config_.default_fps},
         "Presentation frame rate for result timestamps"},
    };
}

void CogVideoPipeline::validate_engines() const {
    {
        auto enc = loader_(kTextEncoderPlan);
        require_input(*enc, "input_ids", {1, config_.text_length}, DType::kInt32);
        require_output(*enc, "text_embeddings", {1, config_.text_length, config_.text_embed_dim});
    }
    {
        auto dit = loader_(kTransformerPlan);
        const std::vector<std::int64_t> lat_shape{1, config_.latent_frames, config_.latent_channels,
                                                  config_.latent_height, config_.latent_width};
        require_input(*dit, "hidden_states", lat_shape, DType::kFloat32);
        require_input(*dit, "encoder_hidden_states",
                      {1, config_.text_length, config_.text_embed_dim}, DType::kFloat32);
        require_input(*dit, "timestep_embedding", {1, config_.inner_dim}, DType::kFloat32);
        require_output(*dit, "noise_pred", lat_shape);
    }
    {
        auto vae_init = loader_(kVaeInitPlan);
        require_input(*vae_init, "latents",
                      {1, config_.latent_channels, config_.vae_init_latent_frames,
                       config_.latent_height, config_.latent_width},
                      DType::kFloat32);
        require_output(*vae_init, "frames",
                       {1, 3, config_.vae_init_output_frames, config_.height, config_.width});
        if (config_.vae_step_chunk_count > 0) {
            for (const auto& spec : config_.vae_cache_specs)
                require_output(*vae_init, spec.name + "_out", spec.shape);
        }
    }
    if (config_.vae_step_chunk_count > 0) {
        auto vae_step = loader_(kVaeStepPlan);
        require_input(*vae_step, "latents",
                      {1, config_.latent_channels, 2, config_.latent_height, config_.latent_width},
                      DType::kFloat32);
        require_output(*vae_step, "frames",
                       {1, 3, config_.vae_step_output_frames, config_.height, config_.width});
        for (const auto& spec : config_.vae_cache_specs) {
            require_input(*vae_step, spec.name + "_in", spec.shape, DType::kFloat32);
            require_output(*vae_step, spec.name + "_out", spec.shape);
        }
    }
}

std::vector<internal::TaskInstance> CogVideoPipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {fields_.data(), fields_.size()})};
}

CogVideoPipeline::Settings CogVideoPipeline::resolve(internal::ConfigView config) const {
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);
    Settings settings;
    settings.negative_prompt =
        std::string(*internal::config_get<std::string_view>(config, fields, "negative_prompt"));
    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    if (steps < 1 || steps > config_.num_train_timesteps)
        throw ConfigError("CogVideoX num_steps must be in [1, " +
                          std::to_string(config_.num_train_timesteps) + "]");
    settings.num_steps = static_cast<std::int32_t>(steps);
    const auto guidance = *internal::config_get<double>(config, fields, "guidance_scale");
    if (!std::isfinite(guidance) || guidance < 0.0 || guidance > 100.0)
        throw ConfigError("CogVideoX guidance_scale must be finite and in [0, 100]");
    settings.guidance_scale = guidance;
    settings.use_dynamic_cfg = *internal::config_get<bool>(config, fields, "use_dynamic_cfg");
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    if (seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw ConfigError("CogVideoX seed must be in [0, 4294967295]");
    settings.seed = static_cast<std::uint32_t>(seed);
    if (*internal::config_get<std::int64_t>(config, fields, "height") != config_.height ||
        *internal::config_get<std::int64_t>(config, fields, "width") != config_.width ||
        *internal::config_get<std::int64_t>(config, fields, "num_frames") != config_.num_frames)
        throw ConfigError("CogVideoX video geometry is fixed by the bundle (" +
                          std::to_string(config_.num_frames) + "x" +
                          std::to_string(config_.height) + "x" + std::to_string(config_.width) +
                          ")");
    const auto fps = *internal::config_get<double>(config, fields, "fps");
    if (!std::isfinite(fps) || fps < 1e-6 || fps > 240.0)
        throw ConfigError("CogVideoX fps must be finite and in [1e-6, 240]");
    settings.fps = fps;
    return settings;
}

std::pair<std::vector<float>, std::vector<float>>
CogVideoPipeline::encode_prompts(std::string_view prompt, const Settings& settings,
                                 bool do_cfg) const {
    const auto text_len = static_cast<std::size_t>(config_.text_length);
    const auto embed_count = text_len * static_cast<std::size_t>(config_.text_embed_dim);

    auto prompt_ids = tokenizer_.encode_padded(prompt, text_len);
    std::vector<std::int32_t> neg_ids;
    if (do_cfg)
        neg_ids = tokenizer_.encode_padded(settings.negative_prompt, text_len);

    auto enc = loader_(kTextEncoderPlan);
    auto run_one = [&](std::vector<std::int32_t>& ids) {
        TensorMap inputs;
        inputs.emplace("input_ids", Tensor{ids.data(), {1, config_.text_length}, DType::kInt32});
        auto out = copy_f32_output(enc->forward(inputs), "text_embeddings", embed_count);
        quantize_buffer(out, config_.precision);
        return out;
    };

    auto prompt_embeds = run_one(prompt_ids);
    std::vector<float> negative_embeds;
    if (do_cfg)
        negative_embeds = run_one(neg_ids);
    return {std::move(prompt_embeds), std::move(negative_embeds)};
}

std::vector<float> CogVideoPipeline::denoise(std::vector<float> latents,
                                             const std::vector<float>& prompt_embeds,
                                             const std::vector<float>& negative_embeds,
                                             const Settings& settings, bool do_cfg) const {
    const auto timesteps = scheduler_.trailing_timesteps(settings.num_steps);
    const std::vector<std::int64_t> lat_shape{1, config_.latent_frames, config_.latent_channels,
                                              config_.latent_height, config_.latent_width};
    const std::vector<std::int64_t> text_shape{1, config_.text_length, config_.text_embed_dim};
    const std::size_t count = latents.size();

    auto dit = loader_(kTransformerPlan);
    auto run_dit = [&](std::vector<float>& sample, const std::vector<float>& text_emb,
                       std::vector<float>& t_emb) {
        TensorMap inputs;
        inputs.emplace("hidden_states", Tensor{sample.data(), lat_shape, DType::kFloat32});
        inputs.emplace("encoder_hidden_states",
                       Tensor{const_cast<float*>(text_emb.data()), text_shape, DType::kFloat32});
        inputs.emplace("timestep_embedding",
                       Tensor{t_emb.data(), {1, config_.inner_dim}, DType::kFloat32});
        return copy_f32_output(dit->forward(inputs), "noise_pred", count);
    };

    std::vector<float> guided(count);
    for (const std::int32_t t : timesteps) {
        auto t_emb = timestep_embedding(t, config_.inner_dim);
        if (do_cfg) {
            const auto uncond = run_dit(latents, negative_embeds, t_emb);
            const auto cond = run_dit(latents, prompt_embeds, t_emb);
            const double scale =
                settings.use_dynamic_cfg
                    ? dynamic_cfg_scale(settings.guidance_scale, settings.num_steps, t)
                    : settings.guidance_scale;
            for (std::size_t i = 0; i < count; ++i) {
                const double value =
                    static_cast<double>(uncond[i]) +
                    scale * (static_cast<double>(cond[i]) - static_cast<double>(uncond[i]));
                const float guided_val = static_cast<float>(value);
                if (!std::isfinite(guided_val))
                    throw std::runtime_error("CogVideoX CFG produced non-finite prediction");
                guided[i] = guided_val;
            }
        } else {
            guided = run_dit(latents, prompt_embeds, t_emb);
        }
        scheduler_.step_v_prediction(guided.data(), t, settings.num_steps, latents.data(), count,
                                     config_.precision);
        for (const float v : latents) {
            if (!std::isfinite(v))
                throw std::runtime_error("CogVideoX DDIM step produced non-finite latent");
        }
    }
    return latents;
}

ImageResult CogVideoPipeline::decode_latents(const std::vector<float>& latents) const {
    // Permute [1, T_lat, C, H_lat, W_lat] -> [1, C, T_lat, H_lat, W_lat] and scale by 1/s.
    const std::size_t T = static_cast<std::size_t>(config_.latent_frames);
    const std::size_t C = static_cast<std::size_t>(config_.latent_channels);
    const std::size_t H = static_cast<std::size_t>(config_.latent_height);
    const std::size_t W = static_cast<std::size_t>(config_.latent_width);
    const std::size_t hw = H * W;
    const float inv_scale = static_cast<float>(1.0 / config_.vae_scaling_factor);

    std::vector<float> cthw(C * T * hw);
    for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t c = 0; c < C; ++c) {
            const float* src = latents.data() + (t * C + c) * hw;
            float* dst = cthw.data() + (c * T + t) * hw;
            for (std::size_t p = 0; p < hw; ++p) {
                const float scaled = inv_scale * src[p];
                const float quantized = quantize_scalar(scaled, config_.precision);
                if (!std::isfinite(scaled) || !std::isfinite(quantized))
                    throw std::runtime_error(
                        "CogVideoX VAE latent scaling overflowed bundle precision range");
                dst[p] = quantized;
            }
        }
    }

    auto extract_chunk = [&](std::size_t t_start, std::size_t t_len) {
        std::vector<float> chunk(C * t_len * hw);
        for (std::size_t c = 0; c < C; ++c) {
            for (std::size_t dt = 0; dt < t_len; ++dt) {
                const float* src = cthw.data() + (c * T + t_start + dt) * hw;
                float* dst = chunk.data() + (c * t_len + dt) * hw;
                std::copy(src, src + hw, dst);
            }
        }
        return chunk;
    };

    ImageResult result;
    result.num_frames = config_.num_frames;
    result.height = config_.height;
    result.width = config_.width;
    result.channels = 3;
    const std::size_t out_plane =
        static_cast<std::size_t>(config_.height) * static_cast<std::size_t>(config_.width);
    result.pixels.resize(static_cast<std::size_t>(config_.num_frames) * out_plane * 3);

    auto write_frames_cthw = [&](const std::vector<float>& chunk_frames, std::size_t f_offset,
                                 std::size_t f_count) {
        for (std::size_t f = 0; f < f_count; ++f) {
            for (std::size_t p = 0; p < out_plane; ++p) {
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    const float val = chunk_frames[(ch * f_count + f) * out_plane + p];
                    if (!std::isfinite(val))
                        throw std::runtime_error("CogVideoX VAE decoder produced non-finite pixel");
                    result.pixels[((f_offset + f) * out_plane + p) * 3 + ch] =
                        std::clamp(val * 0.5F + 0.5F, 0.0F, 1.0F);
                }
            }
        }
    };

    std::vector<std::vector<float>> caches;
    const std::size_t init_t = static_cast<std::size_t>(config_.vae_init_latent_frames);
    const std::size_t init_f = static_cast<std::size_t>(config_.vae_init_output_frames);
    {
        auto vae_init = loader_(kVaeInitPlan);
        auto chunk0 = extract_chunk(0, init_t);
        TensorMap inputs;
        inputs.emplace("latents",
                       Tensor{chunk0.data(),
                              {1, config_.latent_channels, config_.vae_init_latent_frames,
                               config_.latent_height, config_.latent_width},
                              DType::kFloat32});
        const auto outputs = vae_init->forward(inputs);
        const auto frames0 = copy_f32_output(outputs, "frames", 3 * init_f * out_plane);
        write_frames_cthw(frames0, 0, init_f);
        if (config_.vae_step_chunk_count > 0) {
            caches.reserve(config_.vae_cache_specs.size());
            for (const auto& spec : config_.vae_cache_specs)
                caches.push_back(
                    copy_f32_output(outputs, spec.name + "_out", shape_numel(spec.shape)));
        }
    }

    if (config_.vae_step_chunk_count > 0) {
        auto vae_step = loader_(kVaeStepPlan);
        const std::size_t step_f = static_cast<std::size_t>(config_.vae_step_output_frames);
        std::size_t t_cursor = init_t;
        std::size_t f_cursor = init_f;
        for (std::int32_t step_idx = 0; step_idx < config_.vae_step_chunk_count; ++step_idx) {
            auto chunk = extract_chunk(t_cursor, 2);
            TensorMap inputs;
            inputs.emplace("latents", Tensor{chunk.data(),
                                             {1, config_.latent_channels, 2, config_.latent_height,
                                              config_.latent_width},
                                             DType::kFloat32});
            for (std::size_t ci = 0; ci < config_.vae_cache_specs.size(); ++ci) {
                const auto& spec = config_.vae_cache_specs[ci];
                inputs.emplace(spec.name + "_in",
                               Tensor{caches[ci].data(), spec.shape, DType::kFloat32});
            }
            const auto outputs = vae_step->forward(inputs);
            const auto step_frames = copy_f32_output(outputs, "frames", 3 * step_f * out_plane);
            write_frames_cthw(step_frames, f_cursor, step_f);
            if (step_idx + 1 < config_.vae_step_chunk_count) {
                for (std::size_t ci = 0; ci < config_.vae_cache_specs.size(); ++ci) {
                    const auto& spec = config_.vae_cache_specs[ci];
                    caches[ci] =
                        copy_f32_output(outputs, spec.name + "_out", shape_numel(spec.shape));
                }
            }
            t_cursor += 2;
            f_cursor += step_f;
        }
    }

    return result;
}

internal::VideoResult CogVideoPipeline::run(const internal::TextToVideoRequest& request,
                                            internal::ConfigView config) {
    const auto settings = resolve(config);
    const std::size_t latent_count = config_.latent_numel();

    std::vector<float> latents(latent_count);
    if (!request.initial_latents.empty()) {
        if (request.initial_latents.size() != latent_count)
            throw std::invalid_argument("CogVideoX initial_latents size mismatch: expected " +
                                        std::to_string(latent_count) + ", got " +
                                        std::to_string(request.initial_latents.size()));
        for (std::size_t i = 0; i < latent_count; ++i) {
            const float value = request.initial_latents[i];
            if (!std::isfinite(value))
                throw std::invalid_argument("CogVideoX initial_latents must be finite");
            const float quantized = quantize_scalar(value, config_.precision);
            if (!std::isfinite(quantized))
                throw std::invalid_argument(
                    "CogVideoX initial_latents overflow bundle precision range");
            latents[i] = quantized;
        }
    } else {
        TorchCpuGenerator generator(settings.seed);
        generator.normal(latents.data(), latent_count);
        quantize_buffer(latents, config_.precision);
    }

    const bool do_cfg = settings.guidance_scale > 1.0;

    std::lock_guard<std::mutex> lock(mutex_);
    const auto begin = Clock::now();
    auto [prompt_embeds, negative_embeds] = encode_prompts(request.prompt, settings, do_cfg);
    auto denoised = denoise(std::move(latents), prompt_embeds, negative_embeds, settings, do_cfg);
    auto frames = decode_latents(denoised);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - begin).count();

    internal::VideoResult result;
    result.frames = std::move(frames);
    result.timestamps_seconds.resize(static_cast<std::size_t>(config_.num_frames));
    for (std::int32_t f = 0; f < config_.num_frames; ++f)
        result.timestamps_seconds[static_cast<std::size_t>(f)] =
            static_cast<double>(f) / settings.fps;
    result.conditioned_prefix_frames = 0;
    result.setup_ms = 0.0;
    result.inference_ms = elapsed_ms;
    return result;
}

} // namespace trtmc::cogvideo

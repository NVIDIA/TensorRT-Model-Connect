/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogview4/runtime/pipeline.h"

#include "families/cogview4/runtime/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::cogview4 {
namespace {

using Clock = std::chrono::steady_clock;
using internal::ConfigError;
using internal::ConfigField;
using internal::ConfigKind;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void require_io_counts(const ITrtModule& module, std::size_t expected_inputs,
                       std::size_t expected_outputs, const char* engine) {
    if (module.input_info().size() != expected_inputs ||
        module.output_info().size() != expected_outputs) {
        throw std::runtime_error(std::string("cogview4 ") + engine +
                                 " has unexpected input/output tensor count");
    }
}

void require_tensor_spec(const ITrtModule& module, bool is_input, const std::string& name,
                         const std::vector<std::int64_t>& expected_shape, DType expected_dtype,
                         const char* engine) {
    const bool exists = is_input ? module.has_input(name) : module.has_output(name);
    if (!exists) {
        throw std::runtime_error(std::string("cogview4 ") + engine + " missing tensor: " + name);
    }
    if (module.tensor_dtype(name) != expected_dtype) {
        throw std::runtime_error(std::string("cogview4 ") + engine +
                                 " dtype mismatch for tensor: " + name);
    }
    const auto shape = module.tensor_shape(name);
    if (shape.size() != expected_shape.size()) {
        throw std::runtime_error(std::string("cogview4 ") + engine +
                                 " rank mismatch for tensor: " + name);
    }
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (expected_shape[i] != -1 && shape[i] != expected_shape[i]) {
            throw std::runtime_error(std::string("cogview4 ") + engine +
                                     " shape mismatch for tensor: " + name);
        }
    }
}

void require_profile_bounds(const ITrtModule& module, const std::string& name, std::size_t axis,
                            std::int64_t required_min, std::int64_t required_max,
                            const std::vector<std::int64_t>& expected_static, const char* engine) {
    if (module.optimization_profile_count() < 1) {
        throw std::runtime_error(std::string("cogview4 ") + engine +
                                 " has no optimization profile");
    }
    const auto lo = module.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
    const auto opt = module.input_profile_shape(name, 0, ProfileShapeSelector::kOpt);
    const auto hi = module.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
    if (lo.size() != expected_static.size() || opt.size() != expected_static.size() ||
        hi.size() != expected_static.size() || axis >= lo.size() || lo[axis] > required_min ||
        hi[axis] < required_max || opt[axis] < lo[axis] || opt[axis] > hi[axis]) {
        throw std::runtime_error(std::string("cogview4 ") + engine +
                                 " optimization profile does not cover required bounds for " +
                                 name);
    }
    for (std::size_t i = 0; i < expected_static.size(); ++i) {
        if (i == axis)
            continue;
        if (lo[i] != expected_static[i] || opt[i] != expected_static[i] ||
            hi[i] != expected_static[i]) {
            throw std::runtime_error(std::string("cogview4 ") + engine +
                                     " optimization profile static dimension mismatch for " + name);
        }
    }
}

std::vector<float> copy_f32_output(const TensorMap& outputs, const char* name,
                                   const std::vector<std::int64_t>& expected_shape,
                                   std::size_t count, const char* engine) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.data == nullptr || it->second.dtype != DType::kFloat32 ||
        it->second.shape != expected_shape || it->second.numel() != count) {
        throw std::runtime_error(std::string("cogview4 ") + engine +
                                 " returned unexpected output: " + name);
    }
    const auto* ptr = static_cast<const float*>(it->second.data);
    return std::vector<float>(ptr, ptr + count);
}

} // namespace

Pipeline::Pipeline(Engines engines, std::unique_ptr<GlmBpeTokenizer> tokenizer,
                   std::vector<char> text_embeddings, RuntimeConfig config)
    : engines_(std::move(engines)), tokenizer_(std::move(tokenizer)),
      text_embeddings_(std::move(text_embeddings)), config_(std::move(config)) {
    if (!engines_.text_encoder || !engines_.denoiser || !engines_.vae_decoder || !tokenizer_) {
        throw std::invalid_argument("cogview4 requires three engines and a tokenizer");
    }

    if (tokenizer_->total_vocab_size() > config_.text_encoder.vocab_size ||
        tokenizer_->prefix_token_ids() != config_.text_encoder.prefix_token_ids ||
        tokenizer_->suffix_token_ids() != config_.text_encoder.suffix_token_ids) {
        throw std::runtime_error("cogview4 tokenizer.json disagrees with runtime.json");
    }

    const std::size_t embed_elem_bytes = dtype_size(config_.text_encoder.embed_dtype);
    const std::size_t expected_embed_bytes =
        static_cast<std::size_t>(config_.text_encoder.vocab_size) *
        static_cast<std::size_t>(config_.text_encoder.hidden_size) * embed_elem_bytes;
    if (text_embeddings_.size() != expected_embed_bytes) {
        throw std::runtime_error(
            "cogview4 text_embeddings.bin byte size does not match runtime.json");
    }

    // Validate GlmModel text encoder contract (TrtModuleImpl initializes dynamic inputs to kOpt
    // and dynamic outputs to kMax).
    require_io_counts(*engines_.text_encoder, 1u, 1u, "text_encoder");
    require_profile_bounds(*engines_.text_encoder, "inputs_embeds", 1, config_.prompt_pad_multiple,
                           config_.max_padded_seq_len, {1, -1, config_.text_encoder.hidden_size},
                           "text_encoder");
    const auto te_opt =
        engines_.text_encoder->input_profile_shape("inputs_embeds", 0, ProfileShapeSelector::kOpt);
    const auto te_max =
        engines_.text_encoder->input_profile_shape("inputs_embeds", 0, ProfileShapeSelector::kMax);
    require_tensor_spec(*engines_.text_encoder, true, "inputs_embeds", te_opt, DType::kFloat32,
                        "text_encoder");
    require_tensor_spec(*engines_.text_encoder, false, "hidden_states", te_max, DType::kFloat32,
                        "text_encoder");

    // Validate CogView4Transformer2DModel DiT denoiser contract.
    require_io_counts(*engines_.denoiser, 6u, 1u, "denoiser");
    require_profile_bounds(*engines_.denoiser, "encoder_hidden_states", 1,
                           config_.prompt_pad_multiple, config_.max_padded_seq_len,
                           {1, -1, config_.text_encoder.hidden_size}, "denoiser");
    const auto dit_opt = engines_.denoiser->input_profile_shape("encoder_hidden_states", 0,
                                                                ProfileShapeSelector::kOpt);
    require_tensor_spec(*engines_.denoiser, true, "latents",
                        {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                        DType::kFloat32, "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "encoder_hidden_states", dit_opt, DType::kFloat32,
                        "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "timestep", {1}, DType::kFloat32, "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "original_size", {1, 2}, DType::kFloat32,
                        "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "target_size", {1, 2}, DType::kFloat32,
                        "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "crop_coords", {1, 2}, DType::kFloat32,
                        "denoiser");
    require_tensor_spec(*engines_.denoiser, false, "velocity",
                        {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                        DType::kFloat32, "denoiser");

    // Validate AutoencoderKL VAE decoder contract.
    require_io_counts(*engines_.vae_decoder, 1u, 1u, "vae_decoder");
    require_tensor_spec(*engines_.vae_decoder, true, "latents",
                        {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                        DType::kFloat32, "vae_decoder");
    require_tensor_spec(*engines_.vae_decoder, false, "image",
                        {1, config_.image_channels, config_.image_height, config_.image_width},
                        DType::kFloat32, "vae_decoder");

    static constexpr std::string_view kEmpty{};
    fields_ = {
        {"seed", ConfigKind::I64, std::int64_t{0},
         "Seed for Gaussian initial latents when initial_latents is empty"},
        {"num_steps", ConfigKind::I64, std::int64_t{config_.scheduler.default_num_steps},
         "Number of FlowMatch Euler denoising steps"},
        {"cfg_scale", ConfigKind::F64, config_.scheduler.default_cfg_scale,
         "Classifier-free guidance scale; CFG is active when > 1.0"},
        {"negative_prompt", ConfigKind::String, internal::ConfigValue{kEmpty},
         "Negative prompt encoded when cfg_scale > 1.0"},
        {"height", ConfigKind::I64, std::int64_t{config_.image_height},
         "Output image height in pixels (fixed by the bundle)"},
        {"width", ConfigKind::I64, std::int64_t{config_.image_width},
         "Output image width in pixels (fixed by the bundle)"},
        {"original_height", ConfigKind::I64, std::int64_t{config_.image_height},
         "SDXL micro-conditioning original height in pixels"},
        {"original_width", ConfigKind::I64, std::int64_t{config_.image_width},
         "SDXL micro-conditioning original width in pixels"},
        {"crop_top", ConfigKind::I64, std::int64_t{0},
         "SDXL micro-conditioning top crop coordinate in pixels"},
        {"crop_left", ConfigKind::I64, std::int64_t{0},
         "SDXL micro-conditioning left crop coordinate in pixels"},
    };
}

void Pipeline::drain_stream() noexcept {
    if (engines_.stream)
        (void)cudaStreamSynchronize(engines_.stream.get());
}

Pipeline::~Pipeline() {
    drain_stream();
    engines_.vae_decoder.reset();
    engines_.denoiser.reset();
    engines_.text_encoder.reset();
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(
        *this, Span<const ConfigField>{fields_.data(), fields_.size()})};
}

GenerationSettings Pipeline::resolve_settings(internal::ConfigView config) const {
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);

    GenerationSettings s;
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    if (seed < 0)
        throw ConfigError("cogview4 seed must be non-negative");
    s.seed = static_cast<std::uint64_t>(seed);

    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    if (steps < 1 || steps > config_.scheduler.num_train_timesteps) {
        throw ConfigError("cogview4 num_steps must be in [1, " +
                          std::to_string(config_.scheduler.num_train_timesteps) + "]");
    }
    s.num_steps = static_cast<std::int32_t>(steps);

    const auto cfg_scale = *internal::config_get<double>(config, fields, "cfg_scale");
    if (!std::isfinite(cfg_scale) || cfg_scale < 0.0 ||
        cfg_scale > static_cast<double>(std::numeric_limits<float>::max()) ||
        !std::isfinite(static_cast<float>(cfg_scale))) {
        throw ConfigError("cogview4 cfg_scale must be a finite non-negative float32");
    }
    s.cfg_scale = cfg_scale;

    s.negative_prompt =
        std::string(*internal::config_get<std::string_view>(config, fields, "negative_prompt"));

    const auto h = *internal::config_get<std::int64_t>(config, fields, "height");
    const auto w = *internal::config_get<std::int64_t>(config, fields, "width");
    if (h != config_.image_height || w != config_.image_width) {
        throw ConfigError("cogview4 bundle generates " + std::to_string(config_.image_width) + "x" +
                          std::to_string(config_.image_height) +
                          " images; rebuild for another resolution");
    }

    const auto orig_h = *internal::config_get<std::int64_t>(config, fields, "original_height");
    const auto orig_w = *internal::config_get<std::int64_t>(config, fields, "original_width");
    if (orig_h < 1 || orig_h > 65536 || orig_w < 1 || orig_w > 65536) {
        throw ConfigError("cogview4 original_height and original_width must be in [1, 65536]");
    }
    s.original_height = static_cast<float>(orig_h);
    s.original_width = static_cast<float>(orig_w);

    const auto crop_t = *internal::config_get<std::int64_t>(config, fields, "crop_top");
    const auto crop_l = *internal::config_get<std::int64_t>(config, fields, "crop_left");
    if (crop_t < 0 || crop_t > 65536 || crop_l < 0 || crop_l > 65536) {
        throw ConfigError("cogview4 crop_top and crop_left must be in [0, 65536]");
    }
    s.crop_top = static_cast<float>(crop_t);
    s.crop_left = static_cast<float>(crop_l);
    return s;
}

void Pipeline::gather_text_embedding(std::int32_t token_id, float* dst) const {
    if (token_id < 0 || token_id >= config_.text_encoder.vocab_size)
        throw std::out_of_range("cogview4 token_id outside embedding table");
    const std::size_t h = static_cast<std::size_t>(config_.text_encoder.hidden_size);
    if (config_.text_encoder.embed_dtype == DType::kFloat32) {
        const auto* src =
            text_embeddings_.data() + static_cast<std::size_t>(token_id) * h * sizeof(float);
        for (std::size_t i = 0; i < h; ++i) {
            float val = 0.0F;
            std::memcpy(&val, src + i * sizeof(float), sizeof(float));
            if (!std::isfinite(val))
                throw std::runtime_error("cogview4 text_embeddings.bin contains non-finite value");
            dst[i] = val;
        }
        return;
    }
    const auto* src = reinterpret_cast<const unsigned char*>(text_embeddings_.data()) +
                      static_cast<std::size_t>(token_id) * h * 2u;
    for (std::size_t i = 0; i < h; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[2u * i]) |
                                   (static_cast<std::uint32_t>(src[2u * i + 1u]) << 8);
        const std::uint32_t wide = bits << 16;
        float val = 0.0F;
        std::memcpy(&val, &wide, sizeof(float));
        if (!std::isfinite(val))
            throw std::runtime_error("cogview4 text_embeddings.bin contains non-finite value");
        dst[i] = val;
    }
}

std::vector<float> Pipeline::encode_prompt_embeds(std::string_view prompt,
                                                  std::int32_t& out_seq_len) {
    const auto ids = tokenizer_->encode_prompt_padded(
        prompt, static_cast<std::size_t>(config_.max_sequence_length),
        config_.text_encoder.pad_token_id, static_cast<std::size_t>(config_.prompt_pad_multiple));
    if (ids.empty() || ids.size() > static_cast<std::size_t>(config_.max_padded_seq_len) ||
        ids.size() < static_cast<std::size_t>(config_.prompt_pad_multiple)) {
        throw std::runtime_error("cogview4 padded prompt length outside bundle bounds");
    }

    const std::size_t s = ids.size();
    const std::size_t h = static_cast<std::size_t>(config_.text_encoder.hidden_size);
    std::vector<float> embeds(s * h);
    for (std::size_t i = 0; i < s; ++i)
        gather_text_embedding(ids[i], embeds.data() + i * h);

    TensorMap in;
    in["inputs_embeds"] = {
        embeds.data(),
        {1, static_cast<std::int64_t>(s), config_.text_encoder.hidden_size},
        DType::kFloat32,
    };
    const std::vector<std::int64_t> expected_hidden_shape{1, static_cast<std::int64_t>(s),
                                                          config_.text_encoder.hidden_size};
    auto hidden = copy_f32_output(engines_.text_encoder->forward(in), "hidden_states",
                                  expected_hidden_shape, s * h, "text_encoder");
    for (const float v : hidden) {
        if (!std::isfinite(v))
            throw std::runtime_error("cogview4 text_encoder produced non-finite hidden state");
    }
    out_seq_len = static_cast<std::int32_t>(s);
    return hidden;
}

std::vector<float> Pipeline::predict_velocity(const std::vector<float>& latents,
                                              const std::vector<float>& prompt_embeds,
                                              std::int32_t seq_len, float timestep,
                                              const GenerationSettings& settings) {
    float original_size[2] = {settings.original_height, settings.original_width};
    float target_size[2] = {static_cast<float>(config_.image_height),
                            static_cast<float>(config_.image_width)};
    float crop_coords[2] = {settings.crop_top, settings.crop_left};

    const std::vector<std::int64_t> latent_shape{1, config_.latent_channels, config_.latent_height,
                                                 config_.latent_width};
    TensorMap in;
    in["latents"] = {const_cast<float*>(latents.data()), latent_shape, DType::kFloat32};
    in["encoder_hidden_states"] = {const_cast<float*>(prompt_embeds.data()),
                                   {1, seq_len, config_.text_encoder.hidden_size},
                                   DType::kFloat32};
    in["timestep"] = {&timestep, {1}, DType::kFloat32};
    in["original_size"] = {original_size, {1, 2}, DType::kFloat32};
    in["target_size"] = {target_size, {1, 2}, DType::kFloat32};
    in["crop_coords"] = {crop_coords, {1, 2}, DType::kFloat32};
    return copy_f32_output(engines_.denoiser->forward(in), "velocity", latent_shape,
                           config_.latent_count(), "denoiser");
}

ImageResult Pipeline::decode_vae(const std::vector<float>& latents) {
    TensorMap in;
    in["latents"] = {const_cast<float*>(latents.data()),
                     {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                     DType::kFloat32};
    const std::size_t h = static_cast<std::size_t>(config_.image_height);
    const std::size_t w = static_cast<std::size_t>(config_.image_width);
    const std::size_t c = static_cast<std::size_t>(config_.image_channels);
    const std::vector<std::int64_t> expected_img_shape{1, config_.image_channels,
                                                       config_.image_height, config_.image_width};
    const auto nchw = copy_f32_output(engines_.vae_decoder->forward(in), "image",
                                      expected_img_shape, c * h * w, "vae_decoder");

    std::vector<float> hwc(h * w * c);
    const std::size_t plane = h * w;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t spatial = y * w + x;
            for (std::size_t ch = 0; ch < c; ++ch) {
                const float raw = nchw[ch * plane + spatial];
                if (!std::isfinite(raw))
                    throw std::runtime_error("cogview4 VAE decoder produced non-finite pixel");
                hwc[spatial * c + ch] = std::clamp(raw * 0.5F + 0.5F, 0.0F, 1.0F);
            }
        }
    }
    ImageResult result;
    result.pixels = std::move(hwc);
    result.height = config_.image_height;
    result.width = config_.image_width;
    result.channels = config_.image_channels;
    result.num_frames = 1;
    return result;
}

ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                          internal::ConfigView config) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto settings = resolve_settings(config);
    FlowMatchSchedule schedule;
    try {
        schedule = build_flow_match_schedule(settings.num_steps, config_.image_seq_len(),
                                             config_.scheduler);
    } catch (const std::invalid_argument& err) {
        throw ConfigError(err.what());
    }

    std::vector<float> latents;
    if (!request.initial_latents.empty()) {
        if (request.initial_latents.size() != config_.latent_count()) {
            throw std::invalid_argument("cogview4 initial_latents count (" +
                                        std::to_string(request.initial_latents.size()) +
                                        ") does not match expected " +
                                        std::to_string(config_.latent_count()));
        }
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        const bool check_bf16 = (config_.compute_dtype == DType::kBFloat16);
        for (const float v : latents) {
            if (!std::isfinite(v) || (check_bf16 && !is_bf16_representable(v))) {
                throw std::invalid_argument(
                    "cogview4 initial_latents contains NaN, Inf, or value overflowing BF16");
            }
        }
    } else {
        latents = sample_initial_latents(settings.seed, config_.latent_count());
    }

    try {
        const auto t0 = Clock::now();
        std::int32_t prompt_seq_len = 0;
        const auto prompt_embeds = encode_prompt_embeds(request.prompt, prompt_seq_len);
        const bool do_cfg = settings.cfg_scale > 1.0;
        std::int32_t neg_seq_len = 0;
        std::vector<float> neg_embeds;
        if (do_cfg)
            neg_embeds = encode_prompt_embeds(settings.negative_prompt, neg_seq_len);
        const auto t1 = Clock::now();

        for (std::int32_t step = 0; step < settings.num_steps; ++step) {
            const float model_t = schedule.timesteps[static_cast<std::size_t>(step)];
            auto noise_pred =
                predict_velocity(latents, prompt_embeds, prompt_seq_len, model_t, settings);
            if (do_cfg) {
                const auto noise_uncond =
                    predict_velocity(latents, neg_embeds, neg_seq_len, model_t, settings);
                const double gs = settings.cfg_scale;
                for (std::size_t i = 0; i < noise_pred.size(); ++i) {
                    if (!std::isfinite(noise_pred[i]) || !std::isfinite(noise_uncond[i])) {
                        throw std::runtime_error(
                            "cogview4 denoiser produced non-finite prediction");
                    }
                    const float guided =
                        static_cast<float>(static_cast<double>(noise_uncond[i]) +
                                           gs * (static_cast<double>(noise_pred[i]) -
                                                 static_cast<double>(noise_uncond[i])));
                    if (!std::isfinite(guided))
                        throw std::runtime_error("cogview4 CFG guidance overflowed float32");
                    noise_pred[i] = guided;
                }
            }
            apply_euler_step(latents, noise_pred, schedule.sigmas[static_cast<std::size_t>(step)],
                             schedule.sigmas[static_cast<std::size_t>(step + 1)],
                             config_.compute_dtype);
        }
        const auto t2 = Clock::now();

        auto result = decode_vae(latents);
        const auto t3 = Clock::now();
        std::cerr << "[trtmc.cogview4] text_ms=" << elapsed_ms(t0, t1)
                  << " denoise_ms=" << elapsed_ms(t1, t2) << " vae_ms=" << elapsed_ms(t2, t3)
                  << '\n';
        return result;
    } catch (...) {
        drain_stream();
        throw;
    }
}

} // namespace trtmc::cogview4

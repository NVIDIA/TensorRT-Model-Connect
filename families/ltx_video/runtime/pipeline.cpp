/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx_video/runtime/pipeline.h"

#include "families/ltx_video/runtime/ltx_video_scheduler_helpers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace trtmc {
namespace {

using half_bits_t = uint16_t;
constexpr int32_t kTrainingTimesteps = 1000;
constexpr std::size_t kMaxPromptBytes = 1024 * 1024;

half_bits_t fp32_to_fp16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0)
        return static_cast<half_bits_t>(sign);
    if (exp >= 31)
        return static_cast<half_bits_t>(sign | 0x7C00U);
    return static_cast<half_bits_t>(sign | (static_cast<uint32_t>(exp) << 10U) | (mant >> 13U));
}

float fp16_to_fp32(half_bits_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16U;
    const uint32_t exp = (h >> 10U) & 0x1FU;
    const uint32_t mant = h & 0x3FFU;
    uint32_t bits = sign;
    if (exp == 31U) {
        bits |= 0x7F800000U | (mant << 13U);
    } else if (exp != 0U) {
        bits |= (exp - 15U + 127U) << 23U;
        bits |= mant << 13U;
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

half_bits_t fp32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<half_bits_t>(bits >> 16U);
}

float bf16_to_fp32(half_bits_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16U;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

DType require_input_dtype(const ITrtModule& module, const std::string& name) {
    for (const auto& info : module.input_info()) {
        if (info.name == name)
            return info.dtype;
    }
    throw std::runtime_error("LTX engine is missing required input: " + name);
}

std::vector<half_bits_t> convert_float_to_16(const std::vector<float>& src, DType dtype) {
    std::vector<half_bits_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = (dtype == DType::kBFloat16) ? fp32_to_bf16(src[i]) : fp32_to_fp16(src[i]);
    }
    return dst;
}

std::vector<float> tensor_to_float_vector(const Tensor& tensor, const std::vector<int64_t>& shape) {
    if (tensor.shape != shape)
        throw std::runtime_error("LTX engine output layout disagrees with its built profile");
    std::size_t count = 1;
    for (const auto value : shape) {
        if (value <= 0 || static_cast<uint64_t>(value) > std::vector<float>().max_size() / count)
            throw std::runtime_error("LTX engine output dimensions exceed addressable storage");
        count *= static_cast<size_t>(value);
    }
    const auto alignment = tensor.dtype == DType::kFloat32 ? alignof(float) : alignof(half_bits_t);
    if (tensor.data == nullptr || reinterpret_cast<std::uintptr_t>(tensor.data) % alignment)
        throw std::runtime_error("LTX engine output size does not match its contract");
    std::vector<float> out(count);
    if (tensor.dtype == DType::kFloat32) {
        const auto* src = static_cast<const float*>(tensor.data);
        std::copy_n(src, count, out.data());
    } else if (tensor.dtype == DType::kFloat16) {
        const auto* src = static_cast<const half_bits_t*>(tensor.data);
        for (std::size_t i = 0; i < count; ++i)
            out[i] = fp16_to_fp32(src[i]);
    } else if (tensor.dtype == DType::kBFloat16) {
        const auto* src = static_cast<const half_bits_t*>(tensor.data);
        for (std::size_t i = 0; i < count; ++i)
            out[i] = bf16_to_fp32(src[i]);
    } else
        throw std::runtime_error("LTX engine output has an unsupported dtype");
    return out;
}

Tensor make_float_tensor(const std::vector<float>& values, const std::vector<int64_t>& shape) {
    return Tensor{const_cast<float*>(values.data()), shape, DType::kFloat32};
}

Tensor make_model_tensor(const std::vector<float>& values, std::vector<half_bits_t>& scratch16,
                         DType dtype, const std::vector<int64_t>& shape) {
    if (dtype == DType::kFloat32)
        return make_float_tensor(values, shape);
    if (dtype != DType::kFloat16 && dtype != DType::kBFloat16)
        throw std::runtime_error("LTX expected a floating-point engine input");
    scratch16 = convert_float_to_16(values, dtype);
    return Tensor{scratch16.data(), shape, dtype};
}

bool should_log_progress(int32_t step, int32_t num_steps) {
    return (step + 1) % 5 == 0 || step + 1 == num_steps;
}

int32_t latent_frames(const LTXVideoDiffusionConfig& config) {
    return (config.video_num_frames - 1) / std::max(config.scale_factor_temporal, 1) + 1;
}

int32_t latent_height(const LTXVideoDiffusionConfig& config) {
    return config.video_height / std::max(config.scale_factor_spatial, 1);
}

int32_t latent_width(const LTXVideoDiffusionConfig& config) {
    return config.video_width / std::max(config.scale_factor_spatial, 1);
}

int32_t ltx_sequence_length(const LTXVideoDiffusionConfig& config) {
    const int32_t frames = latent_frames(config), height = latent_height(config),
                  width = latent_width(config);
    if (frames <= 0 || height <= 0 || width <= 0 || frames > INT32_MAX / height ||
        frames * height > INT32_MAX / width)
        throw std::runtime_error("LTX packed latent sequence exceeds the profile");
    return frames * height * width;
}

std::vector<int32_t> tokenize_t5(const ITokenizer& tokenizer, const std::string& text,
                                 int32_t max_len) {
    constexpr int32_t kT5EosTokenId = 1;
    std::vector<int32_t> ids = tokenizer.encode(text);
    if (!ids.empty() && ids.front() == kT5EosTokenId)
        ids.erase(ids.begin());
    if (ids.empty() || ids.back() != kT5EosTokenId)
        ids.push_back(kT5EosTokenId);
    if (ids.size() > static_cast<size_t>(max_len)) {
        ids.resize(static_cast<std::size_t>(max_len));
        ids.back() = kT5EosTokenId;
    }
    return ids;
}

std::vector<float> make_initial_packed_latents(std::size_t count, int32_t seed) {
    std::vector<float> latents(count);
    std::mt19937 gen(static_cast<uint32_t>(seed));
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& v : latents)
        v = dist(gen);
    return latents;
}

void unpack_ltx_latents_for_vae(const std::vector<float>& packed,
                                const LTXVideoDiffusionConfig& config, std::vector<float>& out) {
    const int32_t channels = config.z_dim;
    const int32_t frames = latent_frames(config);
    const int32_t height = latent_height(config);
    const int32_t width = latent_width(config);
    const auto channel_stride = static_cast<std::size_t>(frames) *
                                static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    out.assign(static_cast<std::size_t>(channels) * channel_stride, 0.0F);

    for (int32_t f = 0; f < frames; ++f) {
        for (int32_t y = 0; y < height; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                const auto token = (static_cast<std::size_t>(f) * static_cast<std::size_t>(height) +
                                    static_cast<std::size_t>(y)) *
                                       static_cast<std::size_t>(width) +
                                   static_cast<std::size_t>(x);
                const float* src = packed.data() + token * static_cast<std::size_t>(channels);
                for (int32_t c = 0; c < channels; ++c) {
                    const auto dst =
                        static_cast<std::size_t>(c) * channel_stride +
                        (static_cast<std::size_t>(f) * static_cast<std::size_t>(height) +
                         static_cast<std::size_t>(y)) *
                            static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(x);
                    out[dst] = src[static_cast<std::size_t>(c)];
                }
            }
        }
    }
}

void denormalize_ltx_latents_for_vae(std::vector<float>& latents,
                                     const LTXVideoDiffusionConfig& config) {
    const int32_t channels = config.z_dim;
    if (channels <= 0 || config.latents_mean.size() < static_cast<std::size_t>(channels) ||
        config.latents_std.size() < static_cast<std::size_t>(channels)) {
        return;
    }

    const int32_t frames = latent_frames(config);
    const int32_t height = latent_height(config);
    const int32_t width = latent_width(config);
    const auto channel_stride = static_cast<std::size_t>(frames) *
                                static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    const float scaling = (config.vae_scaling_factor > 0.0F) ? config.vae_scaling_factor : 1.0F;

    for (int32_t c = 0; c < channels; ++c) {
        const float mean = config.latents_mean[static_cast<std::size_t>(c)];
        const float std_val = config.latents_std[static_cast<std::size_t>(c)];
        const auto offset = static_cast<std::size_t>(c) * channel_stride;
        for (std::size_t i = 0; i < channel_stride && offset + i < latents.size(); ++i)
            latents[offset + i] = latents[offset + i] * std_val / scaling + mean;
    }
}

void vae_output_to_video(const std::vector<float>& raw, const LTXVideoDiffusionConfig& config,
                         LTXVideoResult& result) {
    const int32_t frames = config.video_num_frames;
    const int32_t height = config.video_height;
    const int32_t width = config.video_width;
    const auto frame_stride = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    const auto channel_stride = static_cast<std::size_t>(frames) * frame_stride;

    result.frames.assign(static_cast<std::size_t>(frames) * frame_stride * 3U, 0.0F);
    result.num_frames = frames;
    result.height = height;
    result.width = width;

    for (int32_t f = 0; f < frames; ++f) {
        for (int32_t y = 0; y < height; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                const auto spatial = static_cast<std::size_t>(f) * frame_stride +
                                     static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                     static_cast<std::size_t>(x);
                const auto dst = spatial * 3U;
                for (int32_t c = 0; c < 3; ++c) {
                    const auto src = static_cast<std::size_t>(c) * channel_stride + spatial;
                    const float v = (raw[src] + 1.0F) * 0.5F;
                    if (!std::isfinite(v))
                        throw std::runtime_error("LTX VAE returned a non-finite pixel");
                    result.frames[dst + static_cast<std::size_t>(c)] = std::clamp(v, 0.0F, 1.0F);
                }
            }
        }
    }
}

void apply_cfg_and_rescale(const std::vector<float>& cond, const std::vector<float>& uncond,
                           float guidance_scale, float guidance_rescale, std::vector<float>& out) {
    out.resize(cond.size());
    for (std::size_t i = 0; i < cond.size(); ++i)
        out[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]);

    if (guidance_rescale <= 0.0F || out.empty())
        return;

    const auto mean_std = [](const std::vector<float>& values) {
        const double mean =
            std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
        double var = 0.0;
        for (float v : values) {
            const double d = static_cast<double>(v) - mean;
            var += d * d;
        }
        return std::sqrt(var / static_cast<double>(values.size()) + 1e-12);
    };

    const double std_text = mean_std(cond);
    const double std_cfg = mean_std(out);
    const double scale = std_text / std::max(std_cfg, 1e-12);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const float rescaled = static_cast<float>(static_cast<double>(out[i]) * scale);
        out[i] = guidance_rescale * rescaled + (1.0F - guidance_rescale) * out[i];
    }
}

ImageResult video_to_image_result(LTXVideoResult&& video) {
    ImageResult image;
    image.pixels = std::move(video.frames);
    image.height = video.height;
    image.width = video.width;
    image.channels = 3;
    image.num_frames = video.num_frames;
    return image;
}

} // namespace

LTXVideoOptions parse_ltx_video_options(const std::string& config_json) {
    const auto document = nlohmann::json::parse(config_json);
    if (!document.is_object())
        throw std::runtime_error("LTX runtime.json must be a JSON object");
    const auto& frame_rate = document.at("frame_rate");
    if (!frame_rate.is_number_integer() && !frame_rate.is_number_unsigned())
        throw std::runtime_error("LTX runtime.json frame_rate must be an integer");
    const auto& guidance_rescale = document.at("guidance_rescale");
    if (!guidance_rescale.is_number())
        throw std::runtime_error("LTX runtime.json guidance_rescale must be numeric");
    LTXVideoOptions options;
    options.negative_prompt = document.at("negative_prompt").get<std::string>();
    if (frame_rate <= 0 || frame_rate > INT32_MAX)
        throw std::runtime_error("LTX frame rate exceeds its profile");
    options.frame_rate = frame_rate.get<int32_t>();
    options.guidance_rescale = guidance_rescale.get<float>();
    if (!std::isfinite(options.guidance_rescale))
        throw std::runtime_error("Invalid LTX guidance rescale");
    return options;
}

void validate_ltx_profile(const LTXVideoDiffusionConfig& c, const LTXVideoOptions& options) {
    if (c.video_num_frames <= 0 || c.video_height <= 0 || c.video_width <= 0 ||
        c.scale_factor_temporal <= 0 || c.scale_factor_spatial <= 0 ||
        (c.video_num_frames - 1) % c.scale_factor_temporal ||
        c.video_height % c.scale_factor_spatial || c.video_width % c.scale_factor_spatial ||
        c.z_dim <= 0 || c.text_seq_len <= 0 || c.text_encoder_dim <= 0 ||
        c.num_inference_steps <= 0 || c.num_inference_steps > kTrainingTimesteps ||
        options.negative_prompt.size() > kMaxPromptBytes || !std::isfinite(c.guidance_scale) ||
        options.frame_rate <= 0)
        throw std::runtime_error("Invalid LTX video, text or diffusion profile");
    const auto max = std::vector<float>().max_size();
    const auto seq = static_cast<size_t>(ltx_sequence_length(c));
    if (seq > max / static_cast<size_t>(c.z_dim) ||
        static_cast<size_t>(c.text_seq_len) > max / static_cast<size_t>(c.text_encoder_dim) ||
        static_cast<size_t>(c.video_num_frames) >
            max / 3U / static_cast<size_t>(c.video_height) / static_cast<size_t>(c.video_width))
        throw std::runtime_error("LTX profile exceeds addressable tensor storage");
}

LTXVideoPipeline::LTXVideoPipeline(std::unique_ptr<ITrtModule> text_encoder,
                                   std::unique_ptr<ITrtModule> denoiser,
                                   std::unique_ptr<ITrtModule> vae, LTXVideoDiffusionConfig config,
                                   LTXVideoOptions options, std::shared_ptr<ITokenizer> tokenizer,
                                   std::string model_id_str, std::string primary_task)
    : text_encoder_(std::move(text_encoder)), denoiser_(std::move(denoiser)), vae_(std::move(vae)),
      config_(std::move(config)), options_(std::move(options)), tokenizer_(std::move(tokenizer)),
      model_id_(std::move(model_id_str)), primary_task_(std::move(primary_task)) {
    validate_ltx_profile(config_, options_);
    using K = internal::ConfigKind;
    fields_ = {{"seed", K::I64, int64_t{0},
                "Native RNG seed; negative values use zero. Replay latents bypass initialization."},
               {"num_steps", K::I64, int64_t{config_.num_inference_steps},
                "Up to 1000 denoising steps. Nonpositive selects the bundle default."},
               {"guidance_scale", K::F64, static_cast<double>(config_.guidance_scale),
                "Classifier-free guidance scale; negative selects the bundle default."},
               {"negative_prompt", K::String, std::string_view{options_.negative_prompt},
                "Negative text for guidance above 1. Omission keeps the saved prompt."},
               {"height", K::I64, int64_t{config_.video_height}, "Fixed output height."},
               {"width", K::I64, int64_t{config_.video_width}, "Fixed output width."},
               {"num_frames", K::I64, int64_t{config_.video_num_frames},
                "Fixed number of output frames."}};
}

LTXVideoPipeline::~LTXVideoPipeline() = default;

bool LTXVideoPipeline::run_t5_encoder(const std::vector<int32_t>& input_ids,
                                      std::vector<float>& text_embeddings, int32_t& real_tokens) {
    if (!text_encoder_ || !text_encoder_->ok())
        return false;

    const int32_t seq_len = config_.text_seq_len;
    const int32_t text_dim = config_.text_encoder_dim;
    real_tokens = static_cast<int32_t>(std::min(input_ids.size(), static_cast<size_t>(seq_len)));

    std::vector<int32_t> padded(static_cast<std::size_t>(seq_len), 0);
    std::copy_n(input_ids.begin(), static_cast<std::size_t>(real_tokens), padded.begin());

    std::vector<float> attention_mask(static_cast<std::size_t>(seq_len), -1e9F);
    for (int32_t i = 0; i < real_tokens; ++i) {
        if (padded[static_cast<std::size_t>(i)] != 0)
            attention_mask[static_cast<std::size_t>(i)] = 0.0F;
    }

    TensorMap inputs;
    inputs["input_ids"] = Tensor{padded.data(), {1, static_cast<int64_t>(seq_len)}, DType::kInt32};
    inputs["attention_mask"] =
        Tensor{attention_mask.data(), {1, static_cast<int64_t>(seq_len)}, DType::kFloat32};

    TensorMap outputs = text_encoder_->forward(inputs);
    auto it = outputs.find("text_embeddings");
    if (it == outputs.end())
        throw std::runtime_error("LTX text encoder output text_embeddings is missing");

    text_embeddings = tensor_to_float_vector(it->second, {1, seq_len, text_dim});
    return true;
}

bool LTXVideoPipeline::encode_prompt(const std::string& prompt, const std::string& negative_prompt,
                                     std::vector<float>& prompt_embeddings, int32_t& prompt_tokens,
                                     std::vector<float>& negative_embeddings,
                                     int32_t& negative_tokens) {
    if (!tokenizer_) {
        std::cerr << "[ltx-video] No tokenizer available\n";
        return false;
    }

    const auto prompt_ids = tokenize_t5(*tokenizer_, prompt, config_.text_seq_len);
    const auto negative_ids = tokenize_t5(*tokenizer_, negative_prompt, config_.text_seq_len);

    if (!run_t5_encoder(prompt_ids, prompt_embeddings, prompt_tokens))
        return false;
    if (!run_t5_encoder(negative_ids, negative_embeddings, negative_tokens))
        return false;

    std::cerr << "[ltx-video] Tokenized prompt=" << prompt_tokens << " negative=" << negative_tokens
              << "\n";
    return true;
}

bool LTXVideoPipeline::run_denoiser(const std::vector<float>& packed_latents,
                                    const std::vector<float>& text_embeddings, int32_t real_tokens,
                                    float timestep, std::vector<float>& output) {
    if (!denoiser_ || !denoiser_->ok())
        return false;

    const int32_t seq = ltx_sequence_length(config_);
    const int32_t channels = config_.z_dim;
    const int32_t text_seq = config_.text_seq_len;
    const int32_t text_dim = config_.text_encoder_dim;

    const DType latent_dtype = require_input_dtype(*denoiser_, "hidden_states");
    const DType text_dtype = require_input_dtype(*denoiser_, "encoder_hidden_states");
    const DType timestep_dtype = require_input_dtype(*denoiser_, "timestep");
    if (text_dtype != latent_dtype || timestep_dtype != DType::kFloat32 ||
        require_input_dtype(*denoiser_, "encoder_attention_mask") != DType::kFloat32)
        throw std::runtime_error("LTX denoiser input dtypes do not match its builder contract");

    std::vector<half_bits_t> latent16;
    std::vector<half_bits_t> text16;
    std::vector<half_bits_t> timestep16;
    std::vector<float> timestep_vec{timestep};

    std::vector<float> encoder_mask(static_cast<std::size_t>(text_seq), 0.0F);
    for (int32_t i = 0; i < std::min(real_tokens, text_seq); ++i)
        encoder_mask[static_cast<std::size_t>(i)] = 1.0F;

    TensorMap inputs;
    inputs["hidden_states"] =
        make_model_tensor(packed_latents, latent16, latent_dtype,
                          {1, static_cast<int64_t>(seq), static_cast<int64_t>(channels)});
    inputs["encoder_hidden_states"] =
        make_model_tensor(text_embeddings, text16, text_dtype,
                          {1, static_cast<int64_t>(text_seq), static_cast<int64_t>(text_dim)});
    inputs["timestep"] = make_model_tensor(timestep_vec, timestep16, timestep_dtype, {1});
    inputs["encoder_attention_mask"] =
        Tensor{encoder_mask.data(), {1, static_cast<int64_t>(text_seq)}, DType::kFloat32};

    TensorMap outputs = denoiser_->forward(inputs);
    auto it = outputs.find("sample");
    if (it == outputs.end())
        throw std::runtime_error("LTX denoiser output sample is missing");

    output = tensor_to_float_vector(it->second, {1, seq, channels});
    return true;
}

bool LTXVideoPipeline::decode_vae(const std::vector<float>& packed_latents,
                                  LTXVideoResult& result) {
    if (!vae_ || !vae_->ok())
        return false;

    std::vector<float> vae_latents;
    unpack_ltx_latents_for_vae(packed_latents, config_, vae_latents);
    denormalize_ltx_latents_for_vae(vae_latents, config_);

    const int32_t frames = latent_frames(config_);
    const int32_t height = latent_height(config_);
    const int32_t width = latent_width(config_);
    const DType latent_dtype = require_input_dtype(*vae_, "latents");
    std::vector<half_bits_t> latent16;

    TensorMap inputs;
    inputs["latents"] =
        make_model_tensor(vae_latents, latent16, latent_dtype,
                          {1, static_cast<int64_t>(config_.z_dim), static_cast<int64_t>(frames),
                           static_cast<int64_t>(height), static_cast<int64_t>(width)});

    TensorMap outputs = vae_->forward(inputs);
    auto it = outputs.find("sample");
    if (it == outputs.end())
        throw std::runtime_error("LTX VAE output sample is missing");

    const auto raw = tensor_to_float_vector(
        it->second, {1, 3, config_.video_num_frames, config_.video_height, config_.video_width});
    vae_output_to_video(raw, config_, result);
    return true;
}

bool LTXVideoPipeline::compute_velocity_for_step(
    const std::vector<float>& latents, const std::vector<float>& prompt_embeddings,
    int32_t prompt_tokens, const std::vector<float>& negative_embeddings, int32_t negative_tokens,
    float timestep, float guidance_scale, std::vector<float>& cond, std::vector<float>& uncond,
    std::vector<float>& velocity) {
    if (!run_denoiser(latents, prompt_embeddings, prompt_tokens, timestep, cond))
        return false;

    if (guidance_scale <= 1.0F) {
        velocity = cond;
        return true;
    }

    if (!run_denoiser(latents, negative_embeddings, negative_tokens, timestep, uncond))
        return false;
    apply_cfg_and_rescale(cond, uncond, guidance_scale, options_.guidance_rescale, velocity);
    return true;
}

bool LTXVideoPipeline::denoise_loop(std::vector<float>& latents,
                                    const std::vector<float>& prompt_embeddings,
                                    int32_t prompt_tokens,
                                    const std::vector<float>& negative_embeddings,
                                    int32_t negative_tokens, int32_t num_steps,
                                    float guidance_scale) {
    diffusion::ltx_video_scheduler::FlowMatchEulerState scheduler;
    scheduler.num_train_timesteps = kTrainingTimesteps;
    scheduler.shift = config_.flow_shift;
    scheduler.use_dynamic_shifting = config_.use_dynamic_shifting;
    scheduler.base_shift = config_.base_shift;
    scheduler.max_shift = config_.max_shift;
    scheduler.base_image_seq_len = config_.base_image_seq_len;
    scheduler.max_image_seq_len = config_.max_image_seq_len;
    scheduler.shift_terminal = config_.shift_terminal;
    scheduler.image_seq_len = ltx_sequence_length(config_);
    scheduler.set_timesteps(num_steps);

    if (scheduler.last_used_dynamic_shifting) {
        std::cerr << "[ltx-video] Dynamic shift mu=" << scheduler.last_dynamic_mu
                  << " terminal=" << config_.shift_terminal << "\n";
    }

    std::vector<float> cond;
    std::vector<float> uncond;
    std::vector<float> velocity;
    std::vector<float> next(latents.size());

    for (int32_t step = 0; step < num_steps; ++step) {
        const float timestep = scheduler.timesteps[static_cast<std::size_t>(step)];
        if (!compute_velocity_for_step(latents, prompt_embeddings, prompt_tokens,
                                       negative_embeddings, negative_tokens, timestep,
                                       guidance_scale, cond, uncond, velocity))
            return false;

        scheduler.step(velocity.data(), latents.data(), next.data(), latents.size(), step);
        latents.swap(next);

        if (should_log_progress(step, num_steps)) {
            std::cerr << "[ltx-video] Step " << (step + 1) << "/" << num_steps << "\n";
        }
    }
    return true;
}

std::vector<internal::TaskInstance> LTXVideoPipeline::task_bindings() {
    std::vector<internal::TaskInstance> bindings;
    bindings.push_back(
        internal::bind<internal::ITextToVideo>(*this, {fields_.data(), fields_.size()}));
    if (config_.video_num_frames == 1)
        bindings.push_back(
            internal::bind<internal::ITextToImage>(*this, {fields_.data(), fields_.size()}));
    return bindings;
}
ImageResult LTXVideoPipeline::run_clip(std::string_view prompt, Span<const float> initial,
                                       internal::ConfigView options) {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, options);
    const auto integer = [&](std::string_view name) {
        const auto v = *internal::config_get<int64_t>(options, fields, name);
        if (v < INT32_MIN || v > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " must fit int32");
        return static_cast<int32_t>(v);
    };
    if (integer("height") != config_.video_height || integer("width") != config_.video_width ||
        integer("num_frames") != config_.video_num_frames)
        throw internal::ConfigError("LTX frame geometry must match the loaded bundle");
    ImageGenerationConfig cfg;
    cfg.seed = integer("seed");
    cfg.num_steps = integer("num_steps");
    const auto guidance = *internal::config_get<double>(options, fields, "guidance_scale");
    if (!std::isfinite(guidance) || guidance > std::numeric_limits<float>::max() ||
        cfg.num_steps > kTrainingTimesteps)
        throw internal::ConfigError("LTX requires finite guidance and at most 1000 steps");
    cfg.guidance_scale = guidance < 0 ? -1.0F : static_cast<float>(guidance);
    if (guidance > 0 && cfg.guidance_scale == 0)
        throw internal::ConfigError("LTX guidance is below float32 range");
    // The Unigram tokenizer scores a complete word before truncating to the T5 profile.
    const auto negative =
        *internal::config_get<std::string_view>(options, fields, "negative_prompt");
    if (prompt.size() > kMaxPromptBytes || (!prompt.empty() && !prompt.data()) ||
        negative.size() > kMaxPromptBytes || (!negative.empty() && !negative.data()))
        throw std::invalid_argument("LTX prompts require at most 1 MiB of UTF-8 storage each");
    const auto scale = cfg.guidance_scale >= 0.0F ? cfg.guidance_scale : config_.guidance_scale;
    cfg.negative_prompt = scale > 1.0F ? std::string(negative) : options_.negative_prompt;
    const auto count = static_cast<size_t>(ltx_sequence_length(config_)) * config_.z_dim;
    if (!initial.empty() &&
        (initial.size() != count || !initial.data() ||
         reinterpret_cast<std::uintptr_t>(initial.data()) % alignof(float) ||
         !std::all_of(initial.begin(), initial.end(), [](float x) { return std::isfinite(x); })))
        throw std::invalid_argument("LTX replay requires the exact finite packed latent tensor");
    return generate_clip(std::string(prompt), cfg, initial, cfg.negative_prompt);
}
internal::VideoResult LTXVideoPipeline::run(const internal::TextToVideoRequest& req,
                                            internal::ConfigView options) {
    auto start = std::chrono::steady_clock::now();
    auto frames = run_clip(req.prompt, req.initial_latents, options);
    if (frames.pixels.empty())
        throw std::runtime_error("LTX failed to generate the clip");
    std::vector<double> timestamps(frames.num_frames);
    for (int32_t f = 0; f < frames.num_frames; ++f)
        timestamps[f] = static_cast<double>(f) / options_.frame_rate;
    const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return {std::move(frames), std::move(timestamps), 0, 0, elapsed};
}
ImageResult LTXVideoPipeline::run(const internal::TextToImageRequest& req,
                                  internal::ConfigView options) {
    if (config_.video_num_frames != 1)
        throw std::invalid_argument("image generation requires a one-frame LTX bundle");
    auto image = run_clip(req.prompt, req.initial_latents, options);
    if (image.pixels.empty())
        throw std::runtime_error("LTX failed to generate the image");
    return image;
}
ImageResult LTXVideoPipeline::generate_image(const std::string& prompt,
                                             const ImageGenerationConfig& cfg) {
    return generate_clip(prompt, cfg, {cfg.initial_latents.data(), cfg.initial_latents.size()},
                         options_.negative_prompt);
}
ImageResult LTXVideoPipeline::generate_clip(const std::string& prompt,
                                            const ImageGenerationConfig& cfg,
                                            Span<const float> initial,
                                            const std::string& negative_prompt) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const int32_t num_steps = (cfg.num_steps > 0) ? cfg.num_steps : config_.num_inference_steps;
    if (num_steps > kTrainingTimesteps)
        throw internal::ConfigError("LTX supports at most 1000 denoising steps");
    const float guidance_scale =
        (cfg.guidance_scale >= 0.0F) ? cfg.guidance_scale : config_.guidance_scale;
    const int32_t seed = (cfg.seed >= 0) ? cfg.seed : 0;

    const int32_t seq = ltx_sequence_length(config_);
    const auto latent_count =
        static_cast<std::size_t>(seq) * static_cast<std::size_t>(config_.z_dim);

    std::cerr << "[ltx-video] Generating " << config_.video_num_frames << " frames at "
              << config_.video_width << "x" << config_.video_height << " (steps=" << num_steps
              << ", guidance=" << guidance_scale << ")\n";

    std::vector<float> prompt_embeddings;
    std::vector<float> negative_embeddings;
    int32_t prompt_tokens = 0;
    int32_t negative_tokens = 0;
    if (!encode_prompt(prompt, negative_prompt, prompt_embeddings, prompt_tokens,
                       negative_embeddings, negative_tokens)) {
        return {};
    }

    std::vector<float> latents;
    if (!initial.empty()) {
        if (initial.size() != latent_count) {
            std::cerr << "[ltx-video] Initial latents size mismatch: got " << initial.size()
                      << ", expected " << latent_count << "\n";
            return {};
        }
        latents.assign(initial.begin(), initial.end());
    } else {
        latents = make_initial_packed_latents(latent_count, seed);
    }
    if (!denoise_loop(latents, prompt_embeddings, prompt_tokens, negative_embeddings,
                      negative_tokens, num_steps, guidance_scale)) {
        std::cerr << "[ltx-video] Denoising failed\n";
        return {};
    }

    LTXVideoResult video;
    if (!decode_vae(latents, video)) {
        std::cerr << "[ltx-video] VAE decode failed\n";
        return {};
    }

    std::cerr << "[ltx-video] Video generation complete\n";
    return video_to_image_result(std::move(video));
}

} // namespace trtmc

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/pipeline.h"

#include "families/moss_image/runtime/sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::moss_image {
namespace {

constexpr int64_t kImageSize = 1024;
constexpr int64_t kLatentSize = 64;
constexpr int64_t kLatentChannels = 128;
constexpr int64_t kImageTokens = kLatentSize * kLatentSize;
constexpr std::size_t kLatentCount =
    static_cast<std::size_t>(kLatentChannels * kLatentSize * kLatentSize);
constexpr int64_t kTextWidth = 4096;
constexpr int64_t kMaxTextLength = 512;
constexpr int64_t kTextChunkSize = 64;
constexpr int64_t kTextRotaryHalf = 32;
constexpr int64_t kTextLinearLayers = 24;
constexpr int64_t kTextFullLayers = 8;
constexpr int64_t kConvChannels = 8192;
constexpr int64_t kConvKernel = 4;
constexpr std::size_t kConvElements = static_cast<std::size_t>(kConvChannels * kConvKernel);
constexpr int64_t kSsmHeads = 32;
constexpr int64_t kSsmHeadDim = 128;
constexpr std::size_t kSsmElements =
    static_cast<std::size_t>(kSsmHeads * kSsmHeadDim * kSsmHeadDim);
constexpr int64_t kKvWidth = 1024;
constexpr int64_t kFreqDim = 256;
constexpr int64_t kDitHeadDim = 128;
constexpr std::size_t kMaxPromptBytes = 65536;
constexpr float kMaskValue = -1.0e9F;
constexpr auto kFloat = DType::kFloat32;
constexpr auto kInt = DType::kInt32;

constexpr std::array kFields{
    internal::ConfigField{"negative_prompt", internal::ConfigKind::String, std::string_view{},
                          "Negative prompt for classifier-free guidance"},
    internal::ConfigField{"num_steps", internal::ConfigKind::I64, int64_t{50},
                          "FlowMatch Euler steps"},
    internal::ConfigField{"guidance_scale", internal::ConfigKind::F64, 3.0,
                          "Classifier-free guidance scale"},
    internal::ConfigField{"seed", internal::ConfigKind::I64, int64_t{0}, "Noise seed"},
    internal::ConfigField{"height", internal::ConfigKind::I64, kImageSize, "Image height"},
    internal::ConfigField{"width", internal::ConfigKind::I64, kImageSize, "Image width"},
};

void require_tensor(const ITrtModule& module, const std::string& name,
                    const std::vector<int64_t>& shape, DType type, bool input) {
    const bool exists = input ? module.has_input(name) : module.has_output(name);
    if (!exists || module.tensor_dtype(name) != type)
        throw std::invalid_argument("MOSS-Image engine tensor mismatch: " + name);
    const auto actual = module.tensor_shape(name);
    if (actual.size() != shape.size())
        throw std::invalid_argument("MOSS-Image engine tensor rank mismatch: " + name);
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] >= 0) {
            if (actual[i] != shape[i])
                throw std::invalid_argument("MOSS-Image engine tensor shape mismatch: " + name);
        } else if (actual[i] != -1 && actual[i] <= 0) {
            throw std::invalid_argument("MOSS-Image engine tensor dynamic dim invalid: " + name);
        }
    }
}

void require_io_counts(const ITrtModule& module, std::size_t expected_inputs,
                       std::size_t expected_outputs, const char* plan_name) {
    if (module.input_info().size() != expected_inputs)
        throw std::invalid_argument(std::string("MOSS-Image engine has unexpected inputs: ") +
                                    plan_name);
    if (module.output_info().size() != expected_outputs)
        throw std::invalid_argument(std::string("MOSS-Image engine has unexpected outputs: ") +
                                    plan_name);
}

void require_profile_range(const ITrtModule& module, const std::string& name,
                           const std::vector<int64_t>& max_allowed_min,
                           const std::vector<int64_t>& min_required_max) {
    if (module.optimization_profile_count() < 1)
        throw std::invalid_argument("MOSS-Image engine missing optimization profile: " + name);
    const auto min_shape = module.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
    const auto max_shape = module.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
    if (min_shape.size() != max_allowed_min.size() || max_shape.size() != min_required_max.size())
        throw std::invalid_argument("MOSS-Image engine profile rank mismatch: " + name);
    for (std::size_t i = 0; i < min_shape.size(); ++i) {
        if (min_shape[i] > max_allowed_min[i])
            throw std::invalid_argument("MOSS-Image engine profile min too large: " + name);
        if (max_shape[i] < min_required_max[i])
            throw std::invalid_argument("MOSS-Image engine profile max too small: " + name);
    }
}

const float* require_output_float(const TensorMap& outputs, const std::string& name,
                                  const std::vector<int64_t>& expected_shape,
                                  std::size_t expected_count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != kFloat ||
        found->second.shape != expected_shape || found->second.numel() != expected_count ||
        found->second.data == nullptr)
        throw std::runtime_error("MOSS-Image engine did not return " + name);
    const auto* data = static_cast<const float*>(found->second.data);
    if (std::any_of(data, data + expected_count, [](float v) { return !std::isfinite(v); }))
        throw std::runtime_error("MOSS-Image engine returned nonfinite " + name);
    return data;
}

std::vector<float> extract_float(const TensorMap& outputs, const std::string& name,
                                 const std::vector<int64_t>& expected_shape, std::size_t count) {
    const auto* data = require_output_float(outputs, name, expected_shape, count);
    return std::vector<float>(data, data + count);
}

void copy_float_into(const TensorMap& outputs, const std::string& name,
                     const std::vector<int64_t>& expected_shape, std::vector<float>& dst,
                     std::size_t count) {
    const auto* data = require_output_float(outputs, name, expected_shape, count);
    dst.assign(data, data + count);
}

void append_float(const TensorMap& outputs, const std::string& name,
                  const std::vector<int64_t>& expected_shape, std::vector<float>& dst,
                  std::size_t count) {
    const auto* data = require_output_float(outputs, name, expected_shape, count);
    dst.insert(dst.end(), data, data + count);
}

// Reproducible Box-Muller pairs from MT19937 integers, independent of std::normal_distribution.
std::vector<float> sample_noise(std::mt19937& rng) {
    std::vector<float> result(kLatentCount);
    constexpr double scale = 1.0 / 4294967296.0;
    constexpr double kTwoPi = 6.28318530717958647693;
    for (std::size_t i = 0; i < result.size(); i += 2) {
        const double u = (rng() + 0.5) * scale;
        const double v = (rng() + 0.5) * scale;
        const double radius = std::sqrt(-2.0 * std::log(u));
        const double angle = kTwoPi * v;
        result[i] = static_cast<float>(radius * std::cos(angle));
        result[i + 1] = static_cast<float>(radius * std::sin(angle));
    }
    return result;
}

} // namespace

Pipeline::Pipeline(const ModuleLoader& load, Qwen3BpeTokenizer tokenizer)
    : tokenizer_(std::move(tokenizer)), encoder_(load("text_encoder.plan")),
      transformer_(load("transformer.plan")), vae_(load("vae.plan")) {
    require_tensor(*encoder_, "input_ids", {-1}, kInt, true);
    require_tensor(*encoder_, "cos_half", {-1, kTextRotaryHalf}, kFloat, true);
    require_tensor(*encoder_, "sin_half", {-1, kTextRotaryHalf}, kFloat, true);
    require_tensor(*encoder_, "attention_mask", {-1, -1}, kFloat, true);
    require_tensor(*encoder_, "hidden_states", {-1, kTextWidth}, kFloat, false);
    require_profile_range(*encoder_, "input_ids", {1}, {kTextChunkSize});
    require_profile_range(*encoder_, "cos_half", {1, kTextRotaryHalf},
                          {kTextChunkSize, kTextRotaryHalf});
    require_profile_range(*encoder_, "sin_half", {1, kTextRotaryHalf},
                          {kTextChunkSize, kTextRotaryHalf});
    require_profile_range(*encoder_, "attention_mask", {1, 2},
                          {kTextChunkSize, kMaxTextLength + kTextChunkSize});

    for (int64_t j = 0; j < kTextLinearLayers; ++j) {
        const std::string idx = std::to_string(j);
        require_tensor(*encoder_, "conv_state_" + idx, {kConvChannels, kConvKernel}, kFloat, true);
        require_tensor(*encoder_, "ssm_state_" + idx, {kSsmHeads, kSsmHeadDim, kSsmHeadDim}, kFloat,
                       true);
        require_tensor(*encoder_, "present_conv_" + idx, {kConvChannels, kConvKernel}, kFloat,
                       false);
        require_tensor(*encoder_, "present_ssm_" + idx, {kSsmHeads, kSsmHeadDim, kSsmHeadDim},
                       kFloat, false);
    }
    for (int64_t k = 0; k < kTextFullLayers; ++k) {
        const std::string idx = std::to_string(k);
        require_tensor(*encoder_, "cache_k_" + idx, {-1, kKvWidth}, kFloat, true);
        require_tensor(*encoder_, "cache_v_" + idx, {-1, kKvWidth}, kFloat, true);
        require_profile_range(*encoder_, "cache_k_" + idx, {1, kKvWidth},
                              {kMaxTextLength, kKvWidth});
        require_profile_range(*encoder_, "cache_v_" + idx, {1, kKvWidth},
                              {kMaxTextLength, kKvWidth});
        require_tensor(*encoder_, "present_k_" + idx, {-1, kKvWidth}, kFloat, false);
        require_tensor(*encoder_, "present_v_" + idx, {-1, kKvWidth}, kFloat, false);
    }
    require_io_counts(*encoder_,
                      static_cast<std::size_t>(4 + 2 * kTextLinearLayers + 2 * kTextFullLayers),
                      static_cast<std::size_t>(1 + 2 * kTextLinearLayers + 2 * kTextFullLayers),
                      "text_encoder.plan");

    require_tensor(*transformer_, "latents", {1, kLatentChannels, kLatentSize, kLatentSize}, kFloat,
                   true);
    require_tensor(*transformer_, "text_embeddings", {1, -1, kTextWidth}, kFloat, true);
    require_tensor(*transformer_, "time_sinusoid", {1, kFreqDim}, kFloat, true);
    require_tensor(*transformer_, "rope", {1, -1, kDitHeadDim}, kFloat, true);
    require_tensor(*transformer_, "skip_layer_22", {1}, kInt, true);
    require_tensor(*transformer_, "velocity", {1, kLatentChannels, kLatentSize, kLatentSize},
                   kFloat, false);
    require_profile_range(*transformer_, "text_embeddings", {1, 1, kTextWidth},
                          {1, kMaxTextLength, kTextWidth});
    require_profile_range(*transformer_, "rope", {1, kImageTokens + 1, kDitHeadDim},
                          {1, kImageTokens + kMaxTextLength, kDitHeadDim});
    require_io_counts(*transformer_, 5, 1, "transformer.plan");

    require_tensor(*vae_, "latents", {1, kLatentChannels, kLatentSize, kLatentSize}, kFloat, true);
    require_tensor(*vae_, "image", {1, 3, kImageSize, kImageSize}, kFloat, false);
    require_io_counts(*vae_, 1, 1, "vae.plan");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {kFields.data(), kFields.size()})};
}

Pipeline::Encoded Pipeline::encode(std::string_view prompt) {
    const auto ids =
        tokenizer_.encode_chat_prompt(prompt, static_cast<std::size_t>(kMaxTextLength));
    if (ids.empty())
        throw std::runtime_error("MOSS-Image chat prompt produced zero tokens");
    const auto total = static_cast<int64_t>(ids.size());

    std::vector<std::vector<float>> conv_state(static_cast<std::size_t>(kTextLinearLayers),
                                               std::vector<float>(kConvElements, 0.0F));
    std::vector<std::vector<float>> ssm_state(static_cast<std::size_t>(kTextLinearLayers),
                                              std::vector<float>(kSsmElements, 0.0F));
    std::vector<std::vector<float>> cache_k(static_cast<std::size_t>(kTextFullLayers));
    std::vector<std::vector<float>> cache_v(static_cast<std::size_t>(kTextFullLayers));
    for (int64_t k = 0; k < kTextFullLayers; ++k) {
        cache_k[static_cast<std::size_t>(k)].reserve(static_cast<std::size_t>(total * kKvWidth));
        cache_v[static_cast<std::size_t>(k)].reserve(static_cast<std::size_t>(total * kKvWidth));
    }
    std::vector<float> dummy_kv(static_cast<std::size_t>(kKvWidth), 0.0F);
    std::vector<float> cos_half;
    std::vector<float> sin_half;
    std::vector<float> mask;

    Encoded result;
    result.length = total;
    result.embeddings.reserve(static_cast<std::size_t>(total * kTextWidth));

    for (int64_t offset = 0; offset < total; offset += kTextChunkSize) {
        const int64_t chunk = std::min<int64_t>(kTextChunkSize, total - offset);
        const bool past_is_dummy = (offset == 0);
        const int64_t past_len = past_is_dummy ? 1 : offset;
        const int64_t kv_total = past_len + chunk;

        build_text_rope(offset, chunk, cos_half, sin_half);
        mask.assign(static_cast<std::size_t>(chunk * kv_total), 0.0F);
        for (int64_t row = 0; row < chunk; ++row) {
            float* dst = mask.data() + static_cast<std::size_t>(row * kv_total);
            if (past_is_dummy)
                dst[0] = kMaskValue;
            for (int64_t col = row + 1; col < chunk; ++col)
                dst[static_cast<std::size_t>(past_len + col)] = kMaskValue;
        }

        std::vector<int32_t> chunk_ids(ids.begin() + offset, ids.begin() + offset + chunk);
        TensorMap inputs;
        inputs.emplace("input_ids", Tensor{chunk_ids.data(), {chunk}, kInt});
        inputs.emplace("cos_half", Tensor{cos_half.data(), {chunk, kTextRotaryHalf}, kFloat});
        inputs.emplace("sin_half", Tensor{sin_half.data(), {chunk, kTextRotaryHalf}, kFloat});
        inputs.emplace("attention_mask", Tensor{mask.data(), {chunk, kv_total}, kFloat});

        for (int64_t j = 0; j < kTextLinearLayers; ++j) {
            const std::string idx = std::to_string(j);
            const auto u = static_cast<std::size_t>(j);
            inputs.emplace("conv_state_" + idx,
                           Tensor{conv_state[u].data(), {kConvChannels, kConvKernel}, kFloat});
            inputs.emplace(
                "ssm_state_" + idx,
                Tensor{ssm_state[u].data(), {kSsmHeads, kSsmHeadDim, kSsmHeadDim}, kFloat});
        }
        for (int64_t k = 0; k < kTextFullLayers; ++k) {
            const std::string idx = std::to_string(k);
            const auto u = static_cast<std::size_t>(k);
            float* ck_ptr = past_is_dummy ? dummy_kv.data() : cache_k[u].data();
            float* cv_ptr = past_is_dummy ? dummy_kv.data() : cache_v[u].data();
            inputs.emplace("cache_k_" + idx, Tensor{ck_ptr, {past_len, kKvWidth}, kFloat});
            inputs.emplace("cache_v_" + idx, Tensor{cv_ptr, {past_len, kKvWidth}, kFloat});
        }

        const TensorMap outputs = encoder_->forward(inputs);
        append_float(outputs, "hidden_states", {chunk, kTextWidth}, result.embeddings,
                     static_cast<std::size_t>(chunk * kTextWidth));

        if (offset + chunk < total) {
            for (int64_t j = 0; j < kTextLinearLayers; ++j) {
                const std::string idx = std::to_string(j);
                const auto u = static_cast<std::size_t>(j);
                copy_float_into(outputs, "present_conv_" + idx, {kConvChannels, kConvKernel},
                                conv_state[u], kConvElements);
                copy_float_into(outputs, "present_ssm_" + idx,
                                {kSsmHeads, kSsmHeadDim, kSsmHeadDim}, ssm_state[u], kSsmElements);
            }
            for (int64_t k = 0; k < kTextFullLayers; ++k) {
                const std::string idx = std::to_string(k);
                const auto u = static_cast<std::size_t>(k);
                append_float(outputs, "present_k_" + idx, {chunk, kKvWidth}, cache_k[u],
                             static_cast<std::size_t>(chunk * kKvWidth));
                append_float(outputs, "present_v_" + idx, {chunk, kKvWidth}, cache_v[u],
                             static_cast<std::size_t>(chunk * kKvWidth));
            }
        }
    }
    return result;
}

std::vector<float> Pipeline::denoise(std::vector<float>& latents, Encoded& text,
                                     std::vector<float>& rope, std::vector<float>& sinusoid,
                                     bool skip_layer_22) {
    int32_t skip_flag = skip_layer_22 ? 1 : 0;
    const TensorMap outputs = transformer_->forward({
        {"latents", {latents.data(), {1, kLatentChannels, kLatentSize, kLatentSize}, kFloat}},
        {"text_embeddings", {text.embeddings.data(), {1, text.length, kTextWidth}, kFloat}},
        {"time_sinusoid", {sinusoid.data(), {1, kFreqDim}, kFloat}},
        {"rope", {rope.data(), {1, kImageTokens + text.length, kDitHeadDim}, kFloat}},
        {"skip_layer_22", {&skip_flag, {1}, kInt}},
    });
    return extract_float(outputs, "velocity", {1, kLatentChannels, kLatentSize, kLatentSize},
                         kLatentCount);
}

internal::ImageResult Pipeline::decode(std::vector<float>& latents) {
    constexpr auto pixels = static_cast<std::size_t>(kImageSize * kImageSize);
    const TensorMap outputs = vae_->forward({
        {"latents", {latents.data(), {1, kLatentChannels, kLatentSize, kLatentSize}, kFloat}},
    });
    const auto image = extract_float(outputs, "image", {1, 3, kImageSize, kImageSize}, 3 * pixels);
    internal::ImageResult result;
    result.height = kImageSize;
    result.width = kImageSize;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels.resize(3 * pixels);
    for (std::size_t p = 0; p < pixels; ++p) {
        for (std::size_t c = 0; c < 3; ++c) {
            const float value = std::clamp(image[c * pixels + p] * 0.5F + 0.5F, 0.0F, 1.0F);
            result.pixels[p * 3 + c] = value;
        }
    }
    return result;
}

internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    const Span<const internal::ConfigField> fields{kFields.data(), kFields.size()};
    internal::validate_config(fields, config);
    const auto steps = *internal::config_get<int64_t>(config, fields, "num_steps");
    const auto scale = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto seed = *internal::config_get<int64_t>(config, fields, "seed");
    if (steps < 1 || steps > 1000 || !std::isfinite(scale) || scale < 0.0 || scale > 100.0 ||
        seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Invalid MOSS-Image step count, guidance scale or noise seed");
    if (*internal::config_get<int64_t>(config, fields, "height") != kImageSize ||
        *internal::config_get<int64_t>(config, fields, "width") != kImageSize)
        throw std::invalid_argument("MOSS-Image is built for 1024x1024 images");
    const auto negative_text =
        *internal::config_get<std::string_view>(config, fields, "negative_prompt");
    const bool do_cfg = (scale != 1.0);
    if (request.prompt.size() > kMaxPromptBytes ||
        (do_cfg && negative_text.size() > kMaxPromptBytes))
        throw std::invalid_argument("MOSS-Image prompts must be at most 64 KiB");

    std::mt19937 initial_rng(static_cast<std::uint32_t>(seed));
    std::vector<float> latents;
    if (request.initial_latents.empty()) {
        latents = sample_noise(initial_rng);
    } else {
        if (request.initial_latents.size() != kLatentCount ||
            std::any_of(request.initial_latents.begin(), request.initial_latents.end(),
                        [](float value) { return !std::isfinite(value); }))
            throw std::invalid_argument(
                "MOSS-Image replay requires 128x64x64 finite float32 latents");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto positive = encode(request.prompt);
    auto pos_rope = build_dit_rope(kLatentSize, kLatentSize, positive.length);

    Encoded negative;
    std::vector<float> neg_rope;
    if (do_cfg) {
        negative = encode(negative_text);
        neg_rope = build_dit_rope(kLatentSize, kLatentSize, negative.length);
    }

    const auto sigmas = sigma_schedule(steps);
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        const float timestep = sigmas[step] * 1000.0F;
        auto sinusoid = time_sinusoid(timestep);
        auto velocity = denoise(latents, positive, pos_rope, sinusoid, /*skip_layer_22=*/false);
        if (do_cfg) {
            const auto baseline =
                denoise(latents, negative, neg_rope, sinusoid, /*skip_layer_22=*/true);
            for (std::size_t i = 0; i < latents.size(); ++i)
                velocity[i] = guided_velocity(velocity[i], baseline[i], static_cast<float>(scale));
        }
        for (std::size_t i = 0; i < latents.size(); ++i)
            latents[i] = next_latent(latents[i], velocity[i], sigmas[step], sigmas[step + 1]);
    }
    return decode(latents);
}

} // namespace trtmc::moss_image

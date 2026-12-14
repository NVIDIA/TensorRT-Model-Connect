/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omnigen/runtime/pipeline.h"

#include "families/omnigen/runtime/sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::omnigen {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
using internal::ConfigValue;
using Shape = std::vector<std::int64_t>;

constexpr std::string_view kNegative =
    "low quality, jpeg artifacts, ugly, duplicate, morbid, mutilated, extra fingers, "
    "mutated hands, poorly drawn hands, poorly drawn face, mutation, deformed, blurry, "
    "dehydrated, bad anatomy, bad proportions, extra limbs, cloned face, disfigured, "
    "gross proportions, malformed limbs, missing arms, missing legs, extra arms, extra legs, "
    "fused fingers, too many fingers.";

constexpr std::array<ConfigField, 5> kFields{{
    {"negative_prompt", ConfigKind::String, ConfigValue{kNegative}, "Unconditional instruction"},
    {"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{50}},
     "Number of Euler denoising steps"},
    {"guidance_scale", ConfigKind::F64, ConfigValue{2.5}, "Text guidance scale"},
    {"image_guidance_scale", ConfigKind::F64, ConfigValue{1.6}, "Image guidance scale"},
    {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}},
     "VAE posterior and initial latent seed"},
}};

int side(const nlohmann::json& value) {
    if (!value.is_number_unsigned())
        throw std::invalid_argument("OmniGen side must be an unsigned integer");
    const auto dim = value.get<std::uint64_t>();
    if (dim < 256 || dim > 1024 || dim % 16)
        throw std::invalid_argument("OmniGen sides must be in [256, 1024] and divisible by 16");
    return static_cast<int>(dim);
}

void check(const ITrtModule& module, const char* name, const Shape& shape,
           DType dtype = DType::kFloat32, bool output = false) {
    if (!(output ? module.has_output(name) : module.has_input(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::invalid_argument(std::string("OmniGen engine has an incompatible tensor: ") +
                                    name);
}

std::vector<float> run_engine(ITrtModule& module, const TensorMap& input, const char* name) {
    const auto results = module.forward(input);
    const auto it = results.find(name);
    if (it == results.end() || it->second.dtype != DType::kFloat32 || it->second.data == nullptr ||
        it->second.shape != module.tensor_shape(name))
        throw std::runtime_error(std::string("OmniGen engine returned an invalid tensor: ") + name);
    const auto* data = static_cast<const float*>(it->second.data);
    const auto count = it->second.numel();
    if (!std::all_of(data, data + count, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("OmniGen engine returned nonfinite values: ") + name);
    return {data, data + count};
}

std::vector<float> posterior(const std::vector<float>& moments, std::uint32_t seed) {
    const auto count = moments.size() / 2;
    auto output = gaussian_noise(count, seed);
    for (std::size_t i = 0; i < count; ++i) {
        const float sigma = std::exp(0.5F * std::clamp(moments[i + count], -30.0F, 20.0F));
        const float delta = output[i] * sigma;
        output[i] = kVaeScale * (moments[i] + delta);
        if (!std::isfinite(output[i]))
            throw std::runtime_error("OmniGen source posterior is nonfinite");
    }
    return output;
}

} // namespace

Pipeline::Pipeline(const ModuleLoader& load, std::string_view config, std::string_view tokenizer)
    : tokenizer_(tokenizer) {
    const auto doc = nlohmann::json::parse(config);
    height_ = side(doc.at("height"));
    width_ = side(doc.at("width"));
    image_tokens_ = (height_ / 16) * (width_ / 16);
    prefix_ = image_tokens_ + kTextTokens;
    sequence_ = prefix_ + 1 + image_tokens_;
    const auto& factors = doc.at("rope");
    if (!factors.is_array() || factors.size() != rope_.size())
        throw std::invalid_argument("OmniGen needs short and long RoPE factors");
    for (std::size_t i = 0; i < rope_.size(); ++i) {
        if (!factors[i].is_array() || factors[i].size() != rope_[i].size())
            throw std::invalid_argument("OmniGen has invalid RoPE factor count");
        for (std::size_t j = 0; j < rope_[i].size(); ++j) {
            const auto& item = factors[i][j];
            if (!item.is_number())
                throw std::invalid_argument("OmniGen RoPE factors must be numeric");
            const double value = item.get<double>();
            if (!std::isfinite(value) || value < 0.1 || value > 1000.0)
                throw std::invalid_argument("OmniGen RoPE factor is out of range");
            rope_[i][j] = static_cast<float>(value);
        }
    }
    const Shape latent{1, 4, height_ / 8, width_ / 8};
    const Shape pixels{1, 3, height_, width_};
    encoder_ = load("encoder.plan");
    check(*encoder_, "pixels", pixels);
    check(*encoder_, "moments", {1, 8, height_ / 8, width_ / 8}, DType::kFloat32, true);
    decoder_ = load("decoder.plan");
    check(*decoder_, "latent", latent);
    check(*decoder_, "image", pixels, DType::kFloat32, true);
    denoiser_ = load("denoiser.plan");
    check(*denoiser_, "latent", latent);
    check(*denoiser_, "source", latent);
    check(*denoiser_, "token_ids", {1, prefix_}, DType::kInt32);
    check(*denoiser_, "image_slots", {1, prefix_}, DType::kInt32);
    check(*denoiser_, "cosine", {1, 1, sequence_, kHeadDim});
    check(*denoiser_, "sine", {1, 1, sequence_, kHeadDim});
    check(*denoiser_, "attention_mask", {1, 1, sequence_, sequence_});
    check(*denoiser_, "timestep_embedding", {1, 1, 256});
    check(*denoiser_, "velocity", latent, DType::kFloat32, true);
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {
        internal::bind<internal::IImagesTextToImageEdit>(*this, {kFields.data(), kFields.size()})};
}

std::vector<float> Pipeline::preprocess(const internal::ImageView& image) const {
    const auto plane = static_cast<std::size_t>(height_) * width_;
    const auto count = 3 * plane;
    if (image.data == nullptr || image.channels != 3 ||
        image.height != static_cast<unsigned>(height_) ||
        image.width != static_cast<unsigned>(width_))
        throw std::invalid_argument(
            "OmniGen requires one RGB image exactly matching the build profile");
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    if ((!bytes && image.format != internal::ImageFormat::Float32) ||
        image.byte_size != count * (bytes ? 1 : sizeof(float)))
        throw std::invalid_argument("OmniGen needs contiguous UInt8 or Float32 RGB pixels");
    std::vector<float> output(count);
    for (std::size_t i = 0; i < plane; ++i)
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto k = 3 * i + channel;
            float pixel;
            if (bytes) {
                pixel = static_cast<const std::uint8_t*>(image.data)[k] / 255.0F;
            } else {
                std::memcpy(&pixel,
                            static_cast<const unsigned char*>(image.data) + k * sizeof(float),
                            sizeof(float));
                if (!std::isfinite(pixel) || pixel < 0.0F || pixel > 1.0F)
                    throw std::invalid_argument(
                        "OmniGen Float32 RGB input needs finite values in [0, 1]");
            }
            output[channel * plane + i] = (pixel - 0.5F) * 2.0F;
        }
    return output;
}

std::vector<float> Pipeline::denoise(std::vector<float>& latent, std::vector<float>& source,
                                     Condition& cond, std::vector<float>& cosine,
                                     std::vector<float>& sine, std::array<float, 256>& time) {
    const Shape shape{1, 4, height_ / 8, width_ / 8};
    return run_engine(
        *denoiser_,
        {
            {"latent", {latent.data(), shape, DType::kFloat32}},
            {"source", {source.data(), shape, DType::kFloat32}},
            {"token_ids", {cond.ids.data(), {1, prefix_}, DType::kInt32}},
            {"image_slots", {cond.slots.data(), {1, prefix_}, DType::kInt32}},
            {"cosine", {cosine.data(), {1, 1, sequence_, kHeadDim}, DType::kFloat32}},
            {"sine", {sine.data(), {1, 1, sequence_, kHeadDim}, DType::kFloat32}},
            {"attention_mask", {cond.mask.data(), {1, 1, sequence_, sequence_}, DType::kFloat32}},
            {"timestep_embedding", {time.data(), {1, 1, 256}, DType::kFloat32}},
        },
        "velocity");
}

std::vector<float> Pipeline::decode(std::vector<float>& latent) {
    for (auto& value : latent) {
        value /= kVaeScale;
        if (!std::isfinite(value))
            throw std::runtime_error("OmniGen decoder latent overflow");
    }
    const auto chw = run_engine(
        *decoder_, {{"latent", {latent.data(), {1, 4, height_ / 8, width_ / 8}, DType::kFloat32}}},
        "image");
    const auto plane = static_cast<std::size_t>(height_) * width_;
    std::vector<float> hwc(chw.size());
    for (std::size_t pixel = 0; pixel < plane; ++pixel)
        for (std::size_t channel = 0; channel < 3; ++channel)
            hwc[3 * pixel + channel] =
                std::clamp(chw[channel * plane + pixel] * 0.5F + 0.5F, 0.0F, 1.0F);
    return hwc;
}

internal::ImageResult Pipeline::run(const internal::ImagesTextToImageEditRequest& request,
                                    internal::ConfigView config) {
    std::lock_guard<std::mutex> lock(mutex_);
    const Span<const ConfigField> fields{kFields.data(), kFields.size()};
    internal::validate_config(fields, config);
    if (request.images.size() != 1)
        throw std::invalid_argument("OmniGen requires exactly one source image");
    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    const auto text_scale = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto img_scale = *internal::config_get<double>(config, fields, "image_guidance_scale");
    const auto seed_value = *internal::config_get<std::int64_t>(config, fields, "seed");
    if (steps < 1 || steps > 1000 || !std::isfinite(text_scale) || !std::isfinite(img_scale) ||
        text_scale < 0 || text_scale > 30 || img_scale < 0 || img_scale > 30 || seed_value < 0 ||
        seed_value > std::numeric_limits<std::uint32_t>::max())
        throw internal::ConfigError(
            "OmniGen needs 1–1000 steps, finite guidance in [0, 30], and a uint32 seed");
    const auto seed = static_cast<std::uint32_t>(seed_value);
    const auto count = static_cast<std::size_t>(4) * (height_ / 8) * (width_ / 8);
    std::vector<float> latent;
    if (request.initial_latents.empty()) {
        latent = gaussian_noise(count, seed);
    } else {
        if (request.initial_latents.size() != count)
            throw std::invalid_argument(
                "OmniGen initial latents need contiguous [1,4,H/8,W/8] values");
        for (float value : request.initial_latents)
            if (!std::isfinite(round_bf16(value)))
                throw std::invalid_argument(
                    "OmniGen initial latents need finite BF16-range values");
        latent.assign(request.initial_latents.begin(), request.initial_latents.end());
    }

    auto pixels = preprocess(request.images[0]);

    const auto negative =
        *internal::config_get<std::string_view>(config, fields, "negative_prompt");
    if (negative.size() > 2048)
        throw std::invalid_argument("OmniGen negative prompt exceeds 2048 bytes");
    std::array<Prompt, 3> prompts{
        tokenize(tokenizer_, image_instruction(request.prompt), image_tokens_),
        tokenize(tokenizer_, negative, 0),
        tokenize(tokenizer_, kImageTag, image_tokens_),
    };
    const int positive_length = static_cast<int>(prompts[0].ids.size());
    const auto max_prompt =
        std::max({prompts[0].ids.size(), prompts[1].ids.size(), prompts[2].ids.size()});
    // The reference computes frequencies for the full guidance batch and
    // broadcasts the positive row's coefficients to all guidance rows.
    auto [cosine, sine] = rotary(prefix_ - positive_length, sequence_,
                                 static_cast<int>(max_prompt) + 1 + image_tokens_, rope_);
    std::array<Condition, 3> branches;
    for (std::size_t i = 0; i < branches.size(); ++i)
        branches[i] = condition(std::move(prompts[i]), image_tokens_);

    const auto moments = run_engine(
        *encoder_, {{"pixels", {pixels.data(), {1, 3, height_, width_}, DType::kFloat32}}},
        "moments");
    auto positive_source = posterior(moments, seed ^ kSourceSeed);
    auto image_source = posterior(moments, seed ^ kImageGuidanceSeed);
    std::vector<float> absent_source(count, 0.0F);
    const auto sigmas = schedule(static_cast<int>(steps));
    for (int step = 0; step < steps; ++step) {
        auto time = time_embedding(sigmas[step]);
        const auto positive_v = denoise(latent, positive_source, branches[0], cosine, sine, time);
        const auto negative_v = denoise(latent, absent_source, branches[1], cosine, sine, time);
        const auto image_v = denoise(latent, image_source, branches[2], cosine, sine, time);
        for (std::size_t i = 0; i < count; ++i) {
            const auto velocity =
                guided_velocity(positive_v[i], negative_v[i], image_v[i],
                                static_cast<float>(text_scale), static_cast<float>(img_scale));
            latent[i] = euler_step(latent[i], velocity, sigmas[step], sigmas[step + 1]);
            if (!std::isfinite(latent[i]))
                throw std::runtime_error("OmniGen sampling produced a nonfinite latent");
        }
    }
    internal::ImageResult result;
    result.pixels = decode(latent);
    result.height = height_;
    result.width = width_;
    result.channels = 3;
    result.num_frames = 1;
    return result;
}

} // namespace trtmc::omnigen

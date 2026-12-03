/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_image/runtime/pipeline.h"

#include "families/longcat_image/runtime/sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>

namespace trtmc::longcat_image {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
using internal::ConfigValue;

constexpr std::array<ConfigField, 4> kFields{{
    {"negative_prompt", ConfigKind::String, ConfigValue{std::string_view{}},
     "Negative instruction used by CFG"},
    {"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{50}},
     "Number of Euler denoising steps"},
    {"guidance_scale", ConfigKind::F64, ConfigValue{4.5}, "Classifier-free guidance scale"},
    {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}},
     "Host noise seed when initial latents are omitted"},
}};
constexpr float kVaeScale = 0.3611F;
constexpr float kVaeShift = 0.1159F;

using Shape = std::vector<std::int64_t>;

void check_tensor(const ITrtModule& module, const char* name, const Shape& shape,
                  DType dtype = DType::kFloat32, bool output = false) {
    if (!(output ? module.has_output(name) : module.has_input(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::invalid_argument(std::string("LongCat engine tensor has the wrong contract: ") +
                                    name);
}

std::vector<float> run_engine(ITrtModule& module, const TensorMap& input, const char* name) {
    const auto output = module.forward(input);
    const auto item = output.find(name);
    if (item == output.end() || item->second.dtype != DType::kFloat32 ||
        item->second.shape != module.tensor_shape(name) || item->second.data == nullptr)
        throw std::runtime_error(std::string("LongCat engine returned an invalid tensor: ") + name);
    const auto* values = static_cast<const float*>(item->second.data);
    const auto count = item->second.numel();
    if (!std::all_of(values, values + count, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("LongCat engine returned a nonfinite tensor: ") +
                                 name);
    return {values, values + count};
}

int integer(const nlohmann::json& value, int min, int max) {
    if (!value.is_number_unsigned())
        throw std::invalid_argument("LongCat runtime configuration requires an unsigned integer");
    const auto v = value.get<std::uint64_t>();
    if (v < static_cast<std::uint64_t>(min) || v > static_cast<std::uint64_t>(max))
        throw std::invalid_argument("LongCat runtime configuration integer is out of bounds");
    return static_cast<int>(v);
}

std::vector<std::int32_t> prompt_part(const nlohmann::json& list) {
    if (!list.is_array() || list.empty() || list.size() > 128)
        throw std::invalid_argument("LongCat prompt template has an invalid length");
    std::vector<std::int32_t> part;
    for (const auto& token : list)
        part.push_back(integer(token, 0, kVocabularySize - 1));
    return part;
}

} // namespace

Pipeline::Pipeline(const ModuleLoader& load, std::string_view config,
                   const std::vector<char>& tokenizer) {
    const auto doc = nlohmann::json::parse(config);
    geometry_ =
        checked_geometry(integer(doc.at("height"), 512, 2048), integer(doc.at("width"), 512, 2048));
    if (integer(doc.at("vision_height"), 28, 1024) != geometry_.vision_height ||
        integer(doc.at("vision_width"), 28, 1024) != geometry_.vision_width)
        throw std::invalid_argument("LongCat vision size disagrees with the image profile");
    prompt_ = {prompt_part(doc.at("prefix")), prompt_part(doc.at("suffix"))};
    if (prompt_.prefix.back() != 151652)
        throw std::invalid_argument("LongCat prompt prefix must end at the vision-start token");
    tokenizer_ = CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false, kVocabularySize);
    if (!tokenizer_ || tokenizer_->id_for_token("<|image_pad|>") != 151655 ||
        tokenizer_->id_for_token("<|endoftext|>") != 151643)
        throw std::invalid_argument("LongCat bundle has an incompatible Qwen2.5 tokenizer");

    const auto v = geometry_.vision_tokens();
    const auto n = geometry_.image_tokens();
    const auto t = prompt_.length(geometry_);
    const auto features = geometry_.text_tokens();
    const Shape pixels{1, 3, geometry_.height, geometry_.width};
    const Shape latent{1, 16, geometry_.height / 8, geometry_.width / 8};
    vision_ = load("vision.plan");
    check_tensor(*vision_, "patches", {1, v * 4, 1176});
    check_tensor(*vision_, "vision_features", {1, v, kTextWidth}, DType::kFloat32, true);
    text_ = load("text.plan");
    check_tensor(*text_, "token_ids", {1, t}, DType::kInt32);
    check_tensor(*text_, "vision_features", {1, v, kTextWidth});
    check_tensor(*text_, "causal_mask", {1, 1, 1, t, t});
    check_tensor(*text_, "rope_cos", {1, 1, t, 128});
    check_tensor(*text_, "rope_sin", {1, 1, t, 128});
    check_tensor(*text_, "text_features", {1, features, kTextWidth}, DType::kFloat32, true);
    denoiser_ = load("denoiser.plan");
    check_tensor(*denoiser_, "latent_tokens", {1, 2 * n, 64});
    check_tensor(*denoiser_, "text_features", {1, features, kTextWidth});
    check_tensor(*denoiser_, "timestep", {1, 1, 1});
    check_tensor(*denoiser_, "noise", {1, n, 64}, DType::kFloat32, true);
    encoder_ = load("encoder.plan");
    check_tensor(*encoder_, "pixels", pixels);
    check_tensor(*encoder_, "mean", latent, DType::kFloat32, true);
    decoder_ = load("decoder.plan");
    check_tensor(*decoder_, "latent", latent);
    check_tensor(*decoder_, "image", pixels, DType::kFloat32, true);
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {
        internal::bind<internal::IImagesTextToImageEdit>(*this, {kFields.data(), kFields.size()})};
}

std::vector<float> Pipeline::encode(std::string_view text, std::vector<float>& vision) {
    auto prompt = prepare_prompt(*tokenizer_, geometry_, prompt_, text);
    const auto length = prompt_.length(geometry_);
    const TensorMap inputs{
        {"token_ids", {prompt.ids.data(), {1, length}, DType::kInt32}},
        {"vision_features",
         {vision.data(), {1, geometry_.vision_tokens(), kTextWidth}, DType::kFloat32}},
        {"causal_mask", {prompt.mask.data(), {1, 1, 1, length, length}, DType::kFloat32}},
        {"rope_cos", {prompt.cosine.data(), {1, 1, length, 128}, DType::kFloat32}},
        {"rope_sin", {prompt.sine.data(), {1, 1, length, 128}, DType::kFloat32}},
    };
    return run_engine(*text_, inputs, "text_features");
}

std::vector<float> Pipeline::denoise(std::vector<float>& latent, std::vector<float>& text,
                                     float timestep) {
    const auto t = round_bf16(round_bf16(timestep) / 1000.0F);
    float embedded = round_bf16(t * 1000.0F);
    return run_engine(
        *denoiser_,
        {
            {"latent_tokens",
             {latent.data(), {1, 2 * geometry_.image_tokens(), 64}, DType::kFloat32}},
            {"text_features",
             {text.data(), {1, geometry_.text_tokens(), kTextWidth}, DType::kFloat32}},
            {"timestep", {&embedded, {1, 1, 1}, DType::kFloat32}},
        },
        "noise");
}

std::vector<float> Pipeline::decode(std::vector<float>& packed) {
    const int h = geometry_.height;
    const int w = geometry_.width;
    auto latent = unpack_latents(packed, h / 8, w / 8);
    for (auto& x : latent)
        x = round_bf16(round_bf16(x / kVaeScale) + kVaeShift);
    const auto chw = run_engine(
        *decoder_, {{"latent", {latent.data(), {1, 16, h / 8, w / 8}, DType::kFloat32}}}, "image");
    std::vector<float> hwc(chw.size());
    const auto plane = static_cast<std::size_t>(h) * w;
    for (std::size_t pixel = 0; pixel < plane; ++pixel)
        for (std::size_t channel = 0; channel < 3; ++channel)
            hwc[3 * pixel + channel] =
                std::clamp((chw[channel * plane + pixel] + 1.0F) * 0.5F, 0.0F, 1.0F);
    return hwc;
}

internal::ImageResult Pipeline::run(const internal::ImagesTextToImageEditRequest& request,
                                    internal::ConfigView config) {
    std::lock_guard<std::mutex> lock(mutex_);
    const Span<const ConfigField> fields{kFields.data(), kFields.size()};
    internal::validate_config(fields, config);
    if (request.images.size() != 1)
        throw std::invalid_argument("LongCat needs exactly one source image");
    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    const auto guidance = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    if (steps < 1 || steps > 1000 || !std::isfinite(guidance) || guidance < 0 || guidance > 30 ||
        seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw internal::ConfigError(
            "LongCat needs steps in [1, 1000], finite guidance in [0, 30], and a uint32 seed");

    const auto count = static_cast<std::size_t>(geometry_.image_tokens()) * 64;
    std::vector<float> latent(count);
    if (request.initial_latents.empty()) {
        std::mt19937 rng(static_cast<std::uint32_t>(seed));
        std::normal_distribution<float> normal;
        for (auto& item : latent)
            item = round_bf16(normal(rng));
    } else {
        if (request.initial_latents.size() != count)
            throw std::invalid_argument(
                "LongCat initial latents must be packed image tokens of width 64");
        for (std::size_t i = 0; i < count; ++i) {
            const float value = request.initial_latents[i];
            if (!std::isfinite(value))
                throw std::invalid_argument("LongCat replay values must be finite");
            latent[i] = round_bf16(value);
            if (!std::isfinite(latent[i]))
                throw std::invalid_argument("LongCat replay values must fit BF16");
        }
    }

    const int h = geometry_.height;
    const int w = geometry_.width;
    auto image = prepare_image(request.images[0], geometry_);
    auto vision = run_engine(*vision_,
                             {{"patches",
                               {image.vision_patches.data(),
                                {1, 4 * geometry_.vision_tokens(), 1176},
                                DType::kFloat32}}},
                             "vision_features");
    auto text = encode(request.prompt, vision);
    auto negative =
        guidance > 1.0
            ? encode(*internal::config_get<std::string_view>(config, fields, "negative_prompt"),
                     vision)
            : std::vector<float>{};

    auto source = run_engine(
        *encoder_, {{"pixels", {image.vae_pixels.data(), {1, 3, h, w}, DType::kFloat32}}}, "mean");
    for (auto& value : source)
        value = round_bf16(round_bf16(value - kVaeShift) * kVaeScale);
    const auto condition = pack_latents(source, h / 8, w / 8);
    latent.insert(latent.end(), condition.begin(), condition.end());

    const auto sigmas = schedule(static_cast<int>(steps), geometry_.image_tokens());
    for (int step = 0; step < steps; ++step) {
        const auto timestep = sigmas[step] * 1000.0F;
        auto velocity = denoise(latent, text, timestep);
        if (!negative.empty()) {
            const auto unconditioned = denoise(latent, negative, timestep);
            for (std::size_t i = 0; i < count; ++i)
                velocity[i] =
                    guided_velocity(velocity[i], unconditioned[i], static_cast<float>(guidance));
        }
        for (std::size_t i = 0; i < count; ++i) {
            latent[i] = euler_step(latent[i], velocity[i], sigmas[step], sigmas[step + 1]);
            if (!std::isfinite(latent[i]))
                throw std::runtime_error("LongCat denoising produced nonfinite latents");
        }
    }
    latent.resize(count);
    internal::ImageResult result;
    result.pixels = decode(latent);
    result.height = h;
    result.width = w;
    result.channels = 3;
    result.num_frames = 1;
    return result;
}

} // namespace trtmc::longcat_image

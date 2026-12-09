/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace trtmc::kandinsky {
namespace {

using internal::ConfigKind;
using internal::ConfigValue;

template <typename T>
Tensor input(T* data, std::vector<std::int64_t> shape) {
    constexpr auto dtype = std::is_same_v<T, float> ? DType::kFloat32 : DType::kInt32;
    return {data, std::move(shape), dtype};
}

std::vector<float> read_output(const TensorMap& outputs, const char* name,
                               std::vector<std::int64_t> shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.shape != shape || found->second.data == nullptr ||
        found->second.dtype != DType::kFloat32)
        throw std::runtime_error(std::string("Kandinsky engine output mismatch: ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    return {data, data + found->second.numel()};
}

void validate_alpha(const std::vector<double>& alpha) {
    double previous = 1.0;
    if (alpha.size() != 1000)
        throw std::invalid_argument("Kandinsky requires 1000 scheduler coefficients");
    for (const auto value : alpha) {
        if (!std::isfinite(value) || value <= 0.0 || value >= previous)
            throw std::invalid_argument("Kandinsky scheduler coefficients must decrease in (0, 1)");
        previous = value;
    }
}

int positive_int(const nlohmann::json& config, const char* name) {
    const auto& value = config.at(name);
    if (value.is_number_unsigned()) {
        const auto number = value.get<std::uint64_t>();
        if (number > 0 && number <= std::numeric_limits<int>::max())
            return static_cast<int>(number);
    } else if (value.is_number_integer()) {
        const auto number = value.get<std::int64_t>();
        if (number > 0 && number <= std::numeric_limits<int>::max())
            return static_cast<int>(number);
    }
    throw std::invalid_argument(std::string("Invalid Kandinsky dimension: ") + name);
}

void require_io(const ITrtModule& module, std::initializer_list<TensorInfo> descriptors) {
    for (const auto& tensor : descriptors) {
        const bool present =
            tensor.is_input ? module.has_input(tensor.name) : module.has_output(tensor.name);
        if (!present || module.tensor_shape(tensor.name) != tensor.shape ||
            module.tensor_dtype(tensor.name) != tensor.dtype)
            throw std::invalid_argument("Kandinsky engine contract mismatch: " + tensor.name);
    }
}

} // namespace

RuntimeConfig parse_config(std::string_view json) {
    const auto root = nlohmann::json::parse(json);
    RuntimeConfig c{
        positive_int(root, "height"),
        positive_int(root, "width"),
        positive_int(root, "decoder_length"),
        positive_int(root, "decoder_text_width"),
        positive_int(root, "prior_length"),
        positive_int(root, "prior_text_width"),
        positive_int(root, "embedding_dim"),
        positive_int(root, "vision_size"),
        root.at("prior_alphas").get<std::vector<double>>(),
        root.at("decoder_alphas").get<std::vector<double>>(),
        root.at("embedding_mean").get<std::vector<float>>(),
        root.at("embedding_std").get<std::vector<float>>(),
    };
    const auto valid_size = [](int size) { return size >= 64 && size <= 768 && size % 64 == 0; };
    if (!valid_size(c.height) || !valid_size(c.width) || c.decoder_length != 77 ||
        c.decoder_text_width != 1024 || c.prior_length != kTextLength ||
        c.prior_text_width != 768 || c.embedding_dim != 768 || c.vision_size != 224 ||
        c.embedding_mean.size() != 768 || c.embedding_std.size() != 768)
        throw std::invalid_argument("Kandinsky bundle geometry does not match the model");
    validate_alpha(c.prior_alphas);
    validate_alpha(c.decoder_alphas);
    for (std::size_t i = 0; i < c.embedding_mean.size(); ++i) {
        if (!std::isfinite(c.embedding_mean[i]) || !std::isfinite(c.embedding_std[i]) ||
            c.embedding_std[i] <= 0.0F)
            throw std::invalid_argument("Kandinsky prior normalization is invalid");
    }
    return c;
}

Pipeline::Pipeline(const ModuleLoader& load, std::string_view prior_json,
                   std::string_view decoder_json, RuntimeConfig config)
    : cfg_(std::move(config)), prior_tokenizer_(prior_json),
      decoder_tokenizer_(CreateUnigramTokenizer(decoder_json.data(), decoder_json.size(), false)),
      prior_text_(load("prior_text.plan")), prior_vision_(load("prior_vision.plan")),
      prior_(load("prior.plan")), decoder_text_(load("decoder_text.plan")),
      unet_(load("unet.plan")), movq_(load("movq.plan")) {
    constexpr auto f32 = DType::kFloat32;
    constexpr auto i32 = DType::kInt32;
    const auto prior_length = cfg_.prior_length;
    const auto decoder_length = cfg_.decoder_length;
    const auto embedding = cfg_.embedding_dim;
    const auto height = cfg_.height / 8;
    const auto width = cfg_.width / 8;
    require_io(*prior_text_, {
                                 {"input_ids", {1, prior_length}, i32, true},
                                 {"eos_index", {1}, i32, true},
                                 {"hidden", {1, prior_length, cfg_.prior_text_width}, f32, false},
                                 {"pooled", {1, embedding}, f32, false},
                             });
    require_io(*prior_vision_,
               {
                   {"pixel_values", {1, 3, cfg_.vision_size, cfg_.vision_size}, f32, true},
                   {"pooled", {1, embedding}, f32, false},
               });
    require_io(*prior_, {
                            {"sample", {1, embedding}, f32, true},
                            {"timestep", {1, 1}, f32, true},
                            {"pooled", {1, embedding}, f32, true},
                            {"hidden", {1, prior_length, cfg_.prior_text_width}, f32, true},
                            {"attention_mask", {1, prior_length}, f32, true},
                            {"prediction", {1, embedding}, f32, false},
                        });
    require_io(*decoder_text_,
               {
                   {"input_ids", {1, decoder_length}, i32, true},
                   {"position_ids", {1, decoder_length}, i32, true},
                   {"attention_mask", {1, decoder_length}, f32, true},
                   {"hidden", {1, decoder_length, cfg_.decoder_text_width}, f32, false},
                   {"pooled", {1, embedding}, f32, false},
               });
    require_io(*unet_, {
                           {"sample", {1, 4, height, width}, f32, true},
                           {"timestep", {1, 1}, f32, true},
                           {"hidden", {1, decoder_length, cfg_.decoder_text_width}, f32, true},
                           {"pooled", {1, embedding}, f32, true},
                           {"image_embedding", {1, embedding}, f32, true},
                           {"prediction", {1, 8, height, width}, f32, false},
                       });
    require_io(*movq_, {
                           {"sample", {1, 4, height, width}, f32, true},
                           {"image", {1, 3, cfg_.height, cfg_.width}, f32, false},
                       });
    fields_ = {
        {"negative_prompt", ConfigKind::String, std::nullopt, "Optional prior negative prompt"},
        {"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{50}}, "Decoder DDIM steps"},
        {"prior_steps", ConfigKind::I64, ConfigValue{std::int64_t{25}}, "Prior diffusion steps"},
        {"guidance_scale", ConfigKind::F64, ConfigValue{4.0}, "Decoder guidance"},
        {"prior_guidance_scale", ConfigKind::F64, ConfigValue{4.0}, "Prior guidance"},
        {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Gaussian noise seed"},
        {"height", ConfigKind::I64, ConfigValue{std::int64_t{cfg_.height}}, "Bundle image height"},
        {"width", ConfigKind::I64, ConfigValue{std::int64_t{cfg_.width}}, "Bundle image width"},
    };
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields_.data(), fields_.size()})};
}

Pipeline::Settings Pipeline::resolve(internal::ConfigView config) const {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);
    const auto number = [&](std::string_view name) {
        return *internal::config_get<std::int64_t>(config, fields, name);
    };
    const auto scale = [&](std::string_view name) {
        const auto value = *internal::config_get<double>(config, fields, name);
        if (!std::isfinite(value) || value < 0.0 || value > 100.0)
            throw internal::ConfigError("Kandinsky guidance must be finite and in [0, 100]");
        return static_cast<float>(value);
    };
    if (number("height") != cfg_.height || number("width") != cfg_.width)
        throw internal::ConfigError("Kandinsky image dimensions must match the bundle");
    const auto steps = number("num_steps");
    const auto prior_steps = number("prior_steps");
    const auto seed = number("seed");
    if (steps < 1 || steps > 999 || prior_steps < 2 || prior_steps > 1000 || seed < 0)
        throw internal::ConfigError("Kandinsky step count or seed is outside the supported range");
    const auto negative = internal::config_get<std::string_view>(config, fields, "negative_prompt");
    return {negative.value_or(""),           negative.has_value(),    static_cast<int>(steps),
            static_cast<int>(prior_steps),   scale("guidance_scale"), scale("prior_guidance_scale"),
            static_cast<std::uint64_t>(seed)};
}

Pipeline::Text Pipeline::encode_prior(std::string_view prompt) {
    auto tokens = prior_tokenizer_.encode(prompt);
    const auto outputs = prior_text_->forward({
        {"input_ids", input(tokens.ids.data(), {1, cfg_.prior_length})},
        {"eos_index", input(&tokens.eos_index, {1})},
    });
    std::vector<float> keep(cfg_.prior_length, 0.0F);
    std::fill_n(keep.begin(), tokens.length, 1.0F);
    return {read_output(outputs, "hidden", {1, cfg_.prior_length, cfg_.prior_text_width}),
            read_output(outputs, "pooled", {1, cfg_.embedding_dim}), std::move(keep)};
}

Pipeline::Text Pipeline::encode_decoder(std::string_view prompt) {
    auto tokens = encode_decoder_tokens(*decoder_tokenizer_, prompt, cfg_.decoder_length);
    const auto outputs = decoder_text_->forward({
        {"input_ids", input(tokens.ids.data(), {1, cfg_.decoder_length})},
        {"position_ids", input(tokens.positions.data(), {1, cfg_.decoder_length})},
        {"attention_mask", input(tokens.keep.data(), {1, cfg_.decoder_length})},
    });
    return {read_output(outputs, "hidden", {1, cfg_.decoder_length, cfg_.decoder_text_width}),
            read_output(outputs, "pooled", {1, cfg_.embedding_dim}),
            {}};
}

std::vector<float> Pipeline::predict_prior(std::vector<float>& latent, Text& text, float time) {
    return read_output(
        prior_->forward({
            {"sample", input(latent.data(), {1, cfg_.embedding_dim})},
            {"pooled", input(text.pooled.data(), {1, cfg_.embedding_dim})},
            {"hidden", input(text.hidden.data(), {1, cfg_.prior_length, cfg_.prior_text_width})},
            {"attention_mask", input(text.mask.data(), {1, cfg_.prior_length})},
            {"timestep", input(&time, {1, 1})},
        }),
        "prediction", {1, cfg_.embedding_dim});
}

std::vector<float> Pipeline::predict_noise(std::vector<float>& latent, Text& text,
                                           std::vector<float>& image, float time) {
    const auto height = cfg_.height / 8;
    const auto width = cfg_.width / 8;
    return read_output(unet_->forward({
                           {"sample", input(latent.data(), {1, 4, height, width})},
                           {"pooled", input(text.pooled.data(), {1, cfg_.embedding_dim})},
                           {"hidden", input(text.hidden.data(),
                                            {1, cfg_.decoder_length, cfg_.decoder_text_width})},
                           {"image_embedding", input(image.data(), {1, cfg_.embedding_dim})},
                           {"timestep", input(&time, {1, 1})},
                       }),
                       "prediction", {1, 8, height, width});
}

std::vector<float> Pipeline::zero_image_embedding() {
    std::vector<float> black(3 * cfg_.vision_size * cfg_.vision_size, 0.0F);
    return read_output(
        prior_vision_->forward({
            {"pixel_values", input(black.data(), {1, 3, cfg_.vision_size, cfg_.vision_size})},
        }),
        "pooled", {1, cfg_.embedding_dim});
}

void Pipeline::run_prior(std::vector<float>& latent, Text& positive, Text& negative, int time,
                         double previous, float guidance, Noise& noise) {
    auto prediction = predict_prior(latent, positive, static_cast<float>(time));
    if (guidance > 1.0F) {
        const auto baseline = predict_prior(latent, negative, static_cast<float>(time));
        for (std::size_t i = 0; i < latent.size(); ++i)
            prediction[i] = guided_prediction(baseline[i], prediction[i], guidance);
    }
    const double alpha = cfg_.prior_alphas[static_cast<std::size_t>(time)];
    for (std::size_t i = 0; i < latent.size(); ++i)
        latent[i] =
            prior_step(latent[i], prediction[i], time > 0 ? noise.next() : 0.0F, alpha, previous);
}

internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    std::lock_guard lock(mutex_);
    const auto settings = resolve(config);
    const int height = cfg_.height / 8;
    const int width = cfg_.width / 8;
    const auto count = static_cast<std::size_t>(4 * height * width);
    if (!request.initial_latents.empty() &&
        (request.initial_latents.size() != count ||
         !std::all_of(request.initial_latents.begin(), request.initial_latents.end(),
                      [](float value) { return std::isfinite(value); })))
        throw std::invalid_argument("Kandinsky initial latents must be finite [4, H/8, W/8] FP32");

    Noise noise(settings.seed);
    auto positive = encode_prior(request.prompt);
    auto negative = encode_prior(settings.negative);
    auto image = noise.generate(static_cast<std::size_t>(cfg_.embedding_dim));
    auto uncond = settings.have_negative ? noise.generate(image.size()) : zero_image_embedding();
    const auto prior_times = prior_timesteps(settings.prior_steps);
    for (std::size_t i = 0; i < prior_times.size(); ++i) {
        const auto time = prior_times[i];
        const double previous =
            i + 1 == prior_times.size() ? 1.0 : cfg_.prior_alphas[prior_times[i + 1]];
        run_prior(image, positive, negative, time, previous, settings.prior_guidance, noise);
        if (settings.have_negative)
            run_prior(uncond, negative, negative, time, previous, 1.0F, noise);
    }
    for (std::size_t i = 0; i < image.size(); ++i) {
        image[i] = image[i] * cfg_.embedding_std[i] + cfg_.embedding_mean[i];
        if (settings.have_negative)
            uncond[i] = uncond[i] * cfg_.embedding_std[i] + cfg_.embedding_mean[i];
    }

    auto text = encode_decoder(request.prompt);
    Text empty;
    if (settings.guidance > 1.0F)
        empty = encode_decoder("");
    auto latent =
        request.initial_latents.empty()
            ? noise.generate(count)
            : std::vector<float>(request.initial_latents.begin(), request.initial_latents.end());
    const auto decoder_times = decoder_timesteps(settings.steps);
    for (std::size_t i = 0; i < decoder_times.size(); ++i) {
        const auto time = decoder_times[i];
        const double alpha = cfg_.decoder_alphas[time];
        const double previous =
            cfg_.decoder_alphas[i + 1 == decoder_times.size() ? 0 : decoder_times[i + 1]];
        auto prediction = predict_noise(latent, text, image, static_cast<float>(time));
        if (settings.guidance > 1.0F) {
            const auto baseline = predict_noise(latent, empty, uncond, static_cast<float>(time));
            for (std::size_t j = 0; j < latent.size(); ++j)
                prediction[j] = guided_prediction(baseline[j], prediction[j], settings.guidance);
        }
        for (std::size_t j = 0; j < latent.size(); ++j)
            latent[j] = decoder_step(latent[j], prediction[j], alpha, previous);
    }

    const auto decoded = read_output(movq_->forward({
                                         {"sample", input(latent.data(), {1, 4, height, width})},
                                     }),
                                     "image", {1, 3, cfg_.height, cfg_.width});
    internal::ImageResult image_result;
    image_result.height = cfg_.height;
    image_result.width = cfg_.width;
    image_result.channels = 3;
    image_result.num_frames = 1;
    const auto pixels = static_cast<std::size_t>(cfg_.height * cfg_.width);
    image_result.pixels.resize(3 * pixels);
    for (std::size_t i = 0; i < pixels; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            const float value = decoded[c * pixels + i];
            if (!std::isfinite(value))
                throw std::runtime_error("Kandinsky decoded a non-finite pixel");
            image_result.pixels[3 * i + c] = std::clamp(value, 0.0F, 1.0F);
        }
    }
    return image_result;
}

} // namespace trtmc::kandinsky

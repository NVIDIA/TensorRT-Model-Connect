/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pipeline.h"

#include "edge_video.h"
#include "sampling.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace trtmc::cosmos2_5 {
namespace {

constexpr std::size_t kPromptWidth = 100352;
constexpr std::size_t kPromptTokens = 512;
constexpr std::int32_t kVocabularySize = 152064;
using Shape = std::vector<std::int64_t>;
using Clock = std::chrono::steady_clock;
using internal::ConfigField;
using internal::ConfigKind;
const std::array kFields{
    ConfigField{"seed", ConfigKind::I64, std::int64_t{0}, "A 32-bit unsigned generation seed."},
    ConfigField{"num_steps", ConfigKind::I64, std::int64_t{36},
                "Number of UniPC integration steps."},
    ConfigField{"guidance_scale", ConfigKind::F64, double{3}, "Classifier-free guidance scale."},
    ConfigField{"negative_prompt", ConfigKind::String, std::string_view{},
                "Negative conditioning."},
};

std::int64_t elements(const Shape& shape) {
    std::int64_t elements = 1;
    for (const auto dim : shape) {
        elements *= dim;
    }
    return elements;
}

void validate_geometry(const Geometry& geometry) {
    const auto& [frames, height, width, mean, stddev, model_height, model_width, fp32_compute] =
        geometry;
    const auto spatial = [](std::int32_t value) {
        return value >= 16 && value <= 1920 && value % 16 == 0;
    };
    if (frames < 5 || frames > 93 || (frames - 1) % 4 != 0 || !spatial(height) || !spatial(width)) {
        throw std::invalid_argument("Invalid Cosmos Transfer2.5 video geometry");
    }
    if ((model_height != 0 || model_width != 0) && !(frames == 9 && height == 256 && width == 448 &&
                                                     model_height == 704 && model_width == 960)) {
        throw std::invalid_argument("Invalid Cosmos compact profile transform");
    }
    if (fp32_compute && model_height == 0) {
        throw std::invalid_argument("Cosmos FP32 compute requires the compact profile");
    }
    for (std::size_t i = 0; i < mean.size(); ++i) {
        if (!std::isfinite(mean[i]) || !std::isfinite(stddev[i]) ||
            stddev[i] < std::numeric_limits<float>::min()) {
            throw std::invalid_argument("Invalid Cosmos Transfer2.5 VAE statistics");
        }
    }
}

template <typename T>
constexpr DType dtype() {
    if constexpr (std::is_same_v<T, float>) {
        return DType::kFloat32;
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return DType::kInt32;
    } else {
        static_assert(std::is_same_v<T, std::uint16_t>);
        return DType::kBFloat16;
    }
}

template <typename T>
Tensor input(std::span<const T> values, Shape shape) {
    if (values.size() != static_cast<std::size_t>(elements(shape))) {
        throw std::runtime_error("Cosmos Transfer2.5 input shape does not match its data");
    }
    return {const_cast<T*>(values.data()), std::move(shape), dtype<T>()};
}

template <typename T>
std::span<const T> output(const TensorMap& outputs, const char* name, const Shape& shape) {
    const auto entry = outputs.find(name);
    if (entry == outputs.end() || entry->second.data == nullptr ||
        entry->second.dtype != dtype<T>() || entry->second.shape != shape) {
        throw std::runtime_error(std::string("Unexpected Cosmos Transfer2.5 engine output: ") +
                                 name);
    }
    return {static_cast<const T*>(entry->second.data), entry->second.numel()};
}

std::uint16_t to_bf16(float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Cosmos Transfer2.5 received a non-finite latent");
    }
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto rounded = static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
    if ((rounded & 0x7f80U) == 0x7f80U) {
        throw std::runtime_error("Cosmos Transfer2.5 latent exceeds BF16 range");
    }
    return rounded;
}

float from_bf16(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::vector<float> noise(std::size_t size, std::mt19937& rng) {
    std::vector<float> result(size);
    constexpr double denominator = 4294967296.0;
    for (std::size_t i = 0; i < result.size(); i += 2) {
        const auto u = (static_cast<double>(rng()) + 0.5) / denominator;
        const auto v = (static_cast<double>(rng()) + 0.5) / denominator;
        const auto radius = std::sqrt(-2.0 * std::log(u));
        const auto phase = 2.0 * std::numbers::pi * v;
        result[i] = static_cast<float>(radius * std::cos(phase));
        if (i + 1 < result.size()) {
            result[i + 1] = static_cast<float>(radius * std::sin(phase));
        }
    }
    return result;
}

template <typename T>
std::vector<T> encode_prompt(ITrtModule& module, const Tokenize& tokens, std::string_view prompt) {
    const auto ids = tokens(prompt);
    if (ids.size() != kPromptTokens ||
        std::ranges::any_of(ids, [](const auto id) { return id < 0 || id >= kVocabularySize; })) {
        throw std::runtime_error("Cosmos Transfer2.5 tokenizer returned invalid prompt IDs");
    }
    const auto encoded = module.forward({{"input_ids", input<std::int32_t>(ids, {kPromptTokens})}});
    const auto rows = output<T>(encoded, "prompt_hidden_states", {kPromptTokens, kPromptWidth});
    return {rows.begin(), rows.end()};
}

struct History {
    Shape shape;
    std::vector<float> values;
};

std::vector<float> run_vae(const ModuleLoader& load, bool encode, std::span<const float> source,
                           const Shape& input_shape, const Shape& output_shape) {
    const char* next_name = encode ? "vae_encode.plan" : "vae_decode.plan";
    const char* first_name = encode ? "vae_encode_first.plan" : "vae_decode_first.plan";
    const char* input_name = encode ? "video" : "latents";
    const char* output_name = encode ? "posterior" : "video";
    const auto latent_frames = encode ? output_shape[2] : input_shape[2];
    if (latent_frames <= 3) {
        const auto module = load(next_name);
        const auto result = module->forward({{input_name, input(source, input_shape)}});
        const auto pixels = output<float>(result, output_name, output_shape);
        return {pixels.begin(), pixels.end()};
    }

    const auto in_plane = static_cast<std::size_t>(input_shape[3] * input_shape[4]);
    const auto out_plane = static_cast<std::size_t>(output_shape[3] * output_shape[4]);
    const auto in_channels = static_cast<std::size_t>(input_shape[1]);
    const auto out_channels = static_cast<std::size_t>(output_shape[1]);
    const auto in_time = static_cast<std::size_t>(input_shape[2]);
    const auto out_time = static_cast<std::size_t>(output_shape[2]);
    std::vector<float> destination(static_cast<std::size_t>(elements(output_shape)));
    std::unordered_map<std::string, History> history;
    auto module = load(first_name);
    std::size_t input_offset = 0;
    std::size_t output_offset = 0;
    for (std::int64_t index = 0; index < latent_frames; ++index) {
        if (index == 1) {
            module.reset();
            module = load(next_name);
        }
        const std::size_t in_frames = encode && index != 0 ? 4 : 1;
        const std::size_t out_frames = !encode && index != 0 ? 4 : 1;
        auto in_shape = input_shape;
        auto out_shape = output_shape;
        in_shape[2] = static_cast<std::int64_t>(in_frames);
        out_shape[2] = static_cast<std::int64_t>(out_frames);
        std::vector<float> chunk(in_channels * in_frames * in_plane);
        for (std::size_t channel = 0; channel < in_channels; ++channel) {
            const auto offset = (channel * in_time + input_offset) * in_plane;
            std::copy_n(source.data() + offset, in_frames * in_plane,
                        chunk.data() + channel * in_frames * in_plane);
        }
        TensorMap inputs{{input_name, input<float>(chunk, in_shape)}};
        for (const auto& spec : module->input_info()) {
            if (!spec.name.starts_with("cache_in.")) {
                continue;
            }
            const auto found = history.find(spec.name.substr(9));
            if (found == history.end() || spec.dtype != DType::kFloat32 ||
                found->second.shape != spec.shape) {
                throw std::runtime_error("Unexpected Wan VAE history input: " + spec.name);
            }
            inputs.emplace(spec.name, input<float>(found->second.values, spec.shape));
        }
        const auto result = module->forward(inputs);
        const auto pixels = output<float>(result, output_name, out_shape);
        for (std::size_t channel = 0; channel < out_channels; ++channel) {
            const auto offset = (channel * out_time + output_offset) * out_plane;
            std::copy_n(pixels.data() + channel * out_frames * out_plane, out_frames * out_plane,
                        destination.data() + offset);
        }
        history.clear();
        if (index + 1 < latent_frames) {
            for (const auto& [name, tensor] : result) {
                if (!name.starts_with("cache_out.")) {
                    continue;
                }
                const auto values = output<float>(result, name.c_str(), tensor.shape);
                history.emplace(name.substr(10),
                                History{tensor.shape, {values.begin(), values.end()}});
            }
        }
        input_offset += in_frames;
        output_offset += out_frames;
    }
    return destination;
}

template <typename T>
std::vector<T> encode_edges(const ModuleLoader& load, const Geometry& geometry,
                            std::span<const float> edges, const Shape& latent, std::mt19937& rng) {
    auto posterior = latent;
    posterior[1] *= 2;
    const auto stats = run_vae(load, true, edges,
                               {1, 3, geometry.frames, geometry.height, geometry.width}, posterior);
    const auto count = static_cast<std::size_t>(elements(latent));
    const auto plane = count / geometry.mean.size();
    const auto epsilon = noise(count, rng);
    std::vector<T> controls(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(stats[i]) || !std::isfinite(stats[count + i])) {
            throw std::runtime_error(
                "Cosmos Transfer2.5 received non-finite VAE posterior statistics");
        }
        const auto log_variance = std::clamp(stats[count + i], -30.0F, 20.0F);
        const auto sample = stats[i] + std::exp(0.5F * log_variance) * epsilon[i];
        const auto channel = i / plane;
        if constexpr (std::is_same_v<T, float>) {
            controls[i] = (sample - geometry.mean[channel]) / geometry.stddev[channel];
        } else {
            const auto rounded = from_bf16(to_bf16(sample));
            controls[i] = to_bf16((rounded - geometry.mean[channel]) / geometry.stddev[channel]);
        }
    }
    return controls;
}

ImageResult decode(const ModuleLoader& load, const Geometry& geometry, std::vector<float> sample,
                   const Shape& latent) {
    const auto plane = sample.size() / geometry.mean.size();
    for (std::size_t i = 0; i < sample.size(); ++i) {
        const auto channel = i / plane;
        sample[i] = std::fma(sample[i], geometry.stddev[channel], geometry.mean[channel]);
        if (!std::isfinite(sample[i])) {
            throw std::runtime_error("Cosmos Transfer2.5 decoder input is not finite");
        }
    }
    const auto pixels = run_vae(load, false, sample, latent,
                                {1, 3, geometry.frames, geometry.height, geometry.width});
    const auto pixels_per_channel = pixels.size() / 3;
    ImageResult frames{std::vector<float>(pixels.size()), geometry.height, geometry.width, 3,
                       geometry.frames};
    for (std::size_t i = 0; i < pixels_per_channel; ++i) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto source = pixels[channel * pixels_per_channel + i];
            if (!std::isfinite(source)) {
                throw std::runtime_error("Cosmos Transfer2.5 decoded non-finite pixels");
            }
            const auto u8 = std::clamp(0.5F * (source + 1.0F), 0.0F, 1.0F) * 255.0F;
            frames.pixels[3 * i + channel] = std::trunc(u8) / 255.0F;
        }
    }
    return frames;
}

} // namespace

Pipeline::Pipeline(Geometry geometry, ModuleLoader load, Tokenize tokens, EdgeVideo edges,
                   std::unique_ptr<Guardrails> guardrails, std::string default_negative_prompt)
    : geometry_(geometry), load_(std::move(load)), tokens_(std::move(tokens)),
      edges_(std::move(edges)), guardrails_(std::move(guardrails)),
      default_negative_prompt_(std::move(default_negative_prompt)), fields_(kFields) {
    fields_.back().default_value = std::string_view(default_negative_prompt_);
    validate_geometry(geometry_);
    if (!load_ || !tokens_ || !edges_ || !guardrails_) {
        throw std::invalid_argument(
            "Cosmos Transfer2.5 requires engines, preprocessing and guardrails");
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {
        internal::bind<internal::IVideoTextToVideoEdit>(*this, {fields_.data(), fields_.size()})};
}

std::unique_ptr<ITrtModule> Pipeline::load(const char* section) {
    auto module = load_(section);
    if (!module || !module->ok()) {
        throw std::runtime_error(std::string("Unable to load Cosmos Transfer2.5 stage ") + section);
    }
    module->set_timing_label(section);
    return module;
}

internal::VideoResult Pipeline::run(const internal::VideoTextToVideoEditRequest& request,
                                    internal::ConfigView config) {
    std::lock_guard guard(mutex_);
    const auto start = Clock::now();
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    const auto guidance = *internal::config_get<double>(config, fields, "guidance_scale");
    if (seed < 0 || seed > std::numeric_limits<std::uint32_t>::max() || steps < 1 || steps > 1000 ||
        !std::isfinite(guidance) || guidance < 0.0 ||
        guidance > std::numeric_limits<float>::max()) {
        throw internal::ConfigError("Cosmos Transfer2.5 seed, step count or guidance out of range");
    }
    if (request.source.frames.size() != static_cast<std::size_t>(geometry_.frames)) {
        throw std::invalid_argument("Cosmos Transfer2.5 source frame count must match the bundle");
    }
    if (!request.source.timestamps_seconds.empty() &&
        request.source.timestamps_seconds.size() != request.source.frames.size()) {
        throw std::invalid_argument("Cosmos Transfer2.5 expected one timestamp per frame");
    }
    const auto timestamps = request.source.timestamps_seconds;
    double previous_time = -std::numeric_limits<double>::infinity();
    for (const auto time : timestamps) {
        if (!std::isfinite(time) || time < previous_time) {
            throw std::invalid_argument("Cosmos Transfer2.5 timestamps must be finite and ordered");
        }
        previous_time = time;
    }
    guardrails_->check_prompt(request.prompt);
    const auto negative =
        *internal::config_get<std::string_view>(config, fields, "negative_prompt");
    if (guidance > 1.0 && !negative.empty()) {
        guardrails_->check_prompt(negative);
    }

    Geometry inference_geometry = geometry_;
    inference_geometry.height = geometry_.inference_height();
    inference_geometry.width = geometry_.inference_width();
    const Shape latent{1, 16, 1 + (geometry_.frames - 1) / 4, inference_geometry.height / 8,
                       inference_geometry.width / 8};
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    auto initial = noise(static_cast<std::size_t>(elements(latent)), rng);
    const ModuleLoader load_vae = [this](const char* section) { return load(section); };
    Clock::time_point setup;
    auto generate = [&]<typename T>() {
        std::vector<T> controls;
        {
            const auto edge_frames = edges_(request.source, geometry_);
            controls = encode_edges<T>(load_vae, inference_geometry, edge_frames, latent, rng);
        }
        std::vector<T> prompt;
        std::vector<T> negative_prompt;
        {
            const auto encoder = load("prompt.plan");
            prompt = encode_prompt<T>(*encoder, tokens_, request.prompt);
            if (guidance > 1.0) {
                negative_prompt = encode_prompt<T>(*encoder, tokens_, negative);
            }
        }
        setup = Clock::now();
        const auto velocity = load("velocity.plan");
        const auto to_float = [](T value) {
            if constexpr (std::is_same_v<T, float>) {
                return value;
            } else {
                return from_bf16(value);
            }
        };
        return sample_velocity(
            std::move(initial), static_cast<std::size_t>(steps),
            [&](std::span<const float> state, float sigma) {
                std::vector<std::uint16_t> rounded;
                Tensor state_tensor;
                if constexpr (std::is_same_v<T, float>) {
                    state_tensor = input(state, latent);
                } else {
                    rounded.resize(state.size());
                    std::ranges::transform(state, rounded.begin(), to_bf16);
                    state_tensor = input<std::uint16_t>(rounded, latent);
                }
                TensorMap tensors{
                    {"latents", std::move(state_tensor)},
                    {"controls", input<T>(controls, latent)},
                    {"sigma", input<float>(std::span(&sigma, 1), {1, 1})},
                    {"prompt_hidden_states", input<T>(prompt, {kPromptTokens, kPromptWidth})}};
                auto prediction = velocity->forward(tensors);
                auto raw = output<T>(prediction, "velocity", latent);
                std::vector<float> result(raw.size());
                std::ranges::transform(raw, result.begin(), to_float);
                if (!negative_prompt.empty()) {
                    tensors.at("prompt_hidden_states") =
                        input<T>(negative_prompt, {kPromptTokens, kPromptWidth});
                    prediction = velocity->forward(tensors);
                    raw = output<T>(prediction, "velocity", latent);
                    for (std::size_t i = 0; i < result.size(); ++i) {
                        const auto delta = static_cast<double>(result[i]) - to_float(raw[i]);
                        result[i] = static_cast<float>(std::fma(guidance, delta, result[i]));
                    }
                }
                return result;
            });
    };
    auto sampled = geometry_.fp32_compute ? generate.operator()<float>()
                                          : generate.operator()<std::uint16_t>();
    auto result = decode(load_vae, inference_geometry, std::move(sampled), latent);
    guardrails_->check_video(result);
    if (geometry_.model_height != 0) {
        result = resize_output_video(result, geometry_.height, geometry_.width);
    }
    const auto inference = Clock::now();
    const auto duration = [](auto from, auto to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    std::vector<double> result_timestamps;
    if (!timestamps.empty()) {
        result_timestamps.assign(timestamps.begin(), timestamps.end());
    }
    return {std::move(result), std::move(result_timestamps), 0, duration(start, setup),
            duration(setup, inference)};
}

} // namespace trtmc::cosmos2_5

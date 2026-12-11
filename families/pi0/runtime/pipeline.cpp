/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pi0/runtime/pipeline.h"

#include "families/pi0/runtime/request.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace trtmc::pi0 {
namespace {

// LeRobot's additive attention mask for blocked keys.
constexpr float kBlocked = -2.3819763e38F;

Tensor tensor_of(void* data, std::vector<std::int64_t> shape, DType dtype) {
    Tensor tensor;
    tensor.data = data;
    tensor.shape = std::move(shape);
    tensor.dtype = dtype;
    return tensor;
}

const Tensor& require_output(const TensorMap& outputs, const char* name, std::size_t numel) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.data == nullptr)
        throw std::runtime_error(std::string("pi0 engine did not return ") + name);
    if (found->second.numel() != numel || found->second.dtype != DType::kFloat32)
        throw std::runtime_error(
            std::string("pi0 engine returned an unexpected size or dtype for ") + name);
    return found->second;
}

void require_signature(const ITrtModule& engine, const char* name,
                       std::vector<std::int64_t> expected, DType dtype, const char* what,
                       bool output = false) {
    if (output ? !engine.has_output(name) : !engine.has_input(name))
        throw std::runtime_error(std::string("pi0 ") + what + " engine has no tensor " + name);
    if (engine.tensor_shape(name) != expected || engine.tensor_dtype(name) != dtype)
        throw std::runtime_error(std::string("pi0 ") + what + " engine tensor " + name +
                                 " does not match the runtime contract");
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> prefix, std::unique_ptr<ITrtModule> denoise,
                   PaligemmaBpeTokenizer tokenizer, RuntimeConfig config, std::string primary_task)
    : prefix_(std::move(prefix)), denoise_(std::move(denoise)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)), primary_task_(std::move(primary_task)),
      rng_(std::random_device{}()) {
    if (!prefix_ || !prefix_->ok() || !denoise_ || !denoise_->ok())
        throw std::runtime_error("pi0: invalid engine");
    if (config_.cameras.size() != 3 || config_.camera_height != 480 ||
        config_.camera_width != 640 || config_.tokens_per_image != 256 ||
        config_.prompt_tokens != 48 || config_.chunk_size != 50 || config_.state_dim != 6 ||
        config_.action_dim != 6 || config_.max_state_dim != 32 || config_.max_action_dim != 32 ||
        config_.num_inference_steps != 10 ||
        config_.prefix_tokens !=
            config_.camera_slots() * config_.tokens_per_image + config_.prompt_tokens) {
        throw std::runtime_error("pi0 runtime.json does not match its runtime contract");
    }
    const auto& cameras = config_.cameras;
    if (std::any_of(cameras.begin(), cameras.end(),
                    [](const auto& name) { return name.empty(); }) ||
        cameras[0] == cameras[1] || cameras[0] == cameras[2] || cameras[1] == cameras[2])
        throw std::runtime_error("pi0 runtime.json must declare three distinct named cameras");
    validate_engines();
}

// Both engines must agree with runtime.json and with each other on the cache they hand over.
void Pipeline::validate_engines() {
    const std::int64_t prefix = config_.prefix_tokens;
    require_signature(*prefix_, "pixel_values",
                      {config_.camera_slots(), 3, config_.camera_height, config_.camera_width},
                      DType::kFloat32, "prefix");
    require_signature(*prefix_, "token_ids", {config_.prompt_tokens}, DType::kInt32, "prefix");
    require_signature(*prefix_, "position_ids", {prefix}, DType::kInt32, "prefix");
    require_signature(*prefix_, "attention_bias", {prefix, prefix}, DType::kFloat32, "prefix");
    require_signature(*denoise_, "x_t", {config_.chunk_size, config_.max_action_dim},
                      DType::kFloat32, "denoise");
    require_signature(*denoise_, "prefix_bias", {prefix}, DType::kFloat32, "denoise");
    require_signature(*denoise_, "state", {1, config_.max_state_dim}, DType::kFloat32, "denoise");
    require_signature(*denoise_, "x_next", {config_.chunk_size, config_.max_action_dim},
                      DType::kFloat32, "denoise", true);
    for (const char* name : {"step_index", "position_offset"})
        require_signature(*denoise_, name, {1}, DType::kInt32, "denoise");
    for (const char* name : {"k_cache", "v_cache"}) {
        const auto shape = denoise_->tensor_shape(name);
        if (!denoise_->has_input(name) || !prefix_->has_output(name) ||
            shape != std::vector<std::int64_t>{18, prefix, 256} ||
            prefix_->tensor_shape(name) != shape ||
            prefix_->tensor_dtype(name) != DType::kFloat32 ||
            denoise_->tensor_dtype(name) != DType::kFloat32)
            throw std::runtime_error(std::string("pi0 prefix and denoise engines disagree on ") +
                                     name);
        cache_numel_ = static_cast<std::size_t>(shape[0] * shape[1] * shape[2]);
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesStateTextToActionChunk>(
        *this, Span<const internal::ConfigField>{kFields, std::size(kFields)})};
}

std::vector<float> Pipeline::pack_pixels(const internal::ImagesStateTextObservation& observation,
                                         std::vector<bool>& seen) const {
    const auto height = static_cast<std::size_t>(config_.camera_height);
    const auto width = static_cast<std::size_t>(config_.camera_width);
    const std::size_t plane = height * width;
    std::vector<float> pixels(static_cast<std::size_t>(config_.camera_slots()) * 3 * plane, 0.0F);

    seen.assign(config_.cameras.size(), false);
    for (const auto& named : observation.images) {
        const auto found =
            std::find(config_.cameras.begin(), config_.cameras.end(), std::string(named.name));
        if (found == config_.cameras.end())
            throw std::invalid_argument("pi0 does not accept a camera named '" +
                                        std::string(named.name) + "'");
        const auto slot = static_cast<std::size_t>(found - config_.cameras.begin());
        const auto& image = named.image;
        if (seen[slot])
            throw std::invalid_argument("duplicate pi0 camera: " + std::string(named.name));
        if (image.height != height || image.width != width || image.channels != 3)
            throw std::invalid_argument("pi0 camera '" + std::string(named.name) + "' must be " +
                                        std::to_string(height) + "x" + std::to_string(width) +
                                        "x3");
        if (image.format != internal::ImageFormat::Float32 &&
            image.format != internal::ImageFormat::UInt8)
            throw std::invalid_argument("pi0 camera format must be UInt8 or Float32");
        const bool floating = image.format == internal::ImageFormat::Float32;
        const auto required_bytes = plane * 3 * (floating ? sizeof(float) : sizeof(std::uint8_t));
        if (image.data == nullptr || image.byte_size != required_bytes)
            throw std::invalid_argument("pi0 camera has an invalid data buffer");
        seen[slot] = true;
        float* destination = pixels.data() + slot * 3 * plane;
        for (std::size_t index = 0; index < plane; ++index) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const float value =
                    floating ? static_cast<const float*>(image.data)[index * 3 + channel]
                             : static_cast<const std::uint8_t*>(image.data)[index * 3 + channel] /
                                   255.0F;
                if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                    throw std::invalid_argument("pi0 camera '" + std::string(named.name) +
                                                "' contains a pixel outside [0, 1]");
                destination[channel * plane + index] = value;
            }
        }
    }
    if (std::none_of(seen.begin(), seen.end(), [](bool present) { return present; }))
        throw std::invalid_argument("pi0 requires at least one configured camera");
    return pixels;
}

std::vector<float> Pipeline::padded_state(Span<const float> state) const {
    if (state.size() != static_cast<std::size_t>(config_.state_dim))
        throw std::invalid_argument("pi0 state must have " + std::to_string(config_.state_dim) +
                                    " values");
    std::vector<float> values(static_cast<std::size_t>(config_.max_state_dim), 0.0F);
    for (std::size_t index = 0; index < state.size(); ++index) {
        if (!std::isfinite(state[index]))
            throw std::invalid_argument("pi0 state must be finite");
        values[index] = state[index];
    }
    return values;
}

Pipeline::PrefixInputs
Pipeline::prefix_inputs(const internal::ImagesStateTextObservation& observation) const {
    if (observation.text.empty())
        throw std::invalid_argument("pi0 requires a non-empty instruction");
    PrefixInputs inputs;
    std::vector<bool> seen;
    inputs.pixels = pack_pixels(observation, seen);
    inputs.state = padded_state(observation.state);
    auto prompt =
        tokenizer_.tokenize(observation.text, static_cast<std::size_t>(config_.prompt_tokens));
    inputs.token_ids = std::move(prompt.token_ids);

    // Padded prompt tokens neither attend nor advance the position counter.
    const auto prefix = static_cast<std::size_t>(config_.prefix_tokens);
    const auto tokens_per_image = static_cast<std::size_t>(config_.tokens_per_image);
    std::vector<std::uint8_t> valid(prefix, 0);
    for (std::size_t i = 0; i < seen.size(); ++i)
        if (seen[i])
            std::fill_n(valid.begin() + i * tokens_per_image, tokens_per_image, 1);
    const auto prompt_start = static_cast<std::size_t>(config_.camera_slots()) * tokens_per_image;
    for (std::size_t index = 0; index < prompt.token_mask.size(); ++index)
        valid[prompt_start + index] = prompt.token_mask[index] != 0 ? 1 : 0;

    inputs.positions.resize(prefix);
    for (std::size_t index = 0; index < prefix; ++index) {
        inputs.real_tokens += valid[index];
        inputs.positions[index] = inputs.real_tokens - 1;
    }
    inputs.attention_bias.assign(prefix * prefix, kBlocked);
    inputs.prefix_bias.assign(prefix, kBlocked);
    for (std::size_t row = 0; row < prefix; ++row) {
        if (valid[row] == 0)
            continue;
        inputs.prefix_bias[row] = 0.0F;
        for (std::size_t column = 0; column < prefix; ++column)
            if (valid[column] != 0)
                inputs.attention_bias[row * prefix + column] = 0.0F;
    }
    return inputs;
}

std::vector<float> Pipeline::denoise(PrefixInputs& inputs, const Tensor& k_cache,
                                     const Tensor& v_cache, std::vector<float> sample) {
    for (std::int32_t step = 0; step < config_.num_inference_steps; ++step) {
        auto outputs = denoise_->forward(
            {{"x_t", tensor_of(sample.data(), {config_.chunk_size, config_.max_action_dim},
                               DType::kFloat32)},
             {"state", tensor_of(inputs.state.data(), {1, config_.max_state_dim}, DType::kFloat32)},
             {"step_index", tensor_of(&step, {1}, DType::kInt32)},
             {"position_offset", tensor_of(&inputs.real_tokens, {1}, DType::kInt32)},
             {"prefix_bias",
              tensor_of(inputs.prefix_bias.data(), {config_.prefix_tokens}, DType::kFloat32)},
             {"k_cache", k_cache},
             {"v_cache", v_cache}});
        const Tensor& next = require_output(outputs, "x_next", sample.size());
        std::memcpy(sample.data(), next.data, sample.size() * sizeof(float));
    }
    return sample;
}

internal::ImagesStateTextActionChunkResult
Pipeline::pack_actions(const std::vector<float>& sample) const {
    // Keep the leading action_dim columns. The pinned checkpoint has no normalization statistics.
    internal::ImagesStateTextActionChunkResult result;
    const auto rows = static_cast<std::size_t>(config_.chunk_size);
    const auto columns = static_cast<std::size_t>(config_.action_dim);
    const auto padded = static_cast<std::size_t>(config_.max_action_dim);
    result.actions.values.rows = rows;
    result.actions.values.columns = columns;
    result.actions.values.values.reserve(rows * columns);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            const float value = sample[row * padded + column];
            if (!std::isfinite(value))
                throw std::runtime_error("pi0 produced a non-finite action");
            result.actions.values.values.push_back(value);
        }
    }
    result.actions.schema = {"lerobot.pi0", {}, {}, "", "policy_space"};
    return result;
}

internal::ImagesStateTextActionChunkResult
Pipeline::run(const internal::ImagesStateTextToActionChunkRequest& request,
              internal::ConfigView config) {
    const auto started = std::chrono::steady_clock::now();
    const auto options = parse_options(config, static_cast<std::size_t>(config_.chunk_size) *
                                                   config_.max_action_dim);
    auto inputs = prefix_inputs(request.observation);

    auto prefix_outputs = prefix_->forward(
        {{"pixel_values",
          tensor_of(inputs.pixels.data(),
                    {config_.camera_slots(), 3, config_.camera_height, config_.camera_width},
                    DType::kFloat32)},
         {"token_ids", tensor_of(inputs.token_ids.data(), {config_.prompt_tokens}, DType::kInt32)},
         {"position_ids",
          tensor_of(inputs.positions.data(), {config_.prefix_tokens}, DType::kInt32)},
         {"attention_bias",
          tensor_of(inputs.attention_bias.data(), {config_.prefix_tokens, config_.prefix_tokens},
                    DType::kFloat32)}});
    const Tensor& k_cache = require_output(prefix_outputs, "k_cache", cache_numel_);
    const Tensor& v_cache = require_output(prefix_outputs, "v_cache", cache_numel_);

    auto result = pack_actions(denoise(
        inputs, k_cache, v_cache,
        initial_noise(
            options, static_cast<std::size_t>(config_.chunk_size) * config_.max_action_dim, rng_)));
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    return result;
}

} // namespace trtmc::pi0

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuandit/runtime/pipeline.h"

#include "families/hunyuandit/runtime/scheduler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace trtmc::hunyuandit {
namespace {

constexpr int64_t kImageSize = 1024;
constexpr int64_t kLatentSize = kImageSize / 8;
constexpr std::size_t kLatentCount = 4 * kLatentSize * kLatentSize;
constexpr int64_t kBertLength = kBertTokenCount;
constexpr int64_t kT5Length = kT5TokenCount;
constexpr int64_t kBertWidth = 1024;
constexpr int64_t kT5Width = 2048;
constexpr auto kFloat = DType::kFloat32;
constexpr auto kInt = DType::kInt32;

constexpr std::array kFields{
    internal::ConfigField{"negative_prompt", internal::ConfigKind::String, std::string_view{},
                          "Negative prompt for classifier-free guidance"},
    internal::ConfigField{"num_steps", internal::ConfigKind::I64, int64_t{25}, "DDPM steps"},
    internal::ConfigField{"guidance_scale", internal::ConfigKind::F64, 5.0,
                          "Classifier-free guidance scale"},
    internal::ConfigField{"seed", internal::ConfigKind::I64, int64_t{0}, "Noise seed"},
    internal::ConfigField{"height", internal::ConfigKind::I64, kImageSize, "Image height"},
    internal::ConfigField{"width", internal::ConfigKind::I64, kImageSize, "Image width"},
};

void require_tensor(const ITrtModule& module, const char* name, std::vector<int64_t> shape,
                    DType type, bool input) {
    const bool exists = input ? module.has_input(name) : module.has_output(name);
    if (!exists || module.tensor_shape(name) != shape || module.tensor_dtype(name) != type)
        throw std::invalid_argument(std::string("HunyuanDiT engine tensor mismatch: ") + name);
}

void require_batch_tensor(const ITrtModule& module, const char* name,
                          std::vector<int64_t> tail_shape, DType type, bool input, bool dynamic) {
    const bool exists = input ? module.has_input(name) : module.has_output(name);
    const auto shape = exists ? module.tensor_shape(name) : std::vector<int64_t>{};
    if (!exists || module.tensor_dtype(name) != type || shape.size() != tail_shape.size() + 1)
        throw std::invalid_argument(std::string("HunyuanDiT engine tensor mismatch: ") + name);
    for (std::size_t i = 0; i < tail_shape.size(); ++i) {
        if (shape[i + 1] != tail_shape[i])
            throw std::invalid_argument(std::string("HunyuanDiT engine tensor mismatch: ") + name);
    }
    if (!dynamic) {
        if (shape[0] != 1)
            throw std::invalid_argument(std::string("HunyuanDiT engine tensor mismatch: ") + name);
        return;
    }
    if (input) {
        const auto min_shape = module.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
        const auto max_shape = module.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
        if (min_shape.empty() || max_shape.empty() || min_shape[0] > 1 || max_shape[0] < 2)
            throw std::invalid_argument(
                std::string("HunyuanDiT dynamic transformer profile must cover batch [1, 2]: ") +
                name);
    }
}

std::vector<float> run_engine(ITrtModule& module, const TensorMap& inputs, const char* name,
                              std::size_t count) {
    const auto result = module.forward(inputs);
    const auto found = result.find(name);
    if (found == result.end() || found->second.dtype != kFloat || found->second.numel() != count ||
        found->second.data == nullptr)
        throw std::runtime_error(std::string("HunyuanDiT engine did not return ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> output(data, data + count);
    if (std::any_of(output.begin(), output.end(), [](float v) { return !std::isfinite(v); }))
        throw std::runtime_error(std::string("HunyuanDiT engine returned nonfinite ") + name);
    return output;
}

// Box-Muller pairs from MT19937 integers, with open-interval uniforms. The
// mapping is reproducible independently of a standard library's normal_distribution.
std::vector<float> noise(std::mt19937& rng) {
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

std::vector<float> run_encoder(ITrtModule& module, TokenizedPrompt& tokens, int64_t length,
                               int64_t width) {
    return run_engine(module,
                      {{"input_ids", {tokens.ids.data(), {1, length}, kInt}},
                       {"attention_mask", {tokens.mask.data(), {1, length}, kInt}}},
                      "text_embeddings", static_cast<std::size_t>(length * width));
}

} // namespace

Pipeline::Pipeline(const ModuleLoader& load, std::unique_ptr<ITokenizer> bert_tokenizer,
                   T5Tokenizer t5_tokenizer)
    : bert_tokenizer_(std::move(bert_tokenizer)), t5_tokenizer_(std::move(t5_tokenizer)),
      bert_(load("text_encoder.plan")), t5_(load("text_encoder_2.plan")),
      transformer_(load("transformer.plan")), vae_(load("vae.plan")) {
    require_tensor(*bert_, "input_ids", {1, kBertLength}, kInt, true);
    require_tensor(*bert_, "attention_mask", {1, kBertLength}, kInt, true);
    require_tensor(*bert_, "text_embeddings", {1, kBertLength, kBertWidth}, kFloat, false);
    require_tensor(*t5_, "input_ids", {1, kT5Length}, kInt, true);
    require_tensor(*t5_, "attention_mask", {1, kT5Length}, kInt, true);
    require_tensor(*t5_, "text_embeddings", {1, kT5Length, kT5Width}, kFloat, false);
    batched_cfg_ = transformer_->has_input("latents") && transformer_->input_is_dynamic("latents");
    require_batch_tensor(*transformer_, "latents", {4, kLatentSize, kLatentSize}, kFloat, true,
                         batched_cfg_);
    require_batch_tensor(*transformer_, "bert", {kBertLength, kBertWidth}, kFloat, true,
                         batched_cfg_);
    require_batch_tensor(*transformer_, "t5", {kT5Length, kT5Width}, kFloat, true, batched_cfg_);
    require_batch_tensor(*transformer_, "text_mask", {kBertLength + kT5Length, 1}, kInt, true,
                         batched_cfg_);
    require_tensor(*transformer_, "timestep", {1}, kInt, true);
    require_batch_tensor(*transformer_, "velocity", {4, kLatentSize, kLatentSize}, kFloat, false,
                         batched_cfg_);
    require_tensor(*vae_, "latents", {1, 4, kLatentSize, kLatentSize}, kFloat, true);
    require_tensor(*vae_, "image", {1, 3, kImageSize, kImageSize}, kFloat, false);
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {kFields.data(), kFields.size()})};
}

Pipeline::Encoded Pipeline::encode(const std::string& text) {
    auto bert = bert_tokenizer_->encode_padded(text);
    auto t5 = t5_tokenizer_.encode_padded(text, kT5TokenCount);
    Encoded result{
        run_encoder(*bert_, bert, kBertLength, kBertWidth),
        run_encoder(*t5_, t5, kT5Length, kT5Width),
        std::move(bert.mask),
    };
    result.mask.insert(result.mask.end(), t5.mask.begin(), t5.mask.end());
    return result;
}

std::vector<float> Pipeline::denoise(std::vector<float>& latents, Encoded& text,
                                     std::int32_t timestep) {
    return run_engine(*transformer_,
                      {{"latents", {latents.data(), {1, 4, kLatentSize, kLatentSize}, kFloat}},
                       {"bert", {text.bert.data(), {1, kBertLength, kBertWidth}, kFloat}},
                       {"t5", {text.t5.data(), {1, kT5Length, kT5Width}, kFloat}},
                       {"text_mask", {text.mask.data(), {1, kBertLength + kT5Length, 1}, kInt}},
                       {"timestep", {&timestep, {1}, kInt}}},
                      "velocity", kLatentCount);
}

std::vector<float> Pipeline::denoise_cfg(std::vector<float>& latents, Encoded& batched_text,
                                         std::int32_t timestep) {
    std::vector<float> paired_latents;
    paired_latents.reserve(2 * kLatentCount);
    paired_latents.insert(paired_latents.end(), latents.begin(), latents.end());
    paired_latents.insert(paired_latents.end(), latents.begin(), latents.end());
    return run_engine(
        *transformer_,
        {{"latents", {paired_latents.data(), {2, 4, kLatentSize, kLatentSize}, kFloat}},
         {"bert", {batched_text.bert.data(), {2, kBertLength, kBertWidth}, kFloat}},
         {"t5", {batched_text.t5.data(), {2, kT5Length, kT5Width}, kFloat}},
         {"text_mask", {batched_text.mask.data(), {2, kBertLength + kT5Length, 1}, kInt}},
         {"timestep", {&timestep, {1}, kInt}}},
        "velocity", 2 * kLatentCount);
}

internal::ImageResult Pipeline::decode(std::vector<float>& latents) {
    for (float& value : latents)
        value /= 0.13025F;
    constexpr auto pixels = static_cast<std::size_t>(kImageSize * kImageSize);
    const auto image =
        run_engine(*vae_, {{"latents", {latents.data(), {1, 4, kLatentSize, kLatentSize}, kFloat}}},
                   "image", 3 * pixels);
    internal::ImageResult result;
    result.height = kImageSize;
    result.width = kImageSize;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels.resize(3 * pixels);
    for (std::size_t p = 0; p < pixels; ++p)
        for (std::size_t c = 0; c < 3; ++c) {
            const float value = std::clamp(image[c * pixels + p] * 0.5F + 0.5F, 0.0F, 1.0F);
            result.pixels[p * 3 + c] = value;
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
    if (steps < 1 || steps > 999 || !std::isfinite(scale) || scale < 0.0 || scale > 100.0 ||
        seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Invalid HunyuanDiT step count, guidance scale or noise seed");
    if (*internal::config_get<int64_t>(config, fields, "height") != kImageSize ||
        *internal::config_get<int64_t>(config, fields, "width") != kImageSize)
        throw std::invalid_argument("HunyuanDiT is built for 1024x1024 images");
    const auto negative_text =
        *internal::config_get<std::string_view>(config, fields, "negative_prompt");

    if (request.prompt.size() > kMaxPromptBytes ||
        (scale > 1.0 && negative_text.size() > kMaxPromptBytes))
        throw std::invalid_argument("HunyuanDiT prompts must be at most 64 KiB");

    // The step-noise stream is independent of whether the caller provides initial noise.
    std::mt19937 initial_rng(static_cast<std::uint32_t>(seed));
    std::mt19937 step_rng(static_cast<std::uint32_t>(seed) ^ 0x9e3779b9U);
    std::vector<float> latents;
    if (request.initial_latents.empty()) {
        latents = noise(initial_rng);
    } else {
        if (request.initial_latents.size() != kLatentCount ||
            std::any_of(request.initial_latents.begin(), request.initial_latents.end(),
                        [](float value) { return !std::isfinite(value); }))
            throw std::invalid_argument(
                "HunyuanDiT replay requires 4x128x128 finite float32 latents");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto positive = encode(std::string(request.prompt));
    Encoded negative;
    Encoded batched;
    const bool use_batched_cfg = scale > 1.0 && batched_cfg_;
    if (scale > 1.0) {
        negative = encode(std::string(negative_text));
        if (use_batched_cfg) {
            batched.bert.reserve(positive.bert.size() + negative.bert.size());
            batched.bert.insert(batched.bert.end(), positive.bert.begin(), positive.bert.end());
            batched.bert.insert(batched.bert.end(), negative.bert.begin(), negative.bert.end());
            batched.t5.reserve(positive.t5.size() + negative.t5.size());
            batched.t5.insert(batched.t5.end(), positive.t5.begin(), positive.t5.end());
            batched.t5.insert(batched.t5.end(), negative.t5.begin(), negative.t5.end());
            batched.mask.reserve(positive.mask.size() + negative.mask.size());
            batched.mask.insert(batched.mask.end(), positive.mask.begin(), positive.mask.end());
            batched.mask.insert(batched.mask.end(), negative.mask.begin(), negative.mask.end());
        }
    }

    for (const auto& step : make_schedule(static_cast<std::int32_t>(steps))) {
        std::vector<float> velocity;
        if (use_batched_cfg) {
            auto paired = denoise_cfg(latents, batched, step.timestep);
            velocity.resize(kLatentCount);
            for (std::size_t i = 0; i < kLatentCount; ++i)
                velocity[i] = classifier_free_guidance(paired[kLatentCount + i], paired[i],
                                                       static_cast<float>(scale));
        } else {
            velocity = denoise(latents, positive, step.timestep);
            if (scale > 1.0) {
                auto baseline = denoise(latents, negative, step.timestep);
                for (std::size_t i = 0; i < velocity.size(); ++i)
                    velocity[i] = classifier_free_guidance(baseline[i], velocity[i],
                                                           static_cast<float>(scale));
            }
        }
        const auto innovation = noise(step_rng);
        for (std::size_t i = 0; i < latents.size(); ++i)
            latents[i] = step.apply_bf16(latents[i], velocity[i], innovation[i]);
    }
    return decode(latents);
}

} // namespace trtmc::hunyuandit

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dit/runtime/pipeline.h"

#include "families/dit/runtime/scheduler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::dit {
namespace {

constexpr auto kFloat = DType::kFloat32;
constexpr auto kInt = DType::kInt32;
constexpr double kMaxGuidanceScale = 100.0;

struct BindingSpec {
    const char* name;
    std::vector<std::int64_t> shape;
    DType dtype;
};

std::int64_t default_step_count(const SchedulerParams& sched) {
    std::int32_t candidate = std::min<std::int32_t>(50, sched.num_train_timesteps);
    while (candidate > 1) {
        const std::int32_t ratio = sched.num_train_timesteps / candidate;
        const std::int64_t top =
            static_cast<std::int64_t>(candidate - 1) * static_cast<std::int64_t>(ratio) +
            static_cast<std::int64_t>(sched.steps_offset);
        if (ratio >= 1 && top < static_cast<std::int64_t>(sched.num_train_timesteps))
            break;
        --candidate;
    }
    (void)build_ddim_timesteps(sched, candidate);
    return static_cast<std::int64_t>(candidate);
}

std::array<internal::ConfigField, 6> make_fields(const RuntimeMetadata& meta) {
    return {
        internal::ConfigField{"num_steps", internal::ConfigKind::I64,
                              default_step_count(meta.scheduler), "DDIM denoising steps"},
        internal::ConfigField{"guidance_scale", internal::ConfigKind::F64, 4.0,
                              "Classifier-free guidance scale (>= 1.0)"},
        internal::ConfigField{"seed", internal::ConfigKind::I64, std::int64_t{0},
                              "Deterministic Box-Muller initial latent seed"},
        internal::ConfigField{"height", internal::ConfigKind::I64,
                              static_cast<std::int64_t>(meta.image_size), "Output image height"},
        internal::ConfigField{"width", internal::ConfigKind::I64,
                              static_cast<std::int64_t>(meta.image_size), "Output image width"},
        internal::ConfigField{"class_id", internal::ConfigKind::I64, std::nullopt,
                              "Optional ImageNet class index (0..num_classes-1)"},
    };
}

void validate_module_bindings(const ITrtModule& module, const char* component,
                              const std::vector<BindingSpec>& expected_inputs,
                              const std::vector<BindingSpec>& expected_outputs) {
    if (module.input_info().size() != expected_inputs.size()) {
        throw std::invalid_argument(std::string("DiT ") + component +
                                    " engine has unexpected input tensor count");
    }
    if (module.output_info().size() != expected_outputs.size()) {
        throw std::invalid_argument(std::string("DiT ") + component +
                                    " engine has unexpected output tensor count");
    }
    for (const auto& spec : expected_inputs) {
        if (!module.has_input(spec.name) || module.input_is_dynamic(spec.name) ||
            module.tensor_shape(spec.name) != spec.shape ||
            module.tensor_dtype(spec.name) != spec.dtype) {
            throw std::invalid_argument(std::string("DiT ") + component +
                                        " engine input mismatch: " + spec.name);
        }
    }
    for (const auto& spec : expected_outputs) {
        if (!module.has_output(spec.name) || module.tensor_shape(spec.name) != spec.shape ||
            module.tensor_dtype(spec.name) != spec.dtype) {
            throw std::invalid_argument(std::string("DiT ") + component +
                                        " engine output mismatch: " + spec.name);
        }
    }
}

std::vector<float> forward_checked(ITrtModule& module, const TensorMap& inputs,
                                   const char* out_name,
                                   const std::vector<std::int64_t>& expected_shape,
                                   std::size_t expected_count) {
    const auto outputs = module.forward(inputs);
    const auto it = outputs.find(out_name);
    if (it == outputs.end() || it->second.dtype != kFloat || it->second.shape != expected_shape ||
        it->second.numel() != expected_count || it->second.data == nullptr) {
        throw std::runtime_error(std::string("DiT engine output missing or malformed: ") +
                                 out_name);
    }
    const auto* ptr = static_cast<const float*>(it->second.data);
    std::vector<float> values(ptr, ptr + expected_count);
    if (std::any_of(values.begin(), values.end(), [](float v) { return !std::isfinite(v); }))
        throw std::runtime_error(std::string("DiT engine returned non-finite tensor: ") + out_name);
    return values;
}

} // namespace

Pipeline::Pipeline(RuntimeMetadata metadata, const ModuleLoader& load)
    : meta_(std::move(metadata)), fields_(make_fields(meta_)),
      transformer_(load("transformer.plan")), vae_(load("vae.plan")) {
    const std::vector<std::int64_t> latent_shape{1, meta_.latent_channels, meta_.latent_size,
                                                 meta_.latent_size};
    const std::vector<std::int64_t> scalar_shape{1};
    const std::vector<std::int64_t> image_shape{1, 3, meta_.image_size, meta_.image_size};

    validate_module_bindings(*transformer_, "transformer",
                             {{"latents", latent_shape, kFloat},
                              {"timestep", scalar_shape, kInt},
                              {"class_labels", scalar_shape, kInt}},
                             {{"epsilon", latent_shape, kFloat}});
    validate_module_bindings(*vae_, "vae", {{"latents", latent_shape, kFloat}},
                             {{"image", image_shape, kFloat}});
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields_.data(), fields_.size()})};
}

std::vector<float> Pipeline::predict_epsilon(const std::vector<float>& latents,
                                             std::int32_t timestep, std::int32_t class_label) {
    const std::vector<std::int64_t> latent_shape{1, meta_.latent_channels, meta_.latent_size,
                                                 meta_.latent_size};
    return forward_checked(
        *transformer_,
        {
            {"latents", {const_cast<float*>(latents.data()), latent_shape, kFloat}},
            {"timestep", {&timestep, {1}, kInt}},
            {"class_labels", {&class_label, {1}, kInt}},
        },
        "epsilon", latent_shape, meta_.latent_element_count());
}

internal::ImageResult Pipeline::decode_latents(std::vector<float>& latents) {
    constexpr double kMaxFloat = static_cast<double>(std::numeric_limits<float>::max());
    for (float& v : latents) {
        const double scaled = static_cast<double>(v) / meta_.vae_scaling_factor;
        if (!std::isfinite(scaled) || std::fabs(scaled) > kMaxFloat)
            throw std::runtime_error("DiT scaled latent overflowed float32 before VAE decode");
        v = static_cast<float>(scaled);
        if (!std::isfinite(v))
            throw std::runtime_error("DiT scaled latent is non-finite before VAE decode");
    }

    const std::vector<std::int64_t> latent_shape{1, meta_.latent_channels, meta_.latent_size,
                                                 meta_.latent_size};
    const std::vector<std::int64_t> image_shape{1, 3, meta_.image_size, meta_.image_size};
    const std::size_t pixels = meta_.image_pixel_count();
    const auto chw = forward_checked(*vae_, {{"latents", {latents.data(), latent_shape, kFloat}}},
                                     "image", image_shape, 3U * pixels);

    internal::ImageResult out;
    out.height = meta_.image_size;
    out.width = meta_.image_size;
    out.channels = 3;
    out.num_frames = 1;
    out.pixels.resize(3U * pixels);
    for (std::size_t p = 0; p < pixels; ++p) {
        for (std::size_t c = 0; c < 3U; ++c) {
            const float sample = std::clamp(chw[c * pixels + p] * 0.5F + 0.5F, 0.0F, 1.0F);
            out.pixels[p * 3U + c] = sample;
        }
    }
    return out;
}

internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);

    const auto num_steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    const auto guidance_scale = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    const auto height = *internal::config_get<std::int64_t>(config, fields, "height");
    const auto width = *internal::config_get<std::int64_t>(config, fields, "width");
    const auto explicit_class_id = internal::config_get<std::int64_t>(config, fields, "class_id");

    if (height != meta_.image_size || width != meta_.image_size)
        throw std::invalid_argument("DiT bundle supports only its configured square image_size");
    if (num_steps < 1 || num_steps > meta_.scheduler.num_train_timesteps)
        throw std::invalid_argument("DiT num_steps must lie in [1, num_train_timesteps]");
    if (!std::isfinite(guidance_scale) || guidance_scale < 1.0 ||
        guidance_scale > kMaxGuidanceScale)
        throw std::invalid_argument("DiT guidance_scale must be finite and in [1.0, 100.0]");
    if (seed < 0 || seed > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
        throw std::invalid_argument("DiT seed must lie in [0, 4294967295]");

    const std::int32_t class_id = resolve_class_id(meta_, request.prompt, explicit_class_id);
    const std::int32_t steps_i32 = static_cast<std::int32_t>(num_steps);
    const auto timesteps = build_ddim_timesteps(meta_.scheduler, steps_i32);

    const std::size_t latent_count = meta_.latent_element_count();
    std::vector<float> latents;
    if (request.initial_latents.empty()) {
        latents = box_muller_latents(static_cast<std::uint32_t>(seed), latent_count);
    } else {
        if (request.initial_latents.size() != latent_count ||
            std::any_of(request.initial_latents.begin(), request.initial_latents.end(),
                        [](float v) { return !std::isfinite(v); })) {
            throw std::invalid_argument(
                "DiT initial_latents must match the bundle's finite float32 latent shape");
        }
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
    }

    const std::int32_t null_class_id = meta_.num_classes;
    std::lock_guard<std::mutex> lock(mutex_);
    for (const std::int32_t t : timesteps) {
        auto eps = predict_epsilon(latents, t, class_id);
        if (guidance_scale > 1.0) {
            const auto uncond_eps = predict_epsilon(latents, t, null_class_id);
            for (std::size_t i = 0; i < eps.size(); ++i)
                eps[i] = apply_cfg(uncond_eps[i], eps[i], guidance_scale);
        }
        apply_ddim_step(meta_.scheduler, steps_i32, t, eps, latents);
    }
    return decode_latents(latents);
}

} // namespace trtmc::dit

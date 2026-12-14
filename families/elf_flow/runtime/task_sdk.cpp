/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/elf_flow/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace trtmc {
namespace {
using internal::ConfigField;
using internal::ConfigKind;
constexpr std::int32_t kMaxIntervals = 1024;

const ConfigField generation_fields[]{
    {"max_new_tokens", ConfigKind::I64, std::int64_t{0},
     "Output cap; a nonpositive value selects the loaded profile default."},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "A negative value selects the tokenizer EOS."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Sampling seed; negative values use the family default of 42."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Choose auto, conditional or unconditional to check the requested input mode."},
    {"num_steps", ConfigKind::I64, std::int64_t{-1},
     "Up to 1024 sampling intervals. An explicit schedule supplies its own interval count."},
    {"guidance_scale", ConfigKind::F64, -1.0,
     "ELF self-conditioning guidance; nonpositive uses the profile default."},
    {"cfg_scale", ConfigKind::F64, -1.0,
     "Classifier-free guidance; nonpositive uses the profile default."},
    {"sde_gamma", ConfigKind::F64, -1.0, "SDE noise strength; zero selects ODE sampling."},
    {"sampling_steps", ConfigKind::F64List, std::nullopt,
     "Ordered schedule of at most 1025 points including the first and last timestep."},
};
const ConfigField step_fields[]{
    {"self_cond_cfg_scale", ConfigKind::F64, 1.0,
     "Self-conditioning guidance for one model evaluation."},
};

float as_float(double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw internal::ConfigError("ELF controls must be finite FP32 values");
    const auto narrowed = static_cast<float>(value);
    if (value != 0.0 && narrowed == 0)
        throw internal::ConfigError("ELF control underflows FP32");
    return narrowed;
}
void validate_mode(internal::ConfigView options, bool conditioned) {
    const auto mode =
        *internal::config_get<std::string_view>(options, generation_fields, "generation_mode");
    if (mode != "auto" && mode != (conditioned ? "conditional" : "unconditional"))
        throw internal::ConfigError("ELF generation mode disagrees with request inputs");
}
TextGenerationConfig settings(internal::ConfigView options) {
    internal::validate_config(generation_fields, options);
    const auto integer = [&](const char* key) {
        const auto x = *internal::config_get<std::int64_t>(options, generation_fields, key);
        if (x < INT32_MIN || x > INT32_MAX)
            throw internal::ConfigError("ELF integer option exceeds int32");
        return static_cast<std::int32_t>(x);
    };
    const auto number = [&](const char* key) {
        return as_float(*internal::config_get<double>(options, generation_fields, key));
    };
    TextGenerationConfig c;
    c.max_new_tokens = integer("max_new_tokens");
    c.eos_token_id = integer("eos_token_id");
    c.seed = integer("seed");
    c.num_steps = integer("num_steps");
    c.guidance_scale = number("guidance_scale");
    c.cfg_scale = number("cfg_scale");
    c.sde_gamma = number("sde_gamma");
    const auto schedule =
        internal::config_get<Span<const double>>(options, generation_fields, "sampling_steps");
    if (schedule && !schedule->empty()) {
        if (!schedule->data() ||
            reinterpret_cast<std::uintptr_t>(schedule->data()) % alignof(double) ||
            schedule->size() < 2 || schedule->size() > kMaxIntervals + 1U)
            throw internal::ConfigError("ELF requires 2 to 1025 aligned sampling timesteps");
        c.sampling_steps.reserve(schedule->size());
        for (const double t : *schedule)
            c.sampling_steps.push_back(as_float(t));
        if (!std::is_sorted(c.sampling_steps.begin(), c.sampling_steps.end()))
            throw internal::ConfigError("ELF sampling timesteps must be nondecreasing");
    } else if (c.num_steps > kMaxIntervals) {
        throw internal::ConfigError("ELF sampling is limited to 1024 intervals");
    }
    return c;
}
std::vector<float> copy_floats(Span<const float> src, std::size_t expected) {
    if (src.size() != expected ||
        (expected &&
         (!src.data() || reinterpret_cast<std::uintptr_t>(src.data()) % alignof(float))))
        throw std::invalid_argument("ELF invalid latent buffer shape or storage");
    if (!std::all_of(src.begin(), src.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("ELF latent inputs must be finite");
    return expected ? std::vector<float>(src.begin(), src.end()) : std::vector<float>{};
}
std::string own_text(std::string_view text) {
    if (text.size() > 256 * 1024 || (!text.empty() && !text.data()))
        throw std::invalid_argument("ELF requires valid text up to 256 KiB");
    return std::string(text);
}
} // namespace

std::vector<internal::TaskInstance> ElfFlowPipeline::task_bindings() {
    std::vector<internal::TaskInstance> bound{
        internal::bind<internal::ILatentDenoisingStep>(*this, step_fields),
        internal::bind<internal::ILatentToTokenLogits>(*this, step_fields)};
    if (tokenizer_) {
        bound.push_back(
            internal::bind<internal::IUnconditionalTextGeneration>(*this, generation_fields));
        bound.push_back(
            internal::bind<internal::ILatentConditionedTextGeneration>(*this, generation_fields));
        bound.push_back(internal::bind<internal::ILatentReplayToText>(*this, generation_fields));
        if (text_encoder_)
            bound.push_back(
                internal::bind<internal::IConditionalTextGeneration>(*this, generation_fields));
    }
    return bound;
}

TextResult ElfFlowPipeline::run(internal::ConfigView config) {
    auto c = settings(config);
    if (c.eos_token_id >= vocab_size_)
        throw internal::ConfigError("ELF EOS is outside the vocabulary");
    validate_mode(config, false);
    return generate("", c);
}
TextResult ElfFlowPipeline::run(const internal::ConditionalTextGenerationRequest& req,
                                internal::ConfigView config) {
    auto c = settings(config);
    if (c.eos_token_id >= vocab_size_)
        throw internal::ConfigError("ELF EOS is outside the vocabulary");
    validate_mode(config, true);
    if (const auto* text = std::get_if<std::string_view>(&req.source)) {
        if (text->empty())
            throw std::invalid_argument(
                "ELF conditional generation requires source text or token IDs");
        return generate(own_text(*text), c);
    }
    const auto ids = std::get<Span<const std::int32_t>>(req.source);
    if (!text_encoder_ || !tokenizer_ || ids.empty() || !ids.data() ||
        reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::int32_t) ||
        ids.size() > 256 * 1024)
        throw std::invalid_argument("ELF requires a nonempty tokenized source and encoder");
    if (std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= vocab_size_; }))
        throw std::invalid_argument("ELF source token outside the vocabulary");
    const std::vector<std::int32_t> encoded(ids.begin(), ids.end());
    const auto cond = condition_from_tokens(encoded, resolve_eos_token_id(c));
    c.condition_latents = cond.latents;
    c.condition_mask = cond.mask;
    return generate("", c);
}

TextResult ElfFlowPipeline::generate_replay(Span<const float> condition, Span<const float> mask,
                                            Span<const float> initial, Span<const float> noises,
                                            std::string_view prompt, internal::ConfigView options) {
    auto c = settings(options);
    if (c.eos_token_id >= vocab_size_)
        throw internal::ConfigError("ELF EOS is outside the vocabulary");
    const auto n = static_cast<std::size_t>(max_length_) * text_dim_;
    const auto text = own_text(prompt);
    if (!condition.empty() || !mask.empty()) {
        c.condition_latents = copy_floats(condition, n);
        c.condition_mask = copy_floats(mask, static_cast<std::size_t>(max_length_));
        const auto& weights = c.condition_mask;
        if (std::any_of(weights.begin(), weights.end(), [](float w) { return w < 0; }) ||
            !std::is_partitioned(weights.begin(), weights.end(), [](float w) { return w > 0; }))
            throw std::invalid_argument("ELF condition mask must mark a contiguous leading prefix");
    }
    const bool has_condition =
        c.condition_mask.empty() ? !text.empty() : has_active_condition(c.condition_mask);
    validate_mode(options, has_condition);
    if (!initial.empty())
        c.initial_latents = copy_floats(initial, n);
    if (!noises.empty()) {
        const auto sampling = resolve_sampling_options(c, has_condition);
        if (sampling.sde_gamma <= 0.0F)
            throw internal::ConfigError("ELF replay noise requires positive SDE gamma");
        const auto intervals = c.sampling_steps.empty()
                                   ? static_cast<std::size_t>(sampling.num_steps)
                                   : c.sampling_steps.size() - 1;
        if (noises.size() % n || noises.size() / n != intervals - 1)
            throw std::invalid_argument("ELF SDE noise count disagrees with the sampling schedule");
        c.sde_noises = copy_floats(noises, noises.size());
    }
    return generate(text, c);
}
TextResult ElfFlowPipeline::run(const internal::LatentConditionedTextGenerationRequest& r,
                                internal::ConfigView c) {
    if (r.condition_latents.empty() || r.condition_mask.empty())
        throw std::invalid_argument("ELF raw condition requires latents and mask");
    return generate_replay(r.condition_latents, r.condition_mask, r.initial_latents, r.sde_noises,
                           r.prompt, c);
}
TextResult ElfFlowPipeline::run(const internal::LatentReplayToTextRequest& r,
                                internal::ConfigView c) {
    if (r.initial_latents.empty() && r.sde_noises.empty())
        throw std::invalid_argument("ELF replay requires initial latents or SDE noise");
    return generate_replay({}, {}, r.initial_latents, r.sde_noises, r.prompt, c);
}

internal::FloatMatrix ElfFlowPipeline::run_latent_step(internal::FloatMatrixView latent,
                                                       internal::FloatMatrixView self,
                                                       double timestep, bool decode,
                                                       internal::ConfigView c) {
    internal::validate_config(step_fields, c);
    const auto guidance =
        as_float(*internal::config_get<double>(c, step_fields, "self_cond_cfg_scale"));
    const float time = as_float(timestep);
    const auto n = static_cast<std::size_t>(max_length_) * text_dim_;
    std::vector<float> packed;
    if (!latent.rows && !latent.columns) {
        if (!self.values.empty() || self.rows || self.columns)
            throw std::invalid_argument("self-condition must be omitted for packed ELF input");
        packed = copy_floats(latent.values, static_cast<std::size_t>(max_length_) * input_dim_);
    } else {
        if (latent.rows != static_cast<std::size_t>(max_length_) ||
            latent.columns != static_cast<std::size_t>(text_dim_))
            throw std::invalid_argument(
                "ELF expects [position,latent_channel] at the bundle profile");
        const auto z = copy_floats(latent.values, n);
        if (self.values.empty() && !self.rows && !self.columns) {
            packed = build_model_latent(z, std::vector<float>(n));
        } else {
            if (input_dim_ == text_dim_ || self.rows != latent.rows ||
                self.columns != latent.columns)
                throw std::invalid_argument(
                    "ELF self-conditioning does not match the bundle layout");
            packed = build_model_latent(z, copy_floats(self.values, n));
        }
    }
    auto out = forward_model(packed, time, guidance, decode);
    const auto cols = decode ? vocab_size_ : text_dim_;
    if (cols < 1 || out.row_dim != cols ||
        out.data.size() != static_cast<std::size_t>(max_length_) * cols)
        throw std::runtime_error("ELF output disagrees with the bundle dimensions");
    return {std::move(out.data), static_cast<std::uint64_t>(max_length_),
            static_cast<std::uint64_t>(cols)};
}
internal::DenoisedLatentsResult ElfFlowPipeline::run(const internal::LatentDenoisingStepRequest& r,
                                                     internal::ConfigView c) {
    return {run_latent_step(r.latents, r.self_condition, r.timestep, false, c)};
}
internal::LatentTokenLogitsResult
ElfFlowPipeline::run(const internal::LatentToTokenLogitsRequest& r, internal::ConfigView c) {
    return {run_latent_step(r.latents, r.self_condition, r.timestep, true, c), {}};
}
} // namespace trtmc

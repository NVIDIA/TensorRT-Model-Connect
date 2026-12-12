/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/pipeline.h"

#include "families/kandinsky6/runtime/image_io.h"
#include "families/kandinsky6/runtime/json_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::kandinsky6 {
namespace {

using Clock = std::chrono::steady_clock;

void require_io_counts(const ITrtModule& mod, const std::string& plan_name, std::size_t n_inputs,
                       std::size_t n_outputs) {
    if (mod.input_info().size() != n_inputs || mod.output_info().size() != n_outputs) {
        throw std::runtime_error("kandinsky6 engine binding count mismatch in " + plan_name);
    }
}

void require_io(const ITrtModule& mod, const std::string& name, bool is_input, DType dtype,
                const std::vector<std::int64_t>& expected_shape, std::int64_t dyn_min = 0,
                std::int64_t dyn_max = 0) {
    const bool present = is_input ? mod.has_input(name) : mod.has_output(name);
    if (!present || mod.tensor_dtype(name) != dtype)
        throw std::runtime_error("kandinsky6 engine tensor missing or wrong dtype: " + name);
    const auto actual = mod.tensor_shape(name);
    if (actual.size() != expected_shape.size())
        throw std::runtime_error("kandinsky6 engine tensor rank mismatch: " + name);
    bool expects_dyn = false;
    for (std::size_t i = 0; i < expected_shape.size(); ++i) {
        if (expected_shape[i] == -1) {
            expects_dyn = true;
            if (actual[i] != -1 && (actual[i] < dyn_min || actual[i] > dyn_max)) {
                throw std::runtime_error("kandinsky6 dynamic tensor shape outside [min, max]: " +
                                         name);
            }
            if (!is_input && actual[i] != -1 && actual[i] != dyn_max) {
                throw std::runtime_error("kandinsky6 dynamic output buffer not sized for max: " +
                                         name);
            }
        } else if (actual[i] != expected_shape[i]) {
            throw std::runtime_error("kandinsky6 engine tensor shape mismatch: " + name);
        }
    }
    if (is_input && mod.input_is_dynamic(name) != expects_dyn)
        throw std::runtime_error("kandinsky6 engine dynamic-input flag mismatch: " + name);
}

void require_dynamic_profile(const ITrtModule& mod, const std::string& name,
                             const std::vector<std::int64_t>& min_shape,
                             const std::vector<std::int64_t>& max_shape) {
    if (mod.optimization_profile_count() < 1)
        throw std::runtime_error("kandinsky6 dynamic engine missing optimization profile: " + name);
    const std::int32_t pidx = mod.profile_idx();
    const auto p_min = mod.input_profile_shape(name, pidx, ProfileShapeSelector::kMin);
    const auto p_opt = mod.input_profile_shape(name, pidx, ProfileShapeSelector::kOpt);
    const auto p_max = mod.input_profile_shape(name, pidx, ProfileShapeSelector::kMax);
    if (p_min.size() != min_shape.size() || p_opt.size() != min_shape.size() ||
        p_max.size() != max_shape.size()) {
        throw std::runtime_error("kandinsky6 profile rank mismatch: " + name);
    }
    for (std::size_t i = 0; i < min_shape.size(); ++i) {
        if (p_min[i] != min_shape[i] || p_max[i] != max_shape[i] || p_opt[i] < p_min[i] ||
            p_opt[i] > p_max[i]) {
            throw std::runtime_error("kandinsky6 profile bounds do not match exact [min, max]: " +
                                     name);
        }
    }
}

std::size_t checked_numel(const std::vector<std::int64_t>& expected_shape) {
    std::size_t total = 1;
    for (const auto d : expected_shape) {
        if (d <= 0)
            throw std::runtime_error("kandinsky6 expected positive output dimension");
        total *= static_cast<std::size_t>(d);
    }
    return total;
}

std::vector<std::uint16_t> copy_bf16(const TensorMap& outputs, const std::string& name,
                                     const std::vector<std::int64_t>& expected_shape) {
    const std::size_t expected_count = checked_numel(expected_shape);
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.dtype != DType::kBFloat16 ||
        it->second.shape != expected_shape || it->second.numel() != expected_count ||
        it->second.data == nullptr) {
        throw std::runtime_error("kandinsky6 BF16 output shape/dtype mismatch: " + name);
    }
    const auto* ptr = static_cast<const std::uint16_t*>(it->second.data);
    for (std::size_t i = 0; i < expected_count; ++i) {
        if (!std::isfinite(bf16_to_float(ptr[i])))
            throw std::runtime_error("kandinsky6 produced non-finite BF16 value in " + name);
    }
    return std::vector<std::uint16_t>(ptr, ptr + expected_count);
}

std::vector<float> copy_f32(const TensorMap& outputs, const std::string& name,
                            const std::vector<std::int64_t>& expected_shape) {
    const std::size_t expected_count = checked_numel(expected_shape);
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.dtype != DType::kFloat32 ||
        it->second.shape != expected_shape || it->second.numel() != expected_count ||
        it->second.data == nullptr) {
        throw std::runtime_error("kandinsky6 FP32 output shape/dtype mismatch: " + name);
    }
    const auto* ptr = static_cast<const float*>(it->second.data);
    for (std::size_t i = 0; i < expected_count; ++i) {
        if (!std::isfinite(ptr[i]))
            throw std::runtime_error("kandinsky6 produced non-finite FP32 value in " + name);
    }
    return std::vector<float>(ptr, ptr + expected_count);
}

std::pair<std::vector<float>, std::vector<float>>
build_visual_rope_3d(const RuntimeConfig& cfg, std::int32_t vis_frames, bool tail_cond) {
    const std::int32_t hp = cfg.latent_height / cfg.patch_size[1];
    const std::int32_t wp = cfg.latent_width / cfg.patch_size[2];
    const std::int32_t half_head = cfg.head_dim() / 2;
    const std::size_t total_tokens = static_cast<std::size_t>(vis_frames) *
                                     static_cast<std::size_t>(hp) * static_cast<std::size_t>(wp);

    auto make_axis_freqs = [](std::int32_t axis_dim) {
        const std::int32_t half = axis_dim / 2;
        std::vector<float> freqs(static_cast<std::size_t>(half));
        const float log_max = std::log(10000.0F);
        for (std::int32_t i = 0; i < half; ++i) {
            freqs[static_cast<std::size_t>(i)] =
                std::exp(-log_max * static_cast<float>(i) / static_cast<float>(half));
        }
        return freqs;
    };

    const auto ft = make_axis_freqs(cfg.axes_dims[0]);
    const auto fh = make_axis_freqs(cfg.axes_dims[1]);
    const auto fw = make_axis_freqs(cfg.axes_dims[2]);
    const auto sft = static_cast<float>(cfg.scale_factor[0]);
    const auto sfh = static_cast<float>(cfg.scale_factor[1]);
    const auto sfw = static_cast<float>(cfg.scale_factor[2]);

    std::vector<float> cos_out(total_tokens * static_cast<std::size_t>(half_head));
    std::vector<float> sin_out(total_tokens * static_cast<std::size_t>(half_head));

    std::size_t tok = 0;
    for (std::int32_t t = 0; t < vis_frames; ++t) {
        const std::int32_t pos_t = (tail_cond && t == vis_frames - 1) ? 0 : t;
        for (std::int32_t y = 0; y < hp; ++y) {
            for (std::int32_t x = 0; x < wp; ++x) {
                float* c_row = cos_out.data() + tok * static_cast<std::size_t>(half_head);
                float* s_row = sin_out.data() + tok * static_cast<std::size_t>(half_head);
                std::size_t k = 0;
                for (float f : ft) {
                    const float ang = (static_cast<float>(pos_t) * f) / sft;
                    c_row[k] = std::cos(ang);
                    s_row[k] = std::sin(ang);
                    ++k;
                }
                for (float f : fh) {
                    const float ang = (static_cast<float>(y) * f) / sfh;
                    c_row[k] = std::cos(ang);
                    s_row[k] = std::sin(ang);
                    ++k;
                }
                for (float f : fw) {
                    const float ang = (static_cast<float>(x) * f) / sfw;
                    c_row[k] = std::cos(ang);
                    s_row[k] = std::sin(ang);
                    ++k;
                }
                ++tok;
            }
        }
    }
    return {std::move(cos_out), std::move(sin_out)};
}

} // namespace

Kandinsky6Pipeline::Kandinsky6Pipeline(ModuleLoader loader, QwenBpeTokenizer qwen_tokenizer,
                                       ClipBpeTokenizer clip_tokenizer, RuntimeConfig config)
    : loader_(std::move(loader)), qwen_tokenizer_(std::move(qwen_tokenizer)),
      clip_tokenizer_(std::move(clip_tokenizer)), config_(std::move(config)),
      video_scheduler_(config_.num_train_timesteps, static_cast<float>(config_.piflow_shift),
                       config_.piflow_n_grid, static_cast<float>(config_.piflow_eps),
                       static_cast<float>(config_.piflow_final_step_size_scale),
                       config_.piflow_num_policy_substeps),
      audio_scheduler_(config_.num_train_timesteps, static_cast<float>(config_.piflow_shift),
                       config_.piflow_n_grid, static_cast<float>(config_.piflow_eps),
                       static_cast<float>(config_.piflow_final_step_size_scale),
                       config_.piflow_num_policy_substeps) {
    static constexpr std::string_view kEmpty{};
    fields_ = {
        {"negative_prompt", internal::ConfigKind::String, internal::ConfigValue{kEmpty},
         "Must be empty (non-empty values are rejected; distilled PiFlow uses guidance_scale == "
         "1.0)"},
        {"seed", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{42}},
         "CPU MT19937 Gaussian noise seed in [0, 4294967295]"},
        {"num_steps", internal::ConfigKind::I64,
         internal::ConfigValue{static_cast<std::int64_t>(config_.default_steps)},
         "Number of PiFlow denoising evaluations"},
        {"guidance_scale", internal::ConfigKind::F64,
         internal::ConfigValue{config_.default_guidance_scale},
         "Fixed at 1.0 for distilled PiFlow checkpoints (values != 1.0 are rejected)"},
        {"fps", internal::ConfigKind::F64, internal::ConfigValue{config_.default_fps},
         "Presentation frame rate in Hz fixed to the bundle default_fps (changes are rejected)"},
    };
    (void)video_scheduler_.make_schedule(config_.default_steps);
    const std::size_t ph_pos = config_.prompt_template.find("{}");
    if (ph_pos == std::string::npos ||
        config_.prompt_template.find("{}", ph_pos + 2U) != std::string::npos) {
        throw std::runtime_error("kandinsky6 prompt_template must contain exactly one '{}' slot");
    }
    const auto prefix_ids =
        qwen_tokenizer_.encode_raw(std::string_view(config_.prompt_template).substr(0, ph_pos),
                                   config_.qwen_template_prefix_tokens + 8);
    if (static_cast<std::int32_t>(prefix_ids.size()) != config_.qwen_template_prefix_tokens) {
        throw std::runtime_error(
            "kandinsky6 prompt_template prefix length disagrees with qwen_template_prefix_tokens");
    }
    validate_engines();
}

std::vector<internal::TaskInstance> Kandinsky6Pipeline::task_bindings() {
    const Span<const internal::ConfigField> schema{fields_.data(), fields_.size()};
    return {
        internal::bind<internal::ITextToAudioVideo>(*this, schema),
        internal::bind<internal::IInitialImageTextToAudioVideo>(*this, schema),
    };
}

void Kandinsky6Pipeline::validate_engines() const {
    const std::int64_t qwen_seq = config_.max_sequence_length + config_.qwen_template_prefix_tokens;
    const std::int64_t hp = config_.latent_height / config_.patch_size[1];
    const std::int64_t wp = config_.latent_width / config_.patch_size[2];
    const std::int64_t min_vis_tok = config_.num_latent_frames * hp * wp;
    const std::int64_t max_vis_tok = (config_.num_latent_frames + 1) * hp * wp;
    const std::int64_t half_hd = config_.head_dim() / 2;
    {
        auto mod = loader_("qwen.embed.plan");
        require_io_counts(*mod, "qwen.embed.plan", 1, 1);
        require_io(*mod, "input_ids", true, DType::kInt32, {1, qwen_seq});
        require_io(*mod, "hidden", false, DType::kBFloat16,
                   {1, qwen_seq, config_.qwen_hidden_size});
    }
    for (std::int32_t i = 0; i < config_.qwen_chunks; ++i) {
        const std::string plan = "qwen.chunk." + std::to_string(i) + ".plan";
        auto mod = loader_(plan);
        require_io_counts(*mod, plan, 2, 1);
        require_io(*mod, "hidden", true, DType::kBFloat16, {1, qwen_seq, config_.qwen_hidden_size});
        require_io(*mod, "attn_mask", true, DType::kFloat32, {1, 1, qwen_seq, qwen_seq});
        if (i + 1 == config_.qwen_chunks) {
            require_io(*mod, "prompt_embeds", false, DType::kBFloat16,
                       {1, config_.max_sequence_length, config_.qwen_hidden_size});
        } else {
            require_io(*mod, "hidden_out", false, DType::kBFloat16,
                       {1, qwen_seq, config_.qwen_hidden_size});
        }
    }
    {
        auto mod = loader_("clip.plan");
        require_io_counts(*mod, "clip.plan", 3, 1);
        require_io(*mod, "input_ids", true, DType::kInt32, {1, config_.clip_max_length});
        require_io(*mod, "eos_index", true, DType::kInt32, {1});
        require_io(*mod, "attn_mask", true, DType::kFloat32,
                   {1, 1, config_.clip_max_length, config_.clip_max_length});
        require_io(*mod, "pooled_embeds", false, DType::kBFloat16, {1, config_.clip_hidden_size});
    }
    {
        auto mod = loader_("dit.text.plan");
        require_io_counts(*mod, "dit.text.plan", 4, 4);
        require_io(*mod, "encoder_hidden_states", true, DType::kBFloat16,
                   {1, config_.max_sequence_length, config_.qwen_hidden_size});
        require_io(*mod, "pooled_projections", true, DType::kBFloat16,
                   {1, config_.clip_hidden_size});
        require_io(*mod, "timestep", true, DType::kFloat32, {1});
        require_io(*mod, "text_attn_mask", true, DType::kFloat32,
                   {1, 1, 1, config_.max_sequence_length});
        require_io(*mod, "video_text_embed", false, DType::kBFloat16,
                   {1, config_.max_sequence_length, config_.model_dim});
        require_io(*mod, "audio_text_embed", false, DType::kBFloat16,
                   {1, config_.max_sequence_length, config_.model_dim_a});
        require_io(*mod, "video_temb", false, DType::kFloat32, {1, config_.time_dim});
        require_io(*mod, "audio_temb", false, DType::kFloat32, {1, config_.time_dim_a});
    }
    const std::int64_t patch_vol =
        config_.patch_size[0] * config_.patch_size[1] * config_.patch_size[2];
    const std::int64_t patch_in_c = patch_vol * config_.visual_input_channels();
    {
        auto mod = loader_("dit.in.plan");
        require_io_counts(*mod, "dit.in.plan", 3, 2);
        require_io(*mod, "visual_patches", true, DType::kBFloat16, {1, -1, patch_in_c}, min_vis_tok,
                   max_vis_tok);
        require_dynamic_profile(*mod, "visual_patches", {1, min_vis_tok, patch_in_c},
                                {1, max_vis_tok, patch_in_c});
        require_io(*mod, "visual_token_type_ids", true, DType::kInt32, {1, -1}, min_vis_tok,
                   max_vis_tok);
        require_dynamic_profile(*mod, "visual_token_type_ids", {1, min_vis_tok}, {1, max_vis_tok});
        require_io(*mod, "audio_hidden_states", true, DType::kBFloat16,
                   {1, config_.audio_latent_length, config_.in_audio_dim});
        require_io(*mod, "visual_embed", false, DType::kBFloat16, {1, -1, config_.model_dim},
                   min_vis_tok, max_vis_tok);
        require_io(*mod, "audio_embed", false, DType::kBFloat16,
                   {1, config_.audio_latent_length, config_.model_dim_a});
        for (const auto n_tok : {min_vis_tok, max_vis_tok}) {
            std::vector<std::uint16_t> zp(static_cast<std::size_t>(n_tok * patch_in_c), 0);
            std::vector<std::int32_t> zt(static_cast<std::size_t>(n_tok), 0);
            std::vector<std::uint16_t> za(
                static_cast<std::size_t>(config_.audio_latent_length * config_.in_audio_dim), 0);
            const auto d_outs = mod->forward(
                {{"visual_patches", Tensor{zp.data(), {1, n_tok, patch_in_c}, DType::kBFloat16}},
                 {"visual_token_type_ids", Tensor{zt.data(), {1, n_tok}, DType::kInt32}},
                 {"audio_hidden_states",
                  Tensor{za.data(),
                         {1, config_.audio_latent_length, config_.in_audio_dim},
                         DType::kBFloat16}}});
            (void)copy_bf16(d_outs, "visual_embed", {1, n_tok, config_.model_dim});
            (void)copy_bf16(d_outs, "audio_embed",
                            {1, config_.audio_latent_length, config_.model_dim_a});
        }
    }
    for (std::int32_t i = 0; i < config_.dit_chunks; ++i) {
        const std::string plan = "dit.block." + std::to_string(i) + ".plan";
        auto mod = loader_(plan);
        require_io_counts(*mod, plan, 9, 2);
        require_io(*mod, "visual_embed", true, DType::kBFloat16, {1, -1, config_.model_dim},
                   min_vis_tok, max_vis_tok);
        require_dynamic_profile(*mod, "visual_embed", {1, min_vis_tok, config_.model_dim},
                                {1, max_vis_tok, config_.model_dim});
        require_io(*mod, "audio_embed", true, DType::kBFloat16,
                   {1, config_.audio_latent_length, config_.model_dim_a});
        require_io(*mod, "video_text_embed", true, DType::kBFloat16,
                   {1, config_.max_sequence_length, config_.model_dim});
        require_io(*mod, "audio_text_embed", true, DType::kBFloat16,
                   {1, config_.max_sequence_length, config_.model_dim_a});
        require_io(*mod, "video_temb", true, DType::kFloat32, {1, config_.time_dim});
        require_io(*mod, "audio_temb", true, DType::kFloat32, {1, config_.time_dim_a});
        require_io(*mod, "vis_cos", true, DType::kFloat32, {1, -1, 1, half_hd}, min_vis_tok,
                   max_vis_tok);
        require_dynamic_profile(*mod, "vis_cos", {1, min_vis_tok, 1, half_hd},
                                {1, max_vis_tok, 1, half_hd});
        require_io(*mod, "vis_sin", true, DType::kFloat32, {1, -1, 1, half_hd}, min_vis_tok,
                   max_vis_tok);
        require_dynamic_profile(*mod, "vis_sin", {1, min_vis_tok, 1, half_hd},
                                {1, max_vis_tok, 1, half_hd});
        require_io(*mod, "text_attn_mask", true, DType::kFloat32,
                   {1, 1, 1, config_.max_sequence_length});
        require_io(*mod, "visual_embed_out", false, DType::kBFloat16, {1, -1, config_.model_dim},
                   min_vis_tok, max_vis_tok);
        require_io(*mod, "audio_embed_out", false, DType::kBFloat16,
                   {1, config_.audio_latent_length, config_.model_dim_a});
        for (const auto n_tok : {min_vis_tok, max_vis_tok}) {
            std::vector<std::uint16_t> zv(static_cast<std::size_t>(n_tok * config_.model_dim), 0);
            std::vector<std::uint16_t> za(
                static_cast<std::size_t>(config_.audio_latent_length * config_.model_dim_a), 0);
            std::vector<std::uint16_t> zvt(
                static_cast<std::size_t>(config_.max_sequence_length * config_.model_dim), 0);
            std::vector<std::uint16_t> zat(
                static_cast<std::size_t>(config_.max_sequence_length * config_.model_dim_a), 0);
            std::vector<float> ztv(static_cast<std::size_t>(config_.time_dim), 0.0F);
            std::vector<float> zta(static_cast<std::size_t>(config_.time_dim_a), 0.0F);
            std::vector<float> zc(static_cast<std::size_t>(n_tok * half_hd), 1.0F);
            std::vector<float> zs(static_cast<std::size_t>(n_tok * half_hd), 0.0F);
            std::vector<float> zm(static_cast<std::size_t>(config_.max_sequence_length), 0.0F);
            const auto d_outs = mod->forward(
                {{"visual_embed",
                  Tensor{zv.data(), {1, n_tok, config_.model_dim}, DType::kBFloat16}},
                 {"audio_embed", Tensor{za.data(),
                                        {1, config_.audio_latent_length, config_.model_dim_a},
                                        DType::kBFloat16}},
                 {"video_text_embed", Tensor{zvt.data(),
                                             {1, config_.max_sequence_length, config_.model_dim},
                                             DType::kBFloat16}},
                 {"audio_text_embed", Tensor{zat.data(),
                                             {1, config_.max_sequence_length, config_.model_dim_a},
                                             DType::kBFloat16}},
                 {"video_temb", Tensor{ztv.data(), {1, config_.time_dim}, DType::kFloat32}},
                 {"audio_temb", Tensor{zta.data(), {1, config_.time_dim_a}, DType::kFloat32}},
                 {"vis_cos", Tensor{zc.data(), {1, n_tok, 1, half_hd}, DType::kFloat32}},
                 {"vis_sin", Tensor{zs.data(), {1, n_tok, 1, half_hd}, DType::kFloat32}},
                 {"text_attn_mask",
                  Tensor{zm.data(), {1, 1, 1, config_.max_sequence_length}, DType::kFloat32}}});
            (void)copy_bf16(d_outs, "visual_embed_out", {1, n_tok, config_.model_dim});
            (void)copy_bf16(d_outs, "audio_embed_out",
                            {1, config_.audio_latent_length, config_.model_dim_a});
        }
    }
    {
        auto mod = loader_("dit.out.plan");
        require_io_counts(*mod, "dit.out.plan", 4, 2);
        require_io(*mod, "visual_embed", true, DType::kBFloat16, {1, -1, config_.model_dim},
                   min_vis_tok, max_vis_tok);
        require_dynamic_profile(*mod, "visual_embed", {1, min_vis_tok, config_.model_dim},
                                {1, max_vis_tok, config_.model_dim});
        require_io(*mod, "audio_embed", true, DType::kBFloat16,
                   {1, config_.audio_latent_length, config_.model_dim_a});
        require_io(*mod, "video_temb", true, DType::kFloat32, {1, config_.time_dim});
        require_io(*mod, "audio_temb", true, DType::kFloat32, {1, config_.time_dim_a});
        require_io(*mod, "video_patches_out", false, DType::kFloat32,
                   {1, -1, patch_vol * config_.out_visual_dim}, min_vis_tok, max_vis_tok);
        require_io(*mod, "audio_out", false, DType::kFloat32,
                   {1, config_.audio_latent_length, config_.out_audio_dim});
        for (const auto n_tok : {min_vis_tok, max_vis_tok}) {
            std::vector<std::uint16_t> zv(static_cast<std::size_t>(n_tok * config_.model_dim), 0);
            std::vector<std::uint16_t> za(
                static_cast<std::size_t>(config_.audio_latent_length * config_.model_dim_a), 0);
            std::vector<float> ztv(static_cast<std::size_t>(config_.time_dim), 0.0F);
            std::vector<float> zta(static_cast<std::size_t>(config_.time_dim_a), 0.0F);
            const auto d_outs = mod->forward(
                {{"visual_embed",
                  Tensor{zv.data(), {1, n_tok, config_.model_dim}, DType::kBFloat16}},
                 {"audio_embed", Tensor{za.data(),
                                        {1, config_.audio_latent_length, config_.model_dim_a},
                                        DType::kBFloat16}},
                 {"video_temb", Tensor{ztv.data(), {1, config_.time_dim}, DType::kFloat32}},
                 {"audio_temb", Tensor{zta.data(), {1, config_.time_dim_a}, DType::kFloat32}}});
            (void)copy_f32(d_outs, "video_patches_out",
                           {1, n_tok, patch_vol * config_.out_visual_dim});
            (void)copy_f32(d_outs, "audio_out",
                           {1, config_.audio_latent_length, config_.out_audio_dim});
        }
    }
    {
        auto mod = loader_("vae.encoder.plan");
        require_io_counts(*mod, "vae.encoder.plan", 1, 1);
        require_io(*mod, "image", true, DType::kFloat32, {1, 3, 1, config_.height, config_.width});
        require_io(*mod, "moments", false, DType::kFloat32,
                   {1, 2 * config_.in_visual_dim, 1, config_.latent_height, config_.latent_width});
    }
    for (const auto tl : config_.vae_decoder_tile_lengths) {
        const std::string plan = "vae.decoder." + std::to_string(tl) + ".plan";
        auto mod = loader_(plan);
        require_io_counts(*mod, plan, 1, 1);
        const std::int64_t out_t = (tl - 1) * config_.vae_temporal_compression + 1;
        require_io(*mod, "latents", true, DType::kFloat32,
                   {1, config_.in_visual_dim, tl, config_.latent_height, config_.latent_width});
        require_io(*mod, "sample", false, DType::kFloat32,
                   {1, 3, out_t, config_.height, config_.width});
    }
    {
        auto mod = loader_("audio_vae.decoder.plan");
        require_io_counts(*mod, "audio_vae.decoder.plan", 1, 1);
        require_io(*mod, "audio_latents", true, DType::kFloat32,
                   {1, config_.in_audio_dim, config_.audio_latent_length});
        require_io(*mod, "mel", false, DType::kFloat32,
                   {1, config_.audio_mel_bins, config_.audio_latent_length * 2});
    }
    std::int64_t cur_ch = config_.audio_mel_bins;
    std::int64_t cur_fr = config_.audio_latent_length * 2;
    for (std::int32_t s = 0; s < config_.vocoder_stages; ++s) {
        const std::string plan = "vocoder.stage." + std::to_string(s) + ".plan";
        auto mod = loader_(plan);
        require_io_counts(*mod, plan, 1, 1);
        if (s == 0) {
            require_io(*mod, "input", true, DType::kFloat32, {1, cur_ch, cur_fr});
            cur_ch = config_.vocoder_initial_channel / 2;
        } else {
            require_io(*mod, "input", true, DType::kFloat32, {1, cur_ch, 1, cur_fr});
            cur_ch /= 2;
        }
        cur_fr *= config_.vocoder_upsample_rates[static_cast<std::size_t>(s)];
        if (s + 1 == config_.vocoder_stages) {
            require_io(*mod, "waveform", false, DType::kFloat32, {1, cur_fr});
        } else {
            require_io(*mod, "hidden_out", false, DType::kFloat32, {1, cur_ch, 1, cur_fr});
        }
    }
}

Kandinsky6Pipeline::PromptConditioning
Kandinsky6Pipeline::encode_prompt(std::string_view prompt) const {
    const std::int32_t qwen_seq = config_.max_sequence_length + config_.qwen_template_prefix_tokens;
    auto q_tok = qwen_tokenizer_.encode_templated(prompt, config_.prompt_template, qwen_seq,
                                                  config_.qwen_pad_token_id);
    for (const auto id : q_tok.input_ids) {
        if (id < 0 || id >= config_.qwen_vocab_size)
            throw std::invalid_argument("Qwen token ID out of range");
    }

    // Build [1, 1, qwen_seq, qwen_seq] causal + right-padding mask in FP32.
    std::vector<float> q_mask(
        static_cast<std::size_t>(qwen_seq) * static_cast<std::size_t>(qwen_seq), -1.0e9F);
    for (std::int32_t q = 0; q < qwen_seq; ++q) {
        for (std::int32_t k = 0; k <= q; ++k) {
            if (q_tok.attention_mask[static_cast<std::size_t>(k)] == 1) {
                q_mask[static_cast<std::size_t>(q) * static_cast<std::size_t>(qwen_seq) +
                       static_cast<std::size_t>(k)] = 0.0F;
            }
        }
    }

    std::vector<std::uint16_t> hidden;
    {
        auto embed_mod = loader_("qwen.embed.plan");
        const auto outs = embed_mod->forward(
            {{"input_ids", Tensor{q_tok.input_ids.data(), {1, qwen_seq}, DType::kInt32}}});
        hidden = copy_bf16(outs, "hidden", {1, qwen_seq, config_.qwen_hidden_size});
    }

    std::vector<std::uint16_t> prompt_embeds;
    for (std::int32_t i = 0; i < config_.qwen_chunks; ++i) {
        auto chunk_mod = loader_("qwen.chunk." + std::to_string(i) + ".plan");
        const auto outs = chunk_mod->forward(
            {{"hidden",
              Tensor{hidden.data(), {1, qwen_seq, config_.qwen_hidden_size}, DType::kBFloat16}},
             {"attn_mask", Tensor{q_mask.data(), {1, 1, qwen_seq, qwen_seq}, DType::kFloat32}}});
        if (i + 1 == config_.qwen_chunks) {
            prompt_embeds = copy_bf16(outs, "prompt_embeds",
                                      {1, config_.max_sequence_length, config_.qwen_hidden_size});
        } else {
            hidden = copy_bf16(outs, "hidden_out", {1, qwen_seq, config_.qwen_hidden_size});
        }
    }
    hidden.clear();
    hidden.shrink_to_fit();

    // Cropped key mask [1, 1, 1, max_sequence_length] for DiT text & cross-attention.
    std::vector<float> text_key_mask(static_cast<std::size_t>(config_.max_sequence_length), 0.0F);
    for (std::int32_t s = 0; s < config_.max_sequence_length; ++s) {
        const auto full_idx = static_cast<std::size_t>(config_.qwen_template_prefix_tokens + s);
        if (q_tok.attention_mask[full_idx] == 0)
            text_key_mask[static_cast<std::size_t>(s)] = -1.0e9F;
    }

    // CLIP pooled embedding
    auto c_tok = clip_tokenizer_.encode(prompt);
    const std::int32_t c_len = config_.clip_max_length;
    std::vector<float> c_mask(static_cast<std::size_t>(c_len) * static_cast<std::size_t>(c_len),
                              -1.0e9F);
    for (std::int32_t q = 0; q < c_len; ++q) {
        for (std::int32_t k = 0; k <= q; ++k) {
            if (c_tok.attention_mask[static_cast<std::size_t>(k)] == 1) {
                c_mask[static_cast<std::size_t>(q) * static_cast<std::size_t>(c_len) +
                       static_cast<std::size_t>(k)] = 0.0F;
            }
        }
    }
    std::int32_t eos_idx = c_tok.eos_index;
    std::vector<std::uint16_t> pooled_embeds;
    {
        auto clip_mod = loader_("clip.plan");
        const auto outs = clip_mod->forward(
            {{"input_ids", Tensor{c_tok.input_ids.data(), {1, c_len}, DType::kInt32}},
             {"eos_index", Tensor{&eos_idx, {1}, DType::kInt32}},
             {"attn_mask", Tensor{c_mask.data(), {1, 1, c_len, c_len}, DType::kFloat32}}});
        pooled_embeds = copy_bf16(outs, "pooled_embeds", {1, config_.clip_hidden_size});
    }

    return PromptConditioning{std::move(prompt_embeds), std::move(pooled_embeds),
                              std::move(text_key_mask)};
}

std::vector<std::uint16_t> Kandinsky6Pipeline::encode_initial_image(const std::vector<float>& nchw,
                                                                    TorchCpuGenerator& rng) const {
    const std::size_t lat_hw = static_cast<std::size_t>(config_.latent_height) *
                               static_cast<std::size_t>(config_.latent_width);
    const auto c_lat = static_cast<std::size_t>(config_.in_visual_dim);

    std::vector<float> moments;
    {
        auto enc_mod = loader_("vae.encoder.plan");
        const auto outs =
            enc_mod->forward({{"image", Tensor{const_cast<float*>(nchw.data()),
                                               {1, 3, 1, config_.height, config_.width},
                                               DType::kFloat32}}});
        moments = copy_f32(
            outs, "moments",
            {1, 2 * config_.in_visual_dim, 1, config_.latent_height, config_.latent_width});
    }

    // `DiagonalGaussianDistribution.sample(generator)`: `mean + exp(0.5 * clamp(logvar, -30, 20)) *
    // eps` in `[1, C, 1, H_lat, W_lat]` layout (FP32 eps matching FP32 video VAE), scaled by
    // `vae.scaling_factor`, then permuted to `[H_lat, W_lat, C]` BF16.
    std::vector<float> eps(c_lat * lat_hw);
    rng.normal_f32(eps.data(), eps.size());
    const auto scale = static_cast<float>(config_.vae_scaling_factor);

    std::vector<std::uint16_t> hwc_bf16(lat_hw * c_lat);
    for (std::size_t c = 0; c < c_lat; ++c) {
        const float* mean_p = moments.data() + c * lat_hw;
        const float* logvar_p = moments.data() + (c + c_lat) * lat_hw;
        const float* eps_p = eps.data() + c * lat_hw;
        for (std::size_t px = 0; px < lat_hw; ++px) {
            const float lv = std::clamp(logvar_p[px], -30.0F, 20.0F);
            const float sample = (mean_p[px] + std::exp(0.5F * lv) * eps_p[px]) * scale;
            const std::uint16_t bf = float_to_bf16(sample);
            if (!std::isfinite(sample) || !std::isfinite(bf16_to_float(bf)))
                throw std::runtime_error(
                    "kandinsky6 non-finite posterior sample in encode_initial_image");
            hwc_bf16[px * c_lat + c] = bf;
        }
    }
    return hwc_bf16;
}

internal::AudioVideoResult Kandinsky6Pipeline::run(const internal::TextToAudioVideoRequest& request,
                                                   internal::ConfigView config) {
    return execute(request.prompt, std::nullopt, config);
}

internal::AudioVideoResult
Kandinsky6Pipeline::run(const internal::InitialImageTextToAudioVideoRequest& request,
                        internal::ConfigView config) {
    return execute(request.prompt, request.initial_image, config);
}

internal::AudioVideoResult
Kandinsky6Pipeline::execute(std::string_view prompt,
                            std::optional<internal::ImageView> initial_image,
                            internal::ConfigView config) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto t_start = Clock::now();

    const Span<const internal::ConfigField> schema{fields_.data(), fields_.size()};
    internal::validate_config(schema, config);

    const auto seed = *internal::config_get<std::int64_t>(config, schema, "seed");
    if (seed < 0 || seed > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
        throw std::invalid_argument("kandinsky6 seed must lie in [0, 4294967295]");
    const auto num_steps = *internal::config_get<std::int64_t>(config, schema, "num_steps");
    if (num_steps < 1 || num_steps > 1000)
        throw std::invalid_argument("kandinsky6 num_steps must lie in [1, 1000]");
    const double guidance = *internal::config_get<double>(config, schema, "guidance_scale");
    if (guidance != 1.0) {
        throw std::invalid_argument("kandinsky6 PiflowScheduler requires guidance_scale == 1.0");
    }
    const double fps = *internal::config_get<double>(config, schema, "fps");
    if (!std::isfinite(fps) || !(fps > 0.0 && fps <= 240.0))
        throw std::invalid_argument("kandinsky6 fps must lie in (0, 240]");
    if (std::abs(fps - config_.default_fps) > 1.0e-6) {
        throw std::invalid_argument(
            "kandinsky6 fps is fixed at bundle build time to keep video and audio synchronized");
    }
    const auto neg_prompt =
        *internal::config_get<std::string_view>(config, schema, "negative_prompt");
    if (!neg_prompt.empty()) {
        throw std::invalid_argument(
            "kandinsky6 PiflowScheduler does not use negative_prompt when guidance_scale == 1.0");
    }
    // Validate the requested PiFlow schedule and optional initial image before running any
    // prompt or image engine.
    const auto schedule = video_scheduler_.make_schedule(static_cast<std::int32_t>(num_steps));
    const bool tail_cond = initial_image.has_value();
    std::vector<float> preprocessed_image_nchw;
    if (tail_cond) {
        preprocessed_image_nchw =
            preprocess_reference_image(*initial_image, config_.height, config_.width);
    }

    // 1. Encode prompt
    auto cond_prompt = encode_prompt(prompt);

    // 2. Initialize RNG & encode optional initial image first (matches Kandinsky6TI2VAPipeline step
    // 4 -> step 6)
    TorchCpuGenerator rng(static_cast<std::uint32_t>(seed));
    std::vector<std::uint16_t> first_frame_bf16;
    if (tail_cond)
        first_frame_bf16 = encode_initial_image(preprocessed_image_nchw, rng);

    const auto t_lat = static_cast<std::size_t>(config_.num_latent_frames);
    const auto vis_frames = static_cast<std::int32_t>(tail_cond ? (t_lat + 1U) : t_lat);
    const auto lat_hw = static_cast<std::size_t>(config_.latent_height) *
                        static_cast<std::size_t>(config_.latent_width);
    const auto c_vis = static_cast<std::size_t>(config_.in_visual_dim);
    const auto l_aud = static_cast<std::size_t>(config_.audio_latent_length);
    const auto c_aud = static_cast<std::size_t>(config_.in_audio_dim);

    // Draw initial video latents [num_latent_frames, H_lat, W_lat, 16] and audio latents [L_aud,
    // 40] in BF16.
    std::vector<std::uint16_t> video_latents(static_cast<std::size_t>(vis_frames) * lat_hw * c_vis,
                                             0);
    rng.normal_bf16(video_latents.data(), t_lat * lat_hw * c_vis);
    if (tail_cond) {
        std::copy(first_frame_bf16.begin(), first_frame_bf16.end(),
                  video_latents.data() + t_lat * lat_hw * c_vis);
    }
    std::vector<std::uint16_t> audio_latents(l_aud * c_aud);
    rng.normal_bf16(audio_latents.data(), audio_latents.size());

    // 3. Denoising loop (keep DiT modules resident across steps so engines deserialize once)
    const std::int32_t ph = config_.patch_size[1];
    const std::int32_t pw = config_.patch_size[2];
    const std::int32_t hp = config_.latent_height / ph;
    const std::int32_t wp = config_.latent_width / pw;
    const std::size_t patch_tokens = static_cast<std::size_t>(vis_frames) *
                                     static_cast<std::size_t>(hp) * static_cast<std::size_t>(wp);
    const auto c_in_total = static_cast<std::size_t>(config_.visual_input_channels());
    const std::size_t patch_in_dim =
        static_cast<std::size_t>(ph) * static_cast<std::size_t>(pw) * c_in_total;
    const std::size_t patch_out_dim = static_cast<std::size_t>(ph) * static_cast<std::size_t>(pw) *
                                      static_cast<std::size_t>(config_.out_visual_dim);

    auto [vis_cos, vis_sin] = build_visual_rope_3d(config_, vis_frames, tail_cond);
    // T2AV (`!tail_cond`) passes `visual_token_type_ids=None` in Kandinsky6Transformer3DModel (zero
    // row appended at `visual_token_type_num_embeddings`); I2AV (`tail_cond`) assigns type 0 to
    // generated frames and type 1 to tail frame.
    std::vector<std::int32_t> vis_type_ids(
        patch_tokens, tail_cond ? 0 : config_.visual_token_type_num_embeddings);
    if (tail_cond) {
        const std::size_t tail_offset =
            t_lat * static_cast<std::size_t>(hp) * static_cast<std::size_t>(wp);
        std::fill(vis_type_ids.begin() + static_cast<std::ptrdiff_t>(tail_offset),
                  vis_type_ids.end(), 1);
    }

    const std::uint16_t one_bf16 = float_to_bf16(1.0F);
    std::vector<std::uint16_t> packed_patches(patch_tokens * patch_in_dim, 0);

    auto pack_visual_patches = [&]() {
        std::fill(packed_patches.begin(), packed_patches.end(), std::uint16_t{0});
        if (tail_cond) {
            std::copy(first_frame_bf16.begin(), first_frame_bf16.end(),
                      video_latents.data() + t_lat * lat_hw * c_vis);
        }
        for (std::int32_t f = 0; f < vis_frames; ++f) {
            const bool is_tail = tail_cond && (static_cast<std::size_t>(f) == t_lat);
            for (std::int32_t py = 0; py < hp; ++py) {
                for (std::int32_t px = 0; px < wp; ++px) {
                    const std::size_t tok =
                        (static_cast<std::size_t>(f) * static_cast<std::size_t>(hp) +
                         static_cast<std::size_t>(py)) *
                            static_cast<std::size_t>(wp) +
                        static_cast<std::size_t>(px);
                    std::uint16_t* dst_tok = packed_patches.data() + tok * patch_in_dim;
                    for (std::int32_t dy = 0; dy < ph; ++dy) {
                        for (std::int32_t dx = 0; dx < pw; ++dx) {
                            const std::int32_t y = py * ph + dy;
                            const std::int32_t x = px * pw + dx;
                            const std::uint16_t* src_px =
                                video_latents.data() +
                                ((static_cast<std::size_t>(f) *
                                      static_cast<std::size_t>(config_.latent_height) +
                                  static_cast<std::size_t>(y)) *
                                     static_cast<std::size_t>(config_.latent_width) +
                                 static_cast<std::size_t>(x)) *
                                    c_vis;
                            std::uint16_t* dst_sub =
                                dst_tok + static_cast<std::size_t>(dy * pw + dx) * c_in_total;
                            std::copy(src_px, src_px + c_vis, dst_sub);
                            // Conditioning latent slot [c_vis .. 2*c_vis) stays 0; mask slot
                            // [2*c_vis] is 1 on tail frame.
                            if (is_tail && config_.visual_cond)
                                dst_sub[2U * c_vis] = one_bf16;
                        }
                    }
                }
            }
        }
    };

    auto unpack_visual_velocity = [&](const std::vector<float>& patches_out) {
        const auto out_c = static_cast<std::size_t>(config_.out_visual_dim);
        std::vector<float> vel(static_cast<std::size_t>(vis_frames) * lat_hw * out_c);
        // `Kandinsky6OutLayer` reshapes `[1, T_p, H_p, W_p, out_visual_dim, pt=1, ph, pw]` -> `[1,
        // T, H, W, out_visual_dim]`.
        for (std::int32_t f = 0; f < vis_frames; ++f) {
            for (std::int32_t py = 0; py < hp; ++py) {
                for (std::int32_t px = 0; px < wp; ++px) {
                    const std::size_t tok =
                        (static_cast<std::size_t>(f) * static_cast<std::size_t>(hp) +
                         static_cast<std::size_t>(py)) *
                            static_cast<std::size_t>(wp) +
                        static_cast<std::size_t>(px);
                    const float* src_tok = patches_out.data() + tok * patch_out_dim;
                    for (std::int32_t dy = 0; dy < ph; ++dy) {
                        for (std::int32_t dx = 0; dx < pw; ++dx) {
                            const std::int32_t y = py * ph + dy;
                            const std::int32_t x = px * pw + dx;
                            float* dst_px =
                                vel.data() + ((static_cast<std::size_t>(f) *
                                                   static_cast<std::size_t>(config_.latent_height) +
                                               static_cast<std::size_t>(y)) *
                                                  static_cast<std::size_t>(config_.latent_width) +
                                              static_cast<std::size_t>(x)) *
                                                 out_c;
                            const auto sub = static_cast<std::size_t>(dy * pw + dx);
                            const auto sub_total = static_cast<std::size_t>(ph * pw);
                            for (std::size_t c = 0; c < out_c; ++c)
                                dst_px[c] = src_tok[c * sub_total + sub];
                        }
                    }
                }
            }
        }
        return vel;
    };

    const auto t_infer_start = Clock::now();
    {
        auto dit_text = loader_("dit.text.plan");
        auto dit_in = loader_("dit.in.plan");
        std::vector<std::unique_ptr<ITrtModule>> dit_blocks;
        dit_blocks.reserve(static_cast<std::size_t>(config_.dit_chunks));
        for (std::int32_t c = 0; c < config_.dit_chunks; ++c)
            dit_blocks.push_back(loader_("dit.block." + std::to_string(c) + ".plan"));
        auto dit_out = loader_("dit.out.plan");

        auto run_dit_pass = [&](PromptConditioning& pc, float timestep_val) {
            const std::int64_t n_vis = static_cast<std::int64_t>(patch_tokens);
            const std::int64_t s_txt = config_.max_sequence_length;
            const auto txt_outs = dit_text->forward(
                {{"encoder_hidden_states", Tensor{pc.prompt_embeds_bf16.data(),
                                                  {1, s_txt, config_.qwen_hidden_size},
                                                  DType::kBFloat16}},
                 {"pooled_projections", Tensor{pc.pooled_embeds_bf16.data(),
                                               {1, config_.clip_hidden_size},
                                               DType::kBFloat16}},
                 {"timestep", Tensor{&timestep_val, {1}, DType::kFloat32}},
                 {"text_attn_mask",
                  Tensor{pc.text_key_mask_f32.data(), {1, 1, 1, s_txt}, DType::kFloat32}}});

            auto v_txt = copy_bf16(txt_outs, "video_text_embed", {1, s_txt, config_.model_dim});
            auto a_txt = copy_bf16(txt_outs, "audio_text_embed", {1, s_txt, config_.model_dim_a});
            auto v_temb = copy_f32(txt_outs, "video_temb", {1, config_.time_dim});
            auto a_temb = copy_f32(txt_outs, "audio_temb", {1, config_.time_dim_a});

            const auto in_outs = dit_in->forward(
                {{"visual_patches", Tensor{packed_patches.data(),
                                           {1, n_vis, static_cast<std::int64_t>(patch_in_dim)},
                                           DType::kBFloat16}},
                 {"visual_token_type_ids", Tensor{vis_type_ids.data(), {1, n_vis}, DType::kInt32}},
                 {"audio_hidden_states",
                  Tensor{audio_latents.data(),
                         {1, config_.audio_latent_length, config_.in_audio_dim},
                         DType::kBFloat16}}});

            auto vis_emb = copy_bf16(in_outs, "visual_embed", {1, n_vis, config_.model_dim});
            auto aud_emb = copy_bf16(in_outs, "audio_embed",
                                     {1, config_.audio_latent_length, config_.model_dim_a});

            const std::int64_t half_hd = config_.head_dim() / 2;
            for (const auto& blk : dit_blocks) {
                const auto blk_outs = blk->forward(
                    {{"visual_embed",
                      Tensor{vis_emb.data(), {1, n_vis, config_.model_dim}, DType::kBFloat16}},
                     {"audio_embed", Tensor{aud_emb.data(),
                                            {1, config_.audio_latent_length, config_.model_dim_a},
                                            DType::kBFloat16}},
                     {"video_text_embed",
                      Tensor{v_txt.data(), {1, s_txt, config_.model_dim}, DType::kBFloat16}},
                     {"audio_text_embed",
                      Tensor{a_txt.data(), {1, s_txt, config_.model_dim_a}, DType::kBFloat16}},
                     {"video_temb", Tensor{v_temb.data(), {1, config_.time_dim}, DType::kFloat32}},
                     {"audio_temb",
                      Tensor{a_temb.data(), {1, config_.time_dim_a}, DType::kFloat32}},
                     {"vis_cos", Tensor{vis_cos.data(), {1, n_vis, 1, half_hd}, DType::kFloat32}},
                     {"vis_sin", Tensor{vis_sin.data(), {1, n_vis, 1, half_hd}, DType::kFloat32}},
                     {"text_attn_mask",
                      Tensor{pc.text_key_mask_f32.data(), {1, 1, 1, s_txt}, DType::kFloat32}}});
                vis_emb = copy_bf16(blk_outs, "visual_embed_out", {1, n_vis, config_.model_dim});
                aud_emb = copy_bf16(blk_outs, "audio_embed_out",
                                    {1, config_.audio_latent_length, config_.model_dim_a});
            }

            const auto head_outs = dit_out->forward(
                {{"visual_embed",
                  Tensor{vis_emb.data(), {1, n_vis, config_.model_dim}, DType::kBFloat16}},
                 {"audio_embed", Tensor{aud_emb.data(),
                                        {1, config_.audio_latent_length, config_.model_dim_a},
                                        DType::kBFloat16}},
                 {"video_temb", Tensor{v_temb.data(), {1, config_.time_dim}, DType::kFloat32}},
                 {"audio_temb", Tensor{a_temb.data(), {1, config_.time_dim_a}, DType::kFloat32}}});
            auto v_patches = copy_f32(head_outs, "video_patches_out",
                                      {1, n_vis, static_cast<std::int64_t>(patch_out_dim)});
            auto a_vel = copy_f32(head_outs, "audio_out",
                                  {1, config_.audio_latent_length, config_.out_audio_dim});
            return std::make_pair(unpack_visual_velocity(v_patches), std::move(a_vel));
        };

        for (std::int32_t step = 0; step < static_cast<std::int32_t>(num_steps); ++step) {
            pack_visual_patches();
            const float t_val = schedule.timesteps[static_cast<std::size_t>(step)];
            auto [v_pred, a_pred] = run_dit_pass(cond_prompt, t_val);
            video_scheduler_.step_bf16(v_pred.data(), video_latents.data(),
                                       static_cast<std::size_t>(vis_frames) * lat_hw, c_vis,
                                       schedule, step);
            audio_scheduler_.step_bf16(a_pred.data(), audio_latents.data(), l_aud, c_aud, schedule,
                                       step);
        }
    } // Releases resident DiT modules before VAE decoding!

    // 4. Decode video latents (drop tail frame if `tail_cond`, permute `[T_lat, H_lat, W_lat, C]`
    // -> `[1, C, T_lat, H_lat, W_lat]` / `scaling_factor`)
    const float inv_vae_scale = 1.0F / static_cast<float>(config_.vae_scaling_factor);
    std::vector<float> vae_z(c_vis * t_lat * lat_hw);
    for (std::size_t f = 0; f < t_lat; ++f) {
        for (std::size_t px = 0; px < lat_hw; ++px) {
            const std::uint16_t* src = video_latents.data() + (f * lat_hw + px) * c_vis;
            for (std::size_t c = 0; c < c_vis; ++c) {
                const float z_val = bf16_to_float(src[c]) * inv_vae_scale;
                if (!std::isfinite(z_val))
                    throw std::runtime_error(
                        "kandinsky6 non-finite scaled video latent before VAE decode");
                vae_z[(c * t_lat + f) * lat_hw + px] = z_val;
            }
        }
    }
    video_latents.clear();
    video_latents.shrink_to_fit();

    VaeTemporalTileAssembler tile_assembler(config_.num_frames, config_.height, config_.width,
                                            config_.num_latent_frames > 4);
    if (config_.num_latent_frames <= 4) {
        const std::int32_t tl = config_.num_latent_frames;
        const std::int32_t out_t = (tl - 1) * config_.vae_temporal_compression + 1;
        auto vae_dec = loader_("vae.decoder." + std::to_string(tl) + ".plan");
        const auto outs = vae_dec->forward(
            {{"latents",
              Tensor{vae_z.data(),
                     {1, config_.in_visual_dim, tl, config_.latent_height, config_.latent_width},
                     DType::kFloat32}}});
        const auto single_tile =
            copy_f32(outs, "sample", {1, 3, out_t, config_.height, config_.width});
        tile_assembler.add_tile(single_tile.data(), single_tile.size(), out_t);
    } else {
        std::unordered_map<std::int32_t, std::unique_ptr<ITrtModule>> dec_mods;
        for (const auto tl : config_.vae_decoder_tile_lengths)
            dec_mods.emplace(tl, loader_("vae.decoder." + std::to_string(tl) + ".plan"));

        for (std::int32_t start = 0; start < config_.num_latent_frames; start += 3) {
            const std::int32_t tl = std::min<std::int32_t>(5, config_.num_latent_frames - start);
            if (start > 0 && tl == 1)
                continue;
            std::vector<float> z_tile(c_vis * static_cast<std::size_t>(tl) * lat_hw);
            for (std::size_t c = 0; c < c_vis; ++c) {
                for (std::int32_t tf = 0; tf < tl; ++tf) {
                    const float* src =
                        vae_z.data() + (c * t_lat + static_cast<std::size_t>(start + tf)) * lat_hw;
                    float* dst =
                        z_tile.data() +
                        (c * static_cast<std::size_t>(tl) + static_cast<std::size_t>(tf)) * lat_hw;
                    std::copy(src, src + lat_hw, dst);
                }
            }
            const std::int32_t out_t = (tl - 1) * config_.vae_temporal_compression + 1;
            const auto outs = dec_mods.at(tl)->forward(
                {{"latents", Tensor{z_tile.data(),
                                    {1, config_.in_visual_dim, tl, config_.latent_height,
                                     config_.latent_width},
                                    DType::kFloat32}}});
            const auto tile_ncthw =
                copy_f32(outs, "sample", {1, 3, out_t, config_.height, config_.width});
            tile_assembler.add_tile(tile_ncthw.data(), tile_ncthw.size(), out_t);
        }
    }
    auto video_thwc = tile_assembler.finish();

    // 5. Decode audio latents (`[L_aud, 40]` -> `[1, 40, L_aud]` -> MMAudioVAE -> BigVGAN vocoder
    // stages)
    const float inv_aud_scale = 1.0F / static_cast<float>(config_.audio_scaling_factor);
    std::vector<float> aud_cl(c_aud * l_aud);
    for (std::size_t t = 0; t < l_aud; ++t) {
        for (std::size_t c = 0; c < c_aud; ++c) {
            const float a_val = bf16_to_float(audio_latents[t * c_aud + c]);
            if (!std::isfinite(a_val) || !std::isfinite(a_val * inv_aud_scale)) {
                throw std::runtime_error(
                    "kandinsky6 non-finite scaled audio latent before MMAudioVAE decode");
            }
            aud_cl[c * l_aud + t] = a_val;
        }
    }
    std::vector<float> mel;
    {
        auto avae_mod = loader_("audio_vae.decoder.plan");
        const auto outs = avae_mod->forward(
            {{"audio_latents", Tensor{aud_cl.data(),
                                      {1, config_.in_audio_dim, config_.audio_latent_length},
                                      DType::kFloat32}}});
        mel = copy_f32(outs, "mel", {1, config_.audio_mel_bins, config_.audio_latent_length * 2});
    }

    std::vector<float> cur_buf = std::move(mel);
    std::int64_t cur_ch = config_.audio_mel_bins;
    std::int64_t cur_fr = config_.audio_latent_length * 2;
    for (std::int32_t s = 0; s < config_.vocoder_stages; ++s) {
        auto v_mod = loader_("vocoder.stage." + std::to_string(s) + ".plan");
        std::vector<std::int64_t> in_shape = (s == 0)
                                                 ? std::vector<std::int64_t>{1, cur_ch, cur_fr}
                                                 : std::vector<std::int64_t>{1, cur_ch, 1, cur_fr};
        const auto outs =
            v_mod->forward({{"input", Tensor{cur_buf.data(), in_shape, DType::kFloat32}}});
        if (s == 0)
            cur_ch = config_.vocoder_initial_channel / 2;
        else
            cur_ch /= 2;
        cur_fr *= config_.vocoder_upsample_rates[static_cast<std::size_t>(s)];
        if (s + 1 == config_.vocoder_stages) {
            cur_buf = copy_f32(outs, "waveform", {1, cur_fr});
        } else {
            cur_buf = copy_f32(outs, "hidden_out", {1, cur_ch, 1, cur_fr});
        }
    }

    const auto t_end = Clock::now();
    const double setup_ms =
        std::chrono::duration<double, std::milli>(t_infer_start - t_start).count();
    const double infer_ms =
        std::chrono::duration<double, std::milli>(t_end - t_infer_start).count();

    internal::AudioVideoResult res;
    res.video.frames.num_frames = static_cast<std::uint32_t>(config_.num_frames);
    res.video.frames.height = static_cast<std::uint32_t>(config_.height);
    res.video.frames.width = static_cast<std::uint32_t>(config_.width);
    res.video.frames.channels = 3;
    res.video.frames.pixels = std::move(video_thwc);
    res.video.timestamps_seconds.resize(static_cast<std::size_t>(config_.num_frames));
    for (std::int32_t f = 0; f < config_.num_frames; ++f)
        res.video.timestamps_seconds[static_cast<std::size_t>(f)] = static_cast<double>(f) / fps;
    res.video.conditioned_prefix_frames = 0;
    res.video.setup_ms = setup_ms;
    res.video.inference_ms = infer_ms;

    for (float& s : cur_buf)
        s = std::clamp(s, -1.0F, 1.0F);
    res.audio.samples = std::move(cur_buf);
    res.audio.sample_rate = static_cast<std::uint32_t>(config_.audio_sample_rate);
    res.audio.channels = 1;
    res.audio.setup_ms = setup_ms;
    res.audio.inference_ms = infer_ms;
    res.audio_start_seconds = 0.0;

    return res;
}

} // namespace trtmc::kandinsky6

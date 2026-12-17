/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::irodori_tts {
namespace {

using Shape = std::vector<std::int64_t>;

struct BindingSpec {
    std::string name;
    DType dtype;
    Shape shape;
};

std::vector<char> require_section(const BundleReader& reader, const char* name) {
    const auto* info = reader.find_section(name);
    if (!info || info->length == 0)
        throw std::runtime_error(std::string("Irodori-TTS missing bundle section: ") + name);
    return reader.read_section(name);
}

std::vector<char> require_exact_section(const BundleReader& reader, const char* name,
                                        std::uint64_t expected_bytes) {
    const auto* info = reader.find_section(name);
    if (!info || info->length == 0)
        throw std::runtime_error(std::string("Irodori-TTS missing bundle section: ") + name);
    if (info->length != expected_bytes) {
        throw std::runtime_error(std::string("Irodori-TTS section size mismatch for ") + name);
    }
    return reader.read_section(name);
}

void check_bindings(const std::vector<TensorInfo>& actual,
                    std::initializer_list<BindingSpec> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("Irodori-TTS unexpected number of engine bindings");
    for (const auto& spec : expected) {
        const auto found =
            std::find_if(actual.begin(), actual.end(),
                         [&](const TensorInfo& tensor) { return tensor.name == spec.name; });
        if (found == actual.end() || found->dtype != spec.dtype ||
            found->shape.size() != spec.shape.size() ||
            !std::equal(found->shape.begin(), found->shape.end(), spec.shape.begin(),
                        [](std::int64_t a, std::int64_t e) { return e == -1 || a == e; })) {
            throw std::runtime_error("Irodori-TTS invalid engine binding: " + spec.name);
        }
    }
}

void check_profile(const ITrtModule& module, const char* name, const Shape& min_shape,
                   const Shape& max_shape) {
    if (!module.input_is_dynamic(name) || module.optimization_profile_count() != 1)
        throw std::runtime_error(std::string("Irodori-TTS invalid engine profile: ") + name);
    const Shape actual_min = module.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
    const Shape actual_opt = module.input_profile_shape(name, 0, ProfileShapeSelector::kOpt);
    const Shape actual_max = module.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
    if (actual_min != min_shape || actual_max != max_shape || actual_opt.size() != min_shape.size())
        throw std::runtime_error(std::string("Irodori-TTS invalid engine profile: ") + name);
    for (std::size_t i = 0; i < min_shape.size(); ++i) {
        if (actual_opt[i] < actual_min[i] || actual_opt[i] > actual_max[i])
            throw std::runtime_error(std::string("Irodori-TTS invalid opt profile: ") + name);
    }
}

void check_max_output_shape(const ITrtModule& module, const char* name, const Shape& expected) {
    if (module.tensor_shape(name) != expected)
        throw std::runtime_error(std::string("Irodori-TTS invalid max output shape: ") + name);
}

} // namespace
} // namespace trtmc::irodori_tts

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::irodori_tts;

    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("irodori_tts does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_speech")
        throw std::invalid_argument("Irodori-TTS requires task=text_to_speech");

    const auto runtime_raw = require_section(context.reader, "runtime.json");
    const RuntimeConfig cfg =
        parse_runtime_config(std::string_view(runtime_raw.data(), runtime_raw.size()));

    const auto tok_raw = require_section(context.reader, "tokenizer.json");
    UnigramTokenizer tokenizer(std::string_view(tok_raw.data(), tok_raw.size()));
    if (static_cast<std::int64_t>(tokenizer.base_vocab_size()) != cfg.base_vocab_size)
        throw std::runtime_error("Irodori-TTS tokenizer.json base vocab size mismatch");
    if (static_cast<std::int64_t>(tokenizer.vocab_size()) != cfg.vocab_size)
        throw std::runtime_error("Irodori-TTS tokenizer.json vocab size mismatch");
    if (tokenizer.unk_id() != cfg.unk_token_id)
        throw std::runtime_error("Irodori-TTS tokenizer.json unk_id mismatch");
    for (std::size_t i = 0; i < cfg.scope_open_ids.size(); ++i) {
        const std::string_view open_tok = tokenizer.added_token_content(cfg.scope_open_ids[i]);
        const std::string_view close_tok = tokenizer.added_token_content(cfg.scope_close_ids[i]);
        if (open_tok.size() < 3 || open_tok.front() != '<' || open_tok.back() != '>' ||
            open_tok[1] == '/' || close_tok.size() != open_tok.size() + 1 ||
            close_tok.substr(0, 2) != "</" || close_tok.substr(2) != open_tok.substr(1)) {
            throw std::runtime_error("Irodori-TTS mismatched scope tag pair in tokenizer.json");
        }
    }

    const auto expected_bracket_bytes = static_cast<std::uint64_t>(cfg.vocab_size);
    const auto bracket_raw =
        require_exact_section(context.reader, "bracket_codes.bin", expected_bracket_bytes);
    std::vector<std::int8_t> bracket_codes(static_cast<std::size_t>(cfg.vocab_size));
    std::memcpy(bracket_codes.data(), bracket_raw.data(), bracket_raw.size());

    const auto expected_unit_head_bytes =
        static_cast<std::uint64_t>(2 * cfg.duration_hidden_dim + 1) * sizeof(float);
    const auto unit_head_raw =
        require_exact_section(context.reader, "duration_unit_head.bin", expected_unit_head_bytes);
    DurationUnitHead unit_head = parse_unit_head(unit_head_raw, cfg.duration_hidden_dim);

    auto load_engine = [&](const char* name) {
        const auto plan = require_section(context.reader, name);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Irodori-TTS could not load engine: ") + name);
        module->set_timing_label(name);
        return module;
    };

    Engines engines;
    engines.text_encoder = load_engine("text_encoder.plan");
    check_bindings(
        engines.text_encoder->input_info(),
        {{"input_ids", DType::kInt32, {1, -1}}, {"attention_mask", DType::kInt32, {1, -1}}});
    check_bindings(engines.text_encoder->output_info(),
                   {{"text_states", DType::kFloat32, {1, -1, cfg.text_dim}}});
    check_profile(*engines.text_encoder, "input_ids", {1, 1}, {1, cfg.max_text_len});
    check_profile(*engines.text_encoder, "attention_mask", {1, 1}, {1, cfg.max_text_len});
    check_max_output_shape(*engines.text_encoder, "text_states",
                           {1, cfg.max_text_len, cfg.text_dim});

    engines.caption_encoder = load_engine("caption_encoder.plan");
    check_bindings(
        engines.caption_encoder->input_info(),
        {{"input_ids", DType::kInt32, {1, -1}}, {"attention_mask", DType::kInt32, {1, -1}}});
    check_bindings(engines.caption_encoder->output_info(),
                   {{"voice_states", DType::kFloat32, {1, -1, cfg.caption_dim}},
                    {"style_states", DType::kFloat32, {1, -1, cfg.caption_dim}}});
    check_profile(*engines.caption_encoder, "input_ids", {1, 1}, {1, cfg.max_caption_len});
    check_profile(*engines.caption_encoder, "attention_mask", {1, 1}, {1, cfg.max_caption_len});
    check_max_output_shape(*engines.caption_encoder, "voice_states",
                           {1, cfg.max_caption_len, cfg.caption_dim});
    check_max_output_shape(*engines.caption_encoder, "style_states",
                           {1, cfg.max_caption_len, cfg.caption_dim});

    engines.duration_predictor = load_engine("duration_predictor.plan");
    check_bindings(engines.duration_predictor->input_info(),
                   {{"text_states", DType::kFloat32, {1, -1, cfg.text_dim}},
                    {"voice_vec", DType::kFloat32, {1, cfg.caption_dim}},
                    {"style_vec", DType::kFloat32, {1, cfg.caption_dim}}});
    check_bindings(engines.duration_predictor->output_info(),
                   {{"hidden", DType::kFloat32, {1, -1, cfg.duration_hidden_dim}},
                    {"token_logits", DType::kFloat32, {1, -1}},
                    {"scope_alpha", DType::kFloat32, {1, -1}}});
    check_profile(*engines.duration_predictor, "text_states", {1, 1, cfg.text_dim},
                  {1, cfg.max_text_len, cfg.text_dim});
    if (engines.duration_predictor->input_is_dynamic("voice_vec") ||
        engines.duration_predictor->input_is_dynamic("style_vec")) {
        throw std::runtime_error("Irodori-TTS duration_predictor caption vecs must be static");
    }
    check_max_output_shape(*engines.duration_predictor, "hidden",
                           {1, cfg.max_text_len, cfg.duration_hidden_dim});
    check_max_output_shape(*engines.duration_predictor, "token_logits", {1, cfg.max_text_len});
    check_max_output_shape(*engines.duration_predictor, "scope_alpha", {1, cfg.max_text_len});

    engines.context_proj = load_engine("context_proj.plan");
    check_bindings(engines.context_proj->input_info(),
                   {{"text_states", DType::kFloat32, {1, -1, cfg.text_dim}},
                    {"voice_states", DType::kFloat32, {1, -1, cfg.caption_dim}},
                    {"style_states", DType::kFloat32, {1, -1, cfg.caption_dim}}});
    check_bindings(
        engines.context_proj->output_info(),
        {{"text_k", DType::kFloat32, {cfg.num_layers, cfg.num_heads, -1, cfg.head_dim}},
         {"text_v", DType::kFloat32, {cfg.num_layers, cfg.num_heads, -1, cfg.head_dim}},
         {"voice_k", DType::kFloat32, {cfg.num_layers, cfg.num_heads, -1, cfg.head_dim}},
         {"voice_v", DType::kFloat32, {cfg.num_layers, cfg.num_heads, -1, cfg.head_dim}},
         {"style_k", DType::kFloat32, {cfg.num_layers, cfg.num_heads, -1, cfg.head_dim}},
         {"style_v", DType::kFloat32, {cfg.num_layers, cfg.num_heads, -1, cfg.head_dim}}});
    check_profile(*engines.context_proj, "text_states", {1, 1, cfg.text_dim},
                  {1, cfg.max_text_len, cfg.text_dim});
    check_profile(*engines.context_proj, "voice_states", {1, 1, cfg.caption_dim},
                  {1, cfg.max_voice_len, cfg.caption_dim});
    check_profile(*engines.context_proj, "style_states", {1, 1, cfg.caption_dim},
                  {1, cfg.max_style_len, cfg.caption_dim});
    check_max_output_shape(*engines.context_proj, "text_k",
                           {cfg.num_layers, cfg.num_heads, cfg.max_text_len, cfg.head_dim});
    check_max_output_shape(*engines.context_proj, "text_v",
                           {cfg.num_layers, cfg.num_heads, cfg.max_text_len, cfg.head_dim});
    check_max_output_shape(*engines.context_proj, "voice_k",
                           {cfg.num_layers, cfg.num_heads, cfg.max_voice_len, cfg.head_dim});
    check_max_output_shape(*engines.context_proj, "voice_v",
                           {cfg.num_layers, cfg.num_heads, cfg.max_voice_len, cfg.head_dim});
    check_max_output_shape(*engines.context_proj, "style_k",
                           {cfg.num_layers, cfg.num_heads, cfg.max_style_len, cfg.head_dim});
    check_max_output_shape(*engines.context_proj, "style_v",
                           {cfg.num_layers, cfg.num_heads, cfg.max_style_len, cfg.head_dim});

    engines.dit = load_engine("dit.plan");
    check_bindings(
        engines.dit->input_info(),
        {{"x_t", DType::kFloat32, {-1, -1, cfg.latent_dim}},
         {"t", DType::kFloat32, {-1}},
         {"ctx_k", DType::kFloat32, {cfg.num_layers, -1, cfg.num_heads, -1, cfg.head_dim}},
         {"ctx_v", DType::kFloat32, {cfg.num_layers, -1, cfg.num_heads, -1, cfg.head_dim}},
         {"attn_mask", DType::kFloat32, {-1, 1, 1, -1}}});
    check_bindings(engines.dit->output_info(),
                   {{"velocity", DType::kFloat32, {-1, -1, cfg.latent_dim}}});
    check_profile(*engines.dit, "x_t", {1, 1, cfg.latent_dim},
                  {cfg.max_cfg_batch, cfg.max_latent_frames, cfg.latent_dim});
    check_profile(*engines.dit, "t", {1}, {cfg.max_cfg_batch});
    check_profile(
        *engines.dit, "ctx_k", {cfg.num_layers, 1, cfg.num_heads, 1, cfg.head_dim},
        {cfg.num_layers, cfg.max_cfg_batch, cfg.num_heads, cfg.max_ctx_len, cfg.head_dim});
    check_profile(
        *engines.dit, "ctx_v", {cfg.num_layers, 1, cfg.num_heads, 1, cfg.head_dim},
        {cfg.num_layers, cfg.max_cfg_batch, cfg.num_heads, cfg.max_ctx_len, cfg.head_dim});
    check_profile(*engines.dit, "attn_mask", {1, 1, 1, 2},
                  {cfg.max_cfg_batch, 1, 1, cfg.max_latent_frames + cfg.max_ctx_len});
    check_max_output_shape(*engines.dit, "velocity",
                           {cfg.max_cfg_batch, cfg.max_latent_frames, cfg.latent_dim});

    engines.dacvae_decoder = load_engine("dacvae_decoder.plan");
    check_bindings(engines.dacvae_decoder->input_info(),
                   {{"latents", DType::kFloat32, {1, cfg.latent_dim, -1}}});
    check_bindings(engines.dacvae_decoder->output_info(), {{"pcm", DType::kFloat32, {1, 1, -1}}});
    check_profile(*engines.dacvae_decoder, "latents", {1, cfg.latent_dim, 1},
                  {1, cfg.latent_dim, cfg.max_latent_frames});
    check_max_output_shape(*engines.dacvae_decoder, "pcm",
                           {1, 1, cfg.max_latent_frames * cfg.hop_length});

    Assets assets{cfg, std::move(bracket_codes), std::move(unit_head), std::move(tokenizer)};
    return new Pipeline(std::move(engines), std::move(assets));
}

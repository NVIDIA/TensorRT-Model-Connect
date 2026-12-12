/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/glm_image/runtime/pipeline.h"

#include "families/glm_image/runtime/ar_sampling.h"
#include "families/glm_image/runtime/glyph_tokenizer.h"
#include "families/glm_image/runtime/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::glm_image {
namespace {

using Clock = std::chrono::steady_clock;
using internal::ConfigError;
using internal::ConfigField;
using internal::ConfigKind;

constexpr float kMaskedScore = -1.0e9F;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void require_tensor_spec(const ITrtModule& module, bool is_input, const std::string& name,
                         const std::vector<std::int64_t>& expected_shape, DType expected_dtype,
                         const char* engine) {
    const bool exists = is_input ? module.has_input(name) : module.has_output(name);
    if (!exists) {
        throw std::runtime_error(std::string("glm_image ") + engine + " missing tensor: " + name);
    }
    if (module.tensor_dtype(name) != expected_dtype) {
        throw std::runtime_error(std::string("glm_image ") + engine +
                                 " dtype mismatch for tensor: " + name);
    }
    const auto shape = module.tensor_shape(name);
    if (shape.size() != expected_shape.size()) {
        throw std::runtime_error(std::string("glm_image ") + engine +
                                 " rank mismatch for tensor: " + name);
    }
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (expected_shape[i] != -1 && shape[i] != expected_shape[i]) {
            throw std::runtime_error(std::string("glm_image ") + engine +
                                     " shape mismatch for tensor: " + name);
        }
    }
}

void require_profile_bounds(const ITrtModule& module, const std::string& name, std::size_t axis,
                            std::int64_t required_min, std::int64_t required_max,
                            const char* engine) {
    if (module.optimization_profile_count() < 1)
        throw std::runtime_error(std::string("glm_image ") + engine +
                                 " has no optimization profile");
    const auto lo = module.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
    const auto hi = module.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
    if (axis >= lo.size() || axis >= hi.size() || lo[axis] > required_min ||
        hi[axis] < required_max) {
        throw std::runtime_error(std::string("glm_image ") + engine +
                                 " optimization profile does not cover required bounds for " +
                                 name);
    }
}

std::vector<float> copy_f32_output(const TensorMap& outputs, const char* name, std::size_t count,
                                   const char* engine) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.data == nullptr || it->second.dtype != DType::kFloat32 ||
        it->second.numel() != count) {
        throw std::runtime_error(std::string("glm_image ") + engine +
                                 " returned unexpected output: " + name);
    }
    const auto* ptr = static_cast<const float*>(it->second.data);
    return std::vector<float>(ptr, ptr + count);
}

std::string indexed_name(const char* prefix, std::int32_t layer) {
    return std::string(prefix) + std::to_string(layer);
}

} // namespace

Pipeline::Pipeline(Engines engines, std::unique_ptr<GlmBpeTokenizer> tokenizer,
                   std::vector<char> ar_embeddings, RuntimeConfig config)
    : engines_(std::move(engines)), tokenizer_(std::move(tokenizer)),
      ar_embeddings_(std::move(ar_embeddings)), config_(std::move(config)) {
    if (!engines_.ar_decoder || !engines_.text_encoder || !engines_.denoiser ||
        !engines_.vae_decoder || !tokenizer_) {
        throw std::invalid_argument("glm_image requires four engines and a tokenizer");
    }

    // Validate tokenizer IDs and fixed T2I prompt suffix capacity against runtime.json.
    if (tokenizer_->token_id(config_.ar.bos_token) != config_.ar.bos_token_id ||
        tokenizer_->token_id(config_.ar.eos_token) != config_.ar.eos_token_id ||
        tokenizer_->token_id(config_.ar.grid_bos_token) != config_.ar.grid_bos_token_id ||
        tokenizer_->token_id(config_.ar.grid_eos_token) != config_.ar.grid_eos_token_id ||
        tokenizer_->total_vocab_size() > config_.ar.vocab_size) {
        throw std::runtime_error("glm_image tokenizer.json disagrees with runtime.json");
    }
    const std::int32_t max_new = config_.ar_max_new_tokens();
    if (max_new >= config_.max_ar_seq_len)
        throw std::runtime_error("glm_image max_ar_seq_len cannot fit AR generation tokens");
    const auto suffix_ids =
        tokenizer_->encode(format_ar_t2i_prompt("", config_),
                           static_cast<std::size_t>(config_.max_ar_seq_len - max_new));
    if (suffix_ids.empty() ||
        static_cast<std::int64_t>(suffix_ids.size()) + max_new > config_.max_ar_seq_len) {
        throw std::runtime_error("glm_image max_ar_seq_len cannot fit required AR prompt suffix");
    }

    // Validate AR embedding table byte size.
    const std::size_t embed_elem_bytes = dtype_size(config_.ar.embed_dtype);
    const std::size_t expected_embed_bytes = static_cast<std::size_t>(config_.ar.vocab_size) *
                                             static_cast<std::size_t>(config_.ar.hidden_size) *
                                             embed_elem_bytes;
    if (ar_embeddings_.size() != expected_embed_bytes) {
        throw std::runtime_error(
            "glm_image ar_embeddings.bin byte size does not match runtime.json");
    }

    // Validate AR decoder engine contract.
    const std::int64_t half_rot = config_.ar.rotary_dim / 2;
    require_tensor_spec(*engines_.ar_decoder, true, "inputs_embeds", {-1, config_.ar.hidden_size},
                        DType::kFloat32, "ar_decoder");
    require_tensor_spec(*engines_.ar_decoder, true, "rotary_cos", {-1, half_rot}, DType::kFloat32,
                        "ar_decoder");
    require_tensor_spec(*engines_.ar_decoder, true, "rotary_sin", {-1, half_rot}, DType::kFloat32,
                        "ar_decoder");
    require_tensor_spec(*engines_.ar_decoder, true, "attn_mask", {1, 1, -1, -1}, DType::kFloat32,
                        "ar_decoder");
    require_tensor_spec(*engines_.ar_decoder, false, "logits", {1, config_.ar.vision_vocab_size},
                        DType::kFloat32, "ar_decoder");
    require_profile_bounds(*engines_.ar_decoder, "inputs_embeds", 0, 1, config_.max_ar_seq_len,
                           "ar_decoder");
    require_profile_bounds(*engines_.ar_decoder, "rotary_cos", 0, 1, config_.max_ar_seq_len,
                           "ar_decoder");
    require_profile_bounds(*engines_.ar_decoder, "rotary_sin", 0, 1, config_.max_ar_seq_len,
                           "ar_decoder");
    require_profile_bounds(*engines_.ar_decoder, "attn_mask", 2, 1, config_.max_ar_seq_len,
                           "ar_decoder");
    require_profile_bounds(*engines_.ar_decoder, "attn_mask", 3, 2, config_.max_ar_seq_len + 1,
                           "ar_decoder");
    for (std::int32_t layer = 0; layer < config_.ar.num_layers; ++layer) {
        const auto pk = indexed_name("past_key_", layer);
        const auto pv = indexed_name("past_value_", layer);
        require_tensor_spec(*engines_.ar_decoder, true, pk,
                            {-1, config_.ar.num_key_value_heads, config_.ar.head_dim},
                            config_.compute_dtype, "ar_decoder");
        require_tensor_spec(*engines_.ar_decoder, true, pv,
                            {-1, config_.ar.num_key_value_heads, config_.ar.head_dim},
                            config_.compute_dtype, "ar_decoder");
        require_profile_bounds(*engines_.ar_decoder, pk, 0, 1, config_.max_ar_seq_len,
                               "ar_decoder");
        require_profile_bounds(*engines_.ar_decoder, pv, 0, 1, config_.max_ar_seq_len,
                               "ar_decoder");
        require_tensor_spec(*engines_.ar_decoder, false, indexed_name("present_key_", layer),
                            {-1, config_.ar.num_key_value_heads, config_.ar.head_dim},
                            config_.compute_dtype, "ar_decoder");
        require_tensor_spec(*engines_.ar_decoder, false, indexed_name("present_value_", layer),
                            {-1, config_.ar.num_key_value_heads, config_.ar.head_dim},
                            config_.compute_dtype, "ar_decoder");
    }

    // Validate ByT5 text encoder contract.
    require_tensor_spec(*engines_.text_encoder, true, "input_ids", {1, -1}, DType::kInt32,
                        "text_encoder");
    require_tensor_spec(*engines_.text_encoder, true, "relative_buckets", {-1, -1}, DType::kInt32,
                        "text_encoder");
    require_tensor_spec(*engines_.text_encoder, false, "hidden_states",
                        {1, -1, config_.byt5.d_model}, DType::kFloat32, "text_encoder");
    require_profile_bounds(*engines_.text_encoder, "input_ids", 1, 1, config_.max_glyph_seq_len,
                           "text_encoder");
    require_profile_bounds(*engines_.text_encoder, "relative_buckets", 0, 1,
                           config_.max_glyph_seq_len, "text_encoder");
    require_profile_bounds(*engines_.text_encoder, "relative_buckets", 1, 1,
                           config_.max_glyph_seq_len, "text_encoder");

    // Validate DiT denoiser contract.
    require_tensor_spec(*engines_.denoiser, true, "latents",
                        {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                        DType::kFloat32, "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "encoder_hidden_states",
                        {1, -1, config_.byt5.d_model}, DType::kFloat32, "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "prior_token_id", {1, config_.image_seq_len()},
                        DType::kInt32, "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "prior_token_drop", {1}, DType::kInt32,
                        "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "timestep", {1}, DType::kFloat32, "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "target_size", {1, 2}, DType::kFloat32,
                        "denoiser");
    require_tensor_spec(*engines_.denoiser, true, "crop_coords", {1, 2}, DType::kFloat32,
                        "denoiser");
    require_tensor_spec(*engines_.denoiser, false, "velocity",
                        {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                        DType::kFloat32, "denoiser");
    require_profile_bounds(*engines_.denoiser, "encoder_hidden_states", 1, 1,
                           config_.max_glyph_seq_len, "denoiser");

    // Validate VAE decoder contract.
    require_tensor_spec(*engines_.vae_decoder, true, "latents",
                        {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                        DType::kFloat32, "vae_decoder");
    require_tensor_spec(*engines_.vae_decoder, false, "image",
                        {1, config_.image_channels, config_.image_height, config_.image_width},
                        DType::kFloat32, "vae_decoder");

    // Allocate device KV caches and a 1-row zeroed dummy buffer for unified AR prefill.
    cache_row_bytes_ = static_cast<std::size_t>(config_.ar.num_key_value_heads) *
                       static_cast<std::size_t>(config_.ar.head_dim) *
                       dtype_size(config_.compute_dtype);
    const std::vector<std::int64_t> dummy_shape{1, config_.ar.num_key_value_heads,
                                                config_.ar.head_dim};
    dummy_kv_ = DeviceTensor(dummy_shape, config_.compute_dtype, engines_.stream.get());
    if (!dummy_kv_.ok() || cudaMemsetAsync(dummy_kv_.data(), 0, cache_row_bytes_,
                                           engines_.stream.get()) != cudaSuccess) {
        throw std::runtime_error("glm_image failed to allocate dummy KV buffer");
    }

    const std::vector<std::int64_t> cache_shape{
        config_.max_ar_seq_len, config_.ar.num_key_value_heads, config_.ar.head_dim};
    key_cache_.reserve(static_cast<std::size_t>(config_.ar.num_layers));
    value_cache_.reserve(static_cast<std::size_t>(config_.ar.num_layers));
    for (std::int32_t layer = 0; layer < config_.ar.num_layers; ++layer) {
        key_cache_.emplace_back(cache_shape, config_.compute_dtype, engines_.stream.get());
        value_cache_.emplace_back(cache_shape, config_.compute_dtype, engines_.stream.get());
        if (!key_cache_.back().ok() || !value_cache_.back().ok())
            throw std::runtime_error("glm_image failed to allocate AR KV cache");
    }

    fields_ = {
        {"seed", ConfigKind::I64, std::int64_t{0}, "Seed for AR sampling and Gaussian latents"},
        {"num_steps", ConfigKind::I64, std::int64_t{config_.scheduler.default_num_steps},
         "Number of FlowMatch Euler denoising steps"},
        {"cfg_scale", ConfigKind::F64, config_.scheduler.default_cfg_scale,
         "Classifier-free guidance scale; CFG is active when > 1.0"},
        {"height", ConfigKind::I64, std::int64_t{config_.image_height},
         "Output image height in pixels (fixed by the bundle)"},
        {"width", ConfigKind::I64, std::int64_t{config_.image_width},
         "Output image width in pixels (fixed by the bundle)"},
        {"ar_do_sample", ConfigKind::Bool, config_.ar.default_do_sample,
         "Enable stochastic sampling in the AR prior-token stage (false selects greedy)"},
        {"ar_temperature", ConfigKind::F64, config_.ar.default_temperature,
         "Sampling temperature for the AR stage (>= 0; 0 selects greedy)"},
        {"ar_top_p", ConfigKind::F64, config_.ar.default_top_p,
         "Nucleus top-p probability cutoff for the AR stage in (0, 1]"},
        {"ar_top_k", ConfigKind::I64, std::int64_t{config_.ar.default_top_k},
         "Top-k cutoff for the AR stage (>= 0; 0 uses full vision vocab; retains ties at the "
         "cutoff)"},
    };
}

Pipeline::~Pipeline() {
    engines_.vae_decoder.reset();
    engines_.denoiser.reset();
    engines_.text_encoder.reset();
    engines_.ar_decoder.reset();
    key_cache_.clear();
    value_cache_.clear();
    dummy_kv_ = DeviceTensor();
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(
        *this, Span<const ConfigField>{fields_.data(), fields_.size()})};
}

GenerationSettings Pipeline::resolve_settings(internal::ConfigView config) const {
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);

    GenerationSettings s;
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    if (seed < 0)
        throw ConfigError("glm_image seed must be non-negative");
    s.seed = static_cast<std::uint64_t>(seed);

    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    if (steps < 1 || steps >= config_.scheduler.num_train_timesteps) {
        throw ConfigError("glm_image num_steps must be in [1, " +
                          std::to_string(config_.scheduler.num_train_timesteps - 1) + "]");
    }
    s.num_steps = static_cast<std::int32_t>(steps);

    const auto cfg_scale = *internal::config_get<double>(config, fields, "cfg_scale");
    if (!std::isfinite(cfg_scale) || cfg_scale < 0.0 ||
        cfg_scale > static_cast<double>(std::numeric_limits<float>::max())) {
        throw ConfigError("glm_image cfg_scale must be a finite non-negative float32");
    }
    s.cfg_scale = cfg_scale;

    const auto h = *internal::config_get<std::int64_t>(config, fields, "height");
    const auto w = *internal::config_get<std::int64_t>(config, fields, "width");
    if (h != config_.image_height || w != config_.image_width) {
        throw ConfigError("glm_image bundle generates " + std::to_string(config_.image_width) +
                          "x" + std::to_string(config_.image_height) +
                          " images; rebuild for another resolution");
    }

    s.ar_do_sample = *internal::config_get<bool>(config, fields, "ar_do_sample");
    s.ar_temperature = *internal::config_get<double>(config, fields, "ar_temperature");
    if (!std::isfinite(s.ar_temperature) || s.ar_temperature < 0.0 ||
        s.ar_temperature > static_cast<double>(std::numeric_limits<float>::max())) {
        throw ConfigError("glm_image ar_temperature must be finite and >= 0");
    }
    s.ar_top_p = *internal::config_get<double>(config, fields, "ar_top_p");
    if (!std::isfinite(s.ar_top_p) || !(s.ar_top_p > 0.0 && s.ar_top_p <= 1.0))
        throw ConfigError("glm_image ar_top_p must be in (0, 1]");
    const auto top_k = *internal::config_get<std::int64_t>(config, fields, "ar_top_k");
    if (top_k < 0 || top_k > config_.ar.vision_vocab_size) {
        throw ConfigError("glm_image ar_top_k must be in [0, " +
                          std::to_string(config_.ar.vision_vocab_size) + "]");
    }
    s.ar_top_k = static_cast<std::int32_t>(top_k);
    return s;
}

void Pipeline::gather_ar_embedding(std::int32_t token_id, float* dst) const {
    if (token_id < 0 || token_id >= config_.ar.vocab_size)
        throw std::out_of_range("glm_image AR token_id outside embedding table");
    const std::size_t h = static_cast<std::size_t>(config_.ar.hidden_size);
    if (config_.ar.embed_dtype == DType::kFloat32) {
        const auto* src = reinterpret_cast<const float*>(ar_embeddings_.data()) +
                          static_cast<std::size_t>(token_id) * h;
        std::memcpy(dst, src, h * sizeof(float));
        return;
    }
    const auto* src = reinterpret_cast<const unsigned char*>(ar_embeddings_.data()) +
                      static_cast<std::size_t>(token_id) * h * 2u;
    for (std::size_t i = 0; i < h; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[2u * i]) |
                                   (static_cast<std::uint32_t>(src[2u * i + 1u]) << 8);
        const std::uint32_t wide = bits << 16;
        std::memcpy(dst + i, &wide, sizeof(float));
    }
}

std::vector<std::int32_t> Pipeline::generate_prior_tokens(std::string_view prompt,
                                                          const GenerationSettings& settings) {
    const std::string formatted = format_ar_t2i_prompt(prompt, config_);
    const std::int32_t max_new = config_.ar_max_new_tokens();
    if (max_new >= config_.max_ar_seq_len)
        throw std::runtime_error("glm_image max_ar_seq_len cannot hold AR generation tokens");
    const std::size_t max_prompt_tokens =
        static_cast<std::size_t>(config_.max_ar_seq_len - max_new);
    const auto prompt_ids = tokenizer_->encode(formatted, max_prompt_tokens);
    if (prompt_ids.empty())
        throw std::invalid_argument("glm_image formatted AR prompt tokenized to empty sequence");

    const std::int32_t prefill_len = static_cast<std::int32_t>(prompt_ids.size());
    const std::size_t h = static_cast<std::size_t>(config_.ar.hidden_size);
    const std::int64_t half_rot = config_.ar.rotary_dim / 2;

    std::vector<float> prefill_embeds(static_cast<std::size_t>(prefill_len) * h);
    for (std::int32_t i = 0; i < prefill_len; ++i)
        gather_ar_embedding(prompt_ids[static_cast<std::size_t>(i)],
                            prefill_embeds.data() + static_cast<std::size_t>(i) * h);
    auto prefill_rope = build_ar_prefill_rope(prefill_len, config_.ar);

    // Unified prefill mask [1, 1, S, 1 + S]: column 0 masks dummy past row, columns 1..S are
    // causal.
    const std::int32_t cols = prefill_len + 1;
    std::vector<float> prefill_mask(
        static_cast<std::size_t>(prefill_len) * static_cast<std::size_t>(cols), kMaskedScore);
    for (std::int32_t row = 0; row < prefill_len; ++row) {
        for (std::int32_t col = 0; col <= row; ++col) {
            prefill_mask[static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                         static_cast<std::size_t>(col + 1)] = 0.0F;
        }
    }

    auto run_ar_step = [&](const std::vector<float>& embeds, const std::vector<float>& cos,
                           const std::vector<float>& sin, const std::vector<float>& mask,
                           std::int64_t rows, std::int64_t past_rows, std::size_t write_offset,
                           bool use_dummy_past) -> std::vector<float> {
        if (write_offset + static_cast<std::size_t>(rows) >
            static_cast<std::size_t>(config_.max_ar_seq_len)) {
            throw std::runtime_error("glm_image AR KV cache capacity exceeded");
        }
        const std::vector<std::int64_t> past_shape{past_rows, config_.ar.num_key_value_heads,
                                                   config_.ar.head_dim};
        for (std::int32_t layer = 0; layer < config_.ar.num_layers; ++layer) {
            const std::size_t idx = static_cast<std::size_t>(layer);
            void* k_in = use_dummy_past ? dummy_kv_.data() : key_cache_[idx].data();
            void* v_in = use_dummy_past ? dummy_kv_.data() : value_cache_[idx].data();
            engines_.ar_decoder->bind_external(indexed_name("past_key_", layer), k_in, past_shape);
            engines_.ar_decoder->bind_external(indexed_name("past_value_", layer), v_in,
                                               past_shape);
        }

        cudaStream_t stream = engines_.stream.get();
        DeviceTensor d_embeds({rows, config_.ar.hidden_size}, DType::kFloat32, stream);
        DeviceTensor d_cos({rows, half_rot}, DType::kFloat32, stream);
        DeviceTensor d_sin({rows, half_rot}, DType::kFloat32, stream);
        DeviceTensor d_mask({1, 1, rows, past_rows + rows}, DType::kFloat32, stream);
        if (!d_embeds.copy_from_host(embeds.data()) || !d_cos.copy_from_host(cos.data()) ||
            !d_sin.copy_from_host(sin.data()) || !d_mask.copy_from_host(mask.data())) {
            throw std::runtime_error("glm_image failed to upload AR inputs to GPU");
        }
        DeviceTensorMap dev_in;
        dev_in["inputs_embeds"] = &d_embeds;
        dev_in["rotary_cos"] = &d_cos;
        dev_in["rotary_sin"] = &d_sin;
        dev_in["attn_mask"] = &d_mask;

        (void)engines_.ar_decoder->forward_device(dev_in);
        const std::size_t copy_bytes = static_cast<std::size_t>(rows) * cache_row_bytes_;
        for (std::int32_t layer = 0; layer < config_.ar.num_layers; ++layer) {
            const std::size_t idx = static_cast<std::size_t>(layer);
            const auto k_name = indexed_name("present_key_", layer);
            const auto v_name = indexed_name("present_value_", layer);
            const void* k_src = engines_.ar_decoder->device_ptr(k_name);
            const void* v_src = engines_.ar_decoder->device_ptr(v_name);
            const auto k_shape = engines_.ar_decoder->tensor_shape(k_name);
            const auto v_shape = engines_.ar_decoder->tensor_shape(v_name);
            const auto valid_kv_shape = [&](const std::vector<std::int64_t>& s) {
                return s.size() == 3 &&
                       (s[0] == -1 || s[0] == rows || s[0] == config_.max_ar_seq_len) &&
                       s[1] == config_.ar.num_key_value_heads && s[2] == config_.ar.head_dim;
            };
            if (k_src == nullptr || v_src == nullptr || !valid_kv_shape(k_shape) ||
                !valid_kv_shape(v_shape) ||
                engines_.ar_decoder->tensor_dtype(k_name) != config_.compute_dtype ||
                engines_.ar_decoder->tensor_dtype(v_name) != config_.compute_dtype) {
                throw std::runtime_error(
                    "glm_image ar_decoder returned unexpected present KV shape or dtype");
            }
            auto* k_dst =
                static_cast<char*>(key_cache_[idx].data()) + write_offset * cache_row_bytes_;
            auto* v_dst =
                static_cast<char*>(value_cache_[idx].data()) + write_offset * cache_row_bytes_;
            if (cudaMemcpyAsync(k_dst, k_src, copy_bytes, cudaMemcpyDeviceToDevice, stream) !=
                    cudaSuccess ||
                cudaMemcpyAsync(v_dst, v_src, copy_bytes, cudaMemcpyDeviceToDevice, stream) !=
                    cudaSuccess) {
                throw std::runtime_error("glm_image failed to append AR KV cache");
            }
        }

        const void* log_src = engines_.ar_decoder->device_ptr("logits");
        const std::size_t vocab = static_cast<std::size_t>(config_.ar.vision_vocab_size);
        const std::vector<std::int64_t> expected_logits{1, config_.ar.vision_vocab_size};
        if (log_src == nullptr || engines_.ar_decoder->tensor_dtype("logits") != DType::kFloat32 ||
            engines_.ar_decoder->tensor_shape("logits") != expected_logits) {
            throw std::runtime_error("glm_image ar_decoder returned unexpected logits");
        }
        std::vector<float> host_logits(vocab);
        if (cudaMemcpyAsync(host_logits.data(), log_src, vocab * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            throw std::runtime_error("glm_image failed to download AR logits");
        }
        return host_logits;
    };

    auto logits = run_ar_step(prefill_embeds, prefill_rope.cos, prefill_rope.sin, prefill_mask,
                              prefill_len, 1, 0, true);

    SplitMix64 rng(settings.seed ^ 0x474C4D494D414745ULL);
    std::vector<std::int32_t> generated;
    generated.reserve(static_cast<std::size_t>(max_new));
    generated.push_back(sample_ar_token(logits.data(), config_.ar.vision_vocab_size,
                                        settings.ar_do_sample, settings.ar_temperature,
                                        settings.ar_top_p, settings.ar_top_k, rng));

    const auto decode_positions = build_ar_decode_positions(prefill_len, config_);
    std::vector<float> step_embed(h);
    std::vector<float> decode_mask;
    std::size_t filled = static_cast<std::size_t>(prefill_len);

    for (std::int32_t step = 0; step + 1 < max_new; ++step) {
        if (generated.back() == config_.ar.eos_token_id)
            break;
        if (filled >= static_cast<std::size_t>(config_.max_ar_seq_len))
            throw std::runtime_error("glm_image AR KV cache capacity exceeded");

        gather_ar_embedding(generated.back(), step_embed.data());
        auto step_rope =
            build_ar_step_rope(decode_positions[static_cast<std::size_t>(step)], config_.ar);
        decode_mask.assign(filled + 1u, 0.0F);
        logits = run_ar_step(step_embed, step_rope.cos, step_rope.sin, decode_mask, 1,
                             static_cast<std::int64_t>(filled), filled, false);
        ++filled;
        generated.push_back(sample_ar_token(logits.data(), config_.ar.vision_vocab_size,
                                            settings.ar_do_sample, settings.ar_temperature,
                                            settings.ar_top_p, settings.ar_top_k, rng));
    }

    const std::size_t offset = static_cast<std::size_t>(config_.preview_tokens());
    const std::size_t target_count = static_cast<std::size_t>(config_.target_tokens());
    if (generated.size() < offset + target_count) {
        throw std::runtime_error("glm_image AR stage terminated early (" +
                                 std::to_string(generated.size()) + " tokens, needed at least " +
                                 std::to_string(offset + target_count) + ")");
    }
    std::vector<std::int32_t> target_tokens(generated.begin() + static_cast<std::ptrdiff_t>(offset),
                                            generated.begin() +
                                                static_cast<std::ptrdiff_t>(offset + target_count));
    for (const auto tok : target_tokens) {
        if (tok < 0 || tok >= config_.ar.codebook_size) {
            throw std::runtime_error("glm_image AR stage emitted non-codebook token " +
                                     std::to_string(tok) + " inside target grid");
        }
    }
    return upsample_prior_tokens_2x(target_tokens, config_.token_h, config_.token_w);
}

std::vector<float> Pipeline::encode_glyph_embeds(std::string_view prompt,
                                                 std::int32_t& out_seq_len) {
    const auto spans = encode_glyph_prompt(prompt, config_.max_glyph_seq_len,
                                           config_.byt5.vocab_size, config_.byt5.pad_token_id);
    std::size_t total_tokens = 0;
    for (const auto& ids : spans)
        total_tokens += ids.size();
    if (total_tokens == 0 || total_tokens > static_cast<std::size_t>(config_.max_glyph_seq_len)) {
        throw std::invalid_argument("glm_image glyph token length (" +
                                    std::to_string(total_tokens) +
                                    ") exceeds bundle max_glyph_seq_len (" +
                                    std::to_string(config_.max_glyph_seq_len) + ")");
    }

    const std::size_t d_model = static_cast<std::size_t>(config_.byt5.d_model);
    std::vector<float> combined;
    combined.reserve(total_tokens * d_model);
    for (const auto& ids : spans) {
        const std::int32_t s = static_cast<std::int32_t>(ids.size());
        auto buckets = compute_t5_relative_buckets(s, config_.byt5.relative_attention_num_buckets,
                                                   config_.byt5.relative_attention_max_distance);
        TensorMap in;
        in["input_ids"] = {const_cast<std::int32_t*>(ids.data()), {1, s}, DType::kInt32};
        in["relative_buckets"] = {buckets.data(), {s, s}, DType::kInt32};
        auto hidden = copy_f32_output(engines_.text_encoder->forward(in), "hidden_states",
                                      static_cast<std::size_t>(s) * d_model, "text_encoder");
        combined.insert(combined.end(), hidden.begin(), hidden.end());
    }
    out_seq_len = static_cast<std::int32_t>(total_tokens);
    return combined;
}

std::vector<float> Pipeline::predict_velocity(const std::vector<float>& latents,
                                              const std::vector<float>& glyph_embeds,
                                              std::int32_t glyph_seq_len,
                                              const std::vector<std::int32_t>& prior_tokens,
                                              std::int32_t prior_drop, float timestep) {
    float target_size[2] = {static_cast<float>(config_.image_height),
                            static_cast<float>(config_.image_width)};
    float crop_coords[2] = {0.0F, 0.0F};
    TensorMap in;
    in["latents"] = {const_cast<float*>(latents.data()),
                     {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                     DType::kFloat32};
    in["encoder_hidden_states"] = {const_cast<float*>(glyph_embeds.data()),
                                   {1, glyph_seq_len, config_.byt5.d_model},
                                   DType::kFloat32};
    in["prior_token_id"] = {const_cast<std::int32_t*>(prior_tokens.data()),
                            {1, config_.image_seq_len()},
                            DType::kInt32};
    in["prior_token_drop"] = {&prior_drop, {1}, DType::kInt32};
    in["timestep"] = {&timestep, {1}, DType::kFloat32};
    in["target_size"] = {target_size, {1, 2}, DType::kFloat32};
    in["crop_coords"] = {crop_coords, {1, 2}, DType::kFloat32};
    return copy_f32_output(engines_.denoiser->forward(in), "velocity", config_.latent_count(),
                           "denoiser");
}

ImageResult Pipeline::decode_vae(const std::vector<float>& latents) {
    TensorMap in;
    in["latents"] = {const_cast<float*>(latents.data()),
                     {1, config_.latent_channels, config_.latent_height, config_.latent_width},
                     DType::kFloat32};
    const std::size_t h = static_cast<std::size_t>(config_.image_height);
    const std::size_t w = static_cast<std::size_t>(config_.image_width);
    const std::size_t c = static_cast<std::size_t>(config_.image_channels);
    const auto nchw =
        copy_f32_output(engines_.vae_decoder->forward(in), "image", c * h * w, "vae_decoder");

    // Postprocess: NCHW [-1, 1] -> HWC [0, 1], rejecting non-finite outputs.
    std::vector<float> hwc(h * w * c);
    const std::size_t plane = h * w;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t spatial = y * w + x;
            for (std::size_t ch = 0; ch < c; ++ch) {
                const float raw = nchw[ch * plane + spatial];
                if (!std::isfinite(raw))
                    throw std::runtime_error("glm_image VAE decoder produced non-finite pixel");
                const float unit = std::clamp(raw * 0.5F + 0.5F, 0.0F, 1.0F);
                hwc[spatial * c + ch] = unit;
            }
        }
    }
    ImageResult result;
    result.pixels = std::move(hwc);
    result.height = config_.image_height;
    result.width = config_.image_width;
    result.channels = config_.image_channels;
    result.num_frames = 1;
    return result;
}

ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                          internal::ConfigView config) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto settings = resolve_settings(config);
    const auto schedule =
        build_flow_match_schedule(settings.num_steps, config_.image_seq_len(), config_.scheduler);

    std::vector<float> latents;
    if (!request.initial_latents.empty()) {
        if (request.initial_latents.size() != config_.latent_count()) {
            throw std::invalid_argument("glm_image initial_latents count (" +
                                        std::to_string(request.initial_latents.size()) +
                                        ") does not match expected " +
                                        std::to_string(config_.latent_count()));
        }
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (const float v : latents) {
            if (!std::isfinite(v))
                throw std::invalid_argument("glm_image initial_latents contains NaN or Inf");
        }
    } else {
        latents = sample_initial_latents(settings.seed, config_.latent_count());
    }

    const auto t0 = Clock::now();
    const auto prior_tokens = generate_prior_tokens(request.prompt, settings);
    const auto t1 = Clock::now();

    std::int32_t glyph_len = 0;
    const auto prompt_embeds = encode_glyph_embeds(request.prompt, glyph_len);
    const bool do_cfg = settings.cfg_scale > 1.0;
    std::int32_t uncond_len = 0;
    std::vector<float> uncond_embeds;
    if (do_cfg)
        uncond_embeds = encode_glyph_embeds("", uncond_len);
    const auto t2 = Clock::now();

    for (std::int32_t step = 0; step < settings.num_steps; ++step) {
        const float model_t = schedule.timesteps[static_cast<std::size_t>(step)] - 1.0F;
        auto noise_pred =
            predict_velocity(latents, prompt_embeds, glyph_len, prior_tokens, 0, model_t);
        if (do_cfg) {
            const auto noise_uncond =
                predict_velocity(latents, uncond_embeds, uncond_len, prior_tokens, 1, model_t);
            const double gs = settings.cfg_scale;
            for (std::size_t i = 0; i < noise_pred.size(); ++i) {
                noise_pred[i] = static_cast<float>(static_cast<double>(noise_uncond[i]) +
                                                   gs * (static_cast<double>(noise_pred[i]) -
                                                         static_cast<double>(noise_uncond[i])));
            }
        }
        apply_euler_step(latents, noise_pred, schedule.sigmas[static_cast<std::size_t>(step)],
                         schedule.sigmas[static_cast<std::size_t>(step + 1)]);
    }
    const auto t3 = Clock::now();

    auto result = decode_vae(latents);
    const auto t4 = Clock::now();
    std::cerr << "[trtmc.glm_image] ar_ms=" << elapsed_ms(t0, t1)
              << " glyph_ms=" << elapsed_ms(t1, t2) << " denoise_ms=" << elapsed_ms(t2, t3)
              << " vae_ms=" << elapsed_ms(t3, t4) << '\n';
    return result;
}

} // namespace trtmc::glm_image

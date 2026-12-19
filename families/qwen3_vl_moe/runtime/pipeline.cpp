/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_vl_moe/runtime/pipeline.h"

#include "families/qwen3_vl_moe/runtime/image_preprocessor.h"
#include "families/qwen3_vl_moe/runtime/lora_peft_loader.h"
#include "families/qwen3_vl_moe/runtime/tensor_names.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace trtmc {

namespace {

bool is_lora_input(const std::string& name) {
    return name.rfind("lora_a_", 0) == 0 || name.rfind("lora_b_", 0) == 0;
}

std::vector<TensorInfo> qwen3_vl_moe_lora_input_contract(const ITrtModule& module) {
    std::vector<TensorInfo> inputs;
    for (const auto& info : module.input_info()) {
        if (is_lora_input(info.name))
            inputs.push_back(info);
    }
    return inputs;
}

bool same_qwen3_vl_moe_lora_contract(std::vector<TensorInfo> lhs, std::vector<TensorInfo> rhs) {
    const auto by_name = [](const TensorInfo& left, const TensorInfo& right) {
        return left.name < right.name;
    };
    std::sort(lhs.begin(), lhs.end(), by_name);
    std::sort(rhs.begin(), rhs.end(), by_name);
    if (lhs.size() != rhs.size())
        return false;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (lhs[index].name != rhs[index].name || lhs[index].shape != rhs[index].shape ||
            lhs[index].dtype != rhs[index].dtype) {
            return false;
        }
    }
    return true;
}

void validate_pipeline_components(const ITrtModule* text_decoder,
                                  const Qwen3VlMoeInferenceState* state,
                                  const ITrtModule* prefill) {
    if (text_decoder == nullptr || !text_decoder->ok())
        throw std::runtime_error("Qwen3VlMoePipeline: invalid text decoder");
    if (state == nullptr || !state->ok())
        throw std::runtime_error("Qwen3VlMoePipeline: invalid inference state");
    if (prefill != nullptr && !prefill->ok())
        throw std::runtime_error("Qwen3VlMoePipeline: invalid prefill decoder");
}

void sync_vision_config(Qwen3VlMoeConfig& config, const Qwen3VlMoePreprocessConfig& preprocess) {
    if (config.image_token_id < 0 && preprocess.image_token_id >= 0)
        config.image_token_id = preprocess.image_token_id;
    if (config.vision_output_dim <= 0 && preprocess.vision_output_dim > 0)
        config.vision_output_dim = preprocess.vision_output_dim;
}

Qwen3VlMoeConfig normalize_eos_token_ids(Qwen3VlMoeConfig config) {
    if (config.id_eos_ids.empty() && config.id_eos >= 0)
        config.id_eos_ids.push_back(config.id_eos);
    if (!config.id_eos_ids.empty())
        config.id_eos = config.id_eos_ids.front();
    return config;
}

} // namespace

Qwen3VlMoePipeline::Qwen3VlMoePipeline(
    std::unique_ptr<ITrtModule> text_decoder, std::unique_ptr<ITrtModule> vision_encoder,
    std::unique_ptr<Qwen3VlMoeInferenceState> state, Qwen3VlMoeConfig config,
    Qwen3VlMoePreprocessConfig vl_preprocess, cudaStream_t stream,
    std::shared_ptr<ITokenizer> tokenizer, std::string model_id_str,
    std::unique_ptr<ITrtModule> prefill,
    std::shared_ptr<qwen3_vl_moe::LoraAdapterCache> adapter_cache)
    : text_decoder_(std::move(text_decoder)), prefill_(std::move(prefill)),
      vision_encoder_(std::move(vision_encoder)), state_(std::move(state)),
      config_(normalize_eos_token_ids(std::move(config))), vl_preprocess_(std::move(vl_preprocess)),
      stream_(stream), tokenizer_(std::move(tokenizer)), model_id_(std::move(model_id_str)) {
    validate_pipeline_components(text_decoder_.get(), state_.get(), prefill_.get());
    sync_vision_config(config_, vl_preprocess_);

    auto lora_contract = qwen3_vl_moe_lora_input_contract(*text_decoder_);
    lora_bindings_ =
        std::make_unique<qwen3_vl_moe::LoraInputBindings>(*text_decoder_, lora_contract);
    lora_adapter_cache_ = std::move(adapter_cache);
    if (!lora_adapter_cache_) {
        lora_adapter_cache_ = std::make_shared<qwen3_vl_moe::LoraAdapterCache>(
            lora_contract, text_decoder_->stream());
    }
    lora_binding_context_ =
        std::make_unique<qwen3_vl_moe::LoraBindingContext>(*lora_bindings_, *lora_adapter_cache_);

    if (prefill_) {
        auto prefill_contract = qwen3_vl_moe_lora_input_contract(*prefill_);
        if (!same_qwen3_vl_moe_lora_contract(lora_contract, prefill_contract)) {
            throw std::runtime_error(
                "Qwen3VlMoePipeline: prefill and decode LoRA input contracts differ");
        }
        prefill_lora_bindings_ = std::make_unique<qwen3_vl_moe::LoraInputBindings>(
            *prefill_, std::move(prefill_contract));
        if (prefill_lora_bindings_->enabled()) {
            prefill_lora_binding_context_ = std::make_unique<qwen3_vl_moe::LoraBindingContext>(
                *prefill_lora_bindings_, *lora_adapter_cache_);
        }
    }
}

std::vector<std::string> Qwen3VlMoePipeline::lora_input_names() const {
    return lora_bindings_ ? lora_bindings_->input_names() : std::vector<std::string>{};
}

void Qwen3VlMoePipeline::clear_lora_adapter() {
    select_lora_adapter("");
}

void Qwen3VlMoePipeline::register_lora_adapter(const std::string& adapter_id,
                                               const TensorMap& host_tensors) {
    if (!lora_adapter_cache_)
        throw std::runtime_error("Qwen3VlMoePipeline: LoRA adapter cache is unavailable");
    if ((lora_binding_context_ && lora_binding_context_->active_adapter_id() == adapter_id) ||
        (prefill_lora_binding_context_ &&
         prefill_lora_binding_context_->active_adapter_id() == adapter_id)) {
        clear_lora_adapter();
    }
    lora_adapter_cache_->register_adapter(adapter_id, host_tensors);
}

void Qwen3VlMoePipeline::load_lora_adapter(const std::string& adapter_id,
                                           const std::string& adapter_path) {
    if (!has_dynamic_lora())
        throw std::runtime_error("Qwen3VlMoePipeline: engine has no dynamic LoRA inputs");
    auto adapter = qwen3_vl_moe_load_peft_lora_adapter(adapter_path, lora_bindings_->input_info());
    register_lora_adapter(adapter_id, adapter.tensor_views());
}

void Qwen3VlMoePipeline::unload_lora_adapter(const std::string& adapter_id) {
    if (!lora_adapter_cache_)
        throw std::runtime_error("Qwen3VlMoePipeline: LoRA adapter cache is unavailable");
    if ((lora_binding_context_ && lora_binding_context_->active_adapter_id() == adapter_id) ||
        (prefill_lora_binding_context_ &&
         prefill_lora_binding_context_->active_adapter_id() == adapter_id)) {
        clear_lora_adapter();
    }
    lora_adapter_cache_->unregister_adapter(adapter_id);
}

std::vector<std::string> Qwen3VlMoePipeline::loaded_lora_adapters() const {
    return lora_adapter_cache_ ? lora_adapter_cache_->adapter_ids() : std::vector<std::string>{};
}

void Qwen3VlMoePipeline::select_lora_adapter(const std::string& adapter_id) {
    if (!lora_binding_context_)
        throw std::runtime_error("Qwen3VlMoePipeline: LoRA binding context is unavailable");
    const std::string previous_decode = lora_binding_context_->active_adapter_id();
    const std::string previous_prefill = prefill_lora_binding_context_
                                             ? prefill_lora_binding_context_->active_adapter_id()
                                             : std::string{};
    try {
        lora_binding_context_->select(adapter_id);
        if (prefill_lora_binding_context_)
            prefill_lora_binding_context_->select(adapter_id);
    } catch (...) {
        try {
            if (prefill_lora_binding_context_)
                prefill_lora_binding_context_->select(previous_prefill);
        } catch (...) {
        }
        try {
            lora_binding_context_->select(previous_decode);
        } catch (...) {
        }
        throw;
    }
}

TextResult Qwen3VlMoePipeline::generate(const std::string& prompt,
                                        const TextGenerationConfig& cfg) {
    return generate(prompt, cfg, false);
}

TextResult Qwen3VlMoePipeline::generate(const std::string& prompt, const TextGenerationConfig& cfg,
                                        bool default_budget) {
    if (!tokenizer_)
        throw std::runtime_error("Qwen3VlMoePipeline: no tokenizer configured");

    select_lora_adapter(cfg.lora_adapter_id);
    auto input_ids = tokenizer_->encode(prompt);
    const int32_t max_new = resolve_max_new_tokens(cfg, input_ids.size(), default_budget);
    auto sp = qwen3_vl_moe_sampling_params_from_config(cfg, config_.id_eos_ids);
    auto output_ids = generate_from_ids(input_ids, max_new, sp);

    std::vector<int32_t> new_tokens(
        output_ids.begin() + static_cast<std::ptrdiff_t>(input_ids.size()), output_ids.end());
    std::string text = tokenizer_->decode(new_tokens);

    auto result = TextResult{std::move(text), std::move(new_tokens)};
    result.setup_ms = last_setup_ms_;
    return result;
}

namespace {

runtime::adapters::io::DecodedImage convert_float_to_decoded(const float* pixels, int32_t height,
                                                             int32_t width) {
    runtime::adapters::io::DecodedImage decoded;
    decoded.width = width;
    decoded.height = height;
    decoded.channels = 3;
    auto n = static_cast<std::size_t>(width) * height * 3;
    decoded.pixels.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        float v = std::max(0.0F, std::min(255.0F, pixels[i] * 255.0F));
        decoded.pixels[i] = static_cast<uint8_t>(v + 0.5F);
    }
    return decoded;
}

int32_t infer_feature_dim(const ITrtModule& encoder, int32_t configured_dim) {
    if (configured_dim > 0)
        return configured_dim;
    for (const auto& info : encoder.output_info()) {
        if (info.name == "image_features" && info.shape.size() >= 2)
            return static_cast<int32_t>(info.shape.back());
    }
    return 0;
}

std::vector<const float*>
select_deepstack_feature_pointers(const std::vector<std::vector<float>>& deepstack_features,
                                  int32_t feature_index, int32_t feature_dim) {
    std::vector<const float*> embeds;
    embeds.reserve(deepstack_features.size());
    for (const auto& deepstack : deepstack_features) {
        const int32_t count =
            static_cast<int32_t>(deepstack.size() / static_cast<std::size_t>(feature_dim));
        embeds.push_back(feature_index < count
                             ? deepstack.data() +
                                   static_cast<std::size_t>(feature_index) * feature_dim
                             : nullptr);
    }
    return embeds;
}

struct VlSequenceEmbeddingInputs {
    std::vector<float> input_embed;
    std::vector<float> use_input_embed;
    std::vector<std::vector<float>> deepstack_embed;
    std::vector<float> deepstack_active;
};

VlSequenceEmbeddingInputs
build_vl_sequence_embedding_inputs(const std::vector<int32_t>& input_ids, int32_t image_token_id,
                                   const std::vector<float>& image_features,
                                   const std::vector<std::vector<float>>& deepstack_features,
                                   int32_t num_features, int32_t feature_dim) {
    const auto sq = input_ids.size();
    VlSequenceEmbeddingInputs result;
    result.input_embed.assign(sq * static_cast<std::size_t>(feature_dim), 0.0F);
    result.use_input_embed.assign(sq, 0.0F);
    result.deepstack_active.assign(sq, 0.0F);
    result.deepstack_embed.resize(deepstack_features.size());
    for (auto& level : result.deepstack_embed)
        level.assign(sq * static_cast<std::size_t>(feature_dim), 0.0F);

    int32_t feature_index = 0;
    for (std::size_t token_index = 0; token_index < sq; ++token_index) {
        if (input_ids[token_index] != image_token_id || feature_index >= num_features)
            continue;
        const auto source_offset = static_cast<std::size_t>(feature_index) * feature_dim;
        const auto target_offset = token_index * static_cast<std::size_t>(feature_dim);
        std::copy_n(image_features.data() + source_offset, feature_dim,
                    result.input_embed.data() + target_offset);
        result.use_input_embed[token_index] = 1.0F;

        for (std::size_t level_index = 0; level_index < deepstack_features.size(); ++level_index) {
            const auto& source = deepstack_features[level_index];
            if (source_offset + static_cast<std::size_t>(feature_dim) > source.size())
                continue;
            std::copy_n(source.data() + source_offset, feature_dim,
                        result.deepstack_embed[level_index].data() + target_offset);
            result.deepstack_active[token_index] = 1.0F;
        }
        ++feature_index;
    }
    return result;
}

bool gather_vl_prefill_kv_pointers(ITrtModule& prefill, const Qwen3VlMoeConfig& config,
                                   std::vector<const void*>& present_k,
                                   std::vector<const void*>& present_v) {
    present_k.resize(static_cast<std::size_t>(config.num_layers));
    present_v.resize(static_cast<std::size_t>(config.num_layers));
    for (int32_t layer = 0; layer < config.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        present_k[index] =
            prefill.device_ptr(qwen3_vl_moe_expand_layer_name(config.present_k_pattern, layer));
        present_v[index] =
            prefill.device_ptr(qwen3_vl_moe_expand_layer_name(config.present_v_pattern, layer));
        if (present_k[index] == nullptr || present_v[index] == nullptr)
            return false;
    }
    return true;
}

Qwen3VlMoeKvCache* eligible_vl_prefill_cache(ITrtModule* prefill, Qwen3VlMoeInferenceState* state,
                                             const Qwen3VlMoeConfig& config,
                                             int32_t sequence_length, int32_t feature_dim) {
    if (prefill == nullptr)
        return nullptr;
    // One-row prompts, and chunk limits that could leave a one-row chunk, use
    // the decode engine.
    if (sequence_length < 2 || feature_dim <= 0 || config.num_layers <= 0 ||
        (config.prefill_max_length > 0 && config.prefill_max_length < 3))
        return nullptr;
    if (!prefill->has_input("input_embed"))
        return nullptr;
    auto* cache = dynamic_cast<Qwen3VlMoeKvCache*>(state);
    if (cache == nullptr || cache->position() + sequence_length > cache->max_length())
        return nullptr;
    return cache;
}

bool valid_vl_features(const std::vector<float>& image_features, int32_t num_features,
                       int32_t feature_dim) {
    if (num_features < 0)
        return false;
    const auto required =
        static_cast<std::size_t>(num_features) * static_cast<std::size_t>(feature_dim);
    return image_features.size() >= required;
}

// Rows [start, start + count) of one prefill chunk.
struct PrefillChunk {
    int32_t start{0};
    int32_t count{0};
};

void add_vl_prefill_base_inputs(TensorMap& inputs, Qwen3VlMoeInferenceState& state,
                                const std::vector<int32_t>& input_ids,
                                VlSequenceEmbeddingInputs& embedding_inputs, int32_t feature_dim,
                                PrefillChunk chunk) {
    const auto row = static_cast<std::size_t>(chunk.start);
    inputs["token_id"] =
        Tensor{const_cast<int32_t*>(input_ids.data()) + row, {chunk.count}, DType::kInt32};
    state.prepare_step(inputs, chunk.count);
    inputs["input_embed"] = Tensor{embedding_inputs.input_embed.data() + row * feature_dim,
                                   {chunk.count, feature_dim},
                                   DType::kFloat32};
    inputs["use_input_embed"] =
        Tensor{embedding_inputs.use_input_embed.data() + row, {chunk.count, 1}, DType::kFloat32};
}

bool add_vl_prefill_deepstack_inputs(ITrtModule& prefill, TensorMap& inputs,
                                     VlSequenceEmbeddingInputs& embedding_inputs,
                                     int32_t feature_dim, PrefillChunk chunk) {
    if (!prefill.has_input("deepstack_active"))
        return true;
    const auto row = static_cast<std::size_t>(chunk.start);
    inputs["deepstack_active"] =
        Tensor{embedding_inputs.deepstack_active.data() + row, {chunk.count, 1}, DType::kFloat32};
    for (std::size_t level = 0;; ++level) {
        const auto name = "deepstack_embed_" + std::to_string(level);
        if (!prefill.has_input(name))
            break;
        if (level >= embedding_inputs.deepstack_embed.size())
            return false;
        inputs[name] = Tensor{embedding_inputs.deepstack_embed[level].data() + row * feature_dim,
                              {chunk.count, feature_dim},
                              DType::kFloat32};
    }
    return true;
}

bool copy_last_prefill_logits(const TensorMap& outputs, int32_t vocab_size,
                              std::vector<float>& logits) {
    const auto logits_it = outputs.find("logits");
    if (logits_it == outputs.end())
        return false;
    const auto size = static_cast<std::size_t>(vocab_size);
    if (logits_it->second.numel() < size)
        return false;
    const auto offset = logits_it->second.numel() - size;
    logits.resize(size);
    std::memcpy(logits.data(), static_cast<const float*>(logits_it->second.data) + offset,
                size * sizeof(float));
    return true;
}

int32_t resolve_input_embed_dim(const ITrtModule& decoder, int32_t configured_dim) {
    if (configured_dim > 0)
        return configured_dim;
    const auto declared_shape = decoder.tensor_shape("input_embed");
    if (!declared_shape.empty())
        return static_cast<int32_t>(declared_shape.back());
    throw std::runtime_error("Qwen3VlMoePipeline: invalid input embedding dimension");
}

std::vector<int64_t> selector_shape(const ITrtModule& decoder, const std::string& name) {
    return decoder.input_rank(name) == 2 ? std::vector<int64_t>{1, 1} : std::vector<int64_t>{1};
}

std::vector<int64_t> mrope_position_shape(const ITrtModule& decoder) {
    return decoder.input_rank("mrope_position_ids") == 2 ? std::vector<int64_t>{3, 1}
                                                         : std::vector<int64_t>{3};
}

void add_text_step_deepstack_inputs(ITrtModule& decoder, TensorMap& inputs, int32_t embed_dim,
                                    const std::vector<const float*>& deepstack_embeds,
                                    float& deepstack_active, std::vector<float>& zero_deepstack) {
    if (!decoder.has_input("deepstack_active"))
        return;
    inputs["deepstack_active"] =
        Tensor{&deepstack_active, selector_shape(decoder, "deepstack_active"), DType::kFloat32};
    for (std::size_t index = 0;; ++index) {
        const auto name = "deepstack_embed_" + std::to_string(index);
        if (!decoder.has_input(name))
            break;
        const float* embed = index < deepstack_embeds.size() ? deepstack_embeds[index] : nullptr;
        if (embed == nullptr) {
            if (zero_deepstack.empty())
                zero_deepstack.resize(static_cast<std::size_t>(embed_dim), 0.0F);
            embed = zero_deepstack.data();
        }
        inputs[name] = Tensor{const_cast<float*>(embed), {1, embed_dim}, DType::kFloat32};
    }
}

void add_text_step_embedding_inputs(ITrtModule& decoder, const Qwen3VlMoeConfig& config,
                                    TensorMap& inputs, const float* input_embed,
                                    float& use_input_embed,
                                    const std::vector<const float*>& deepstack_embeds,
                                    float& deepstack_active, std::vector<float>& zero_embed,
                                    std::vector<float>& zero_deepstack) {
    if (!decoder.has_input("input_embed"))
        return;
    const int32_t embed_dim = resolve_input_embed_dim(decoder, config.vision_output_dim);
    if (input_embed == nullptr) {
        zero_embed.resize(static_cast<std::size_t>(embed_dim), 0.0F);
        input_embed = zero_embed.data();
    }
    inputs["input_embed"] =
        Tensor{const_cast<float*>(input_embed), {1, embed_dim}, DType::kFloat32};
    inputs["use_input_embed"] =
        Tensor{&use_input_embed, selector_shape(decoder, "use_input_embed"), DType::kFloat32};
    add_text_step_deepstack_inputs(decoder, inputs, embed_dim, deepstack_embeds, deepstack_active,
                                   zero_deepstack);
}

Tensor make_pixel_values_tensor(const Qwen3VlMoePreprocessedImage& preprocessed,
                                const ITrtModule& encoder) {
    Tensor pixel_t;
    pixel_t.data = const_cast<float*>(preprocessed.pixel_values.data());
    for (const auto& info : encoder.input_info()) {
        if (info.name == "pixel_values") {
            pixel_t.shape = info.shape;
            break;
        }
    }
    if (pixel_t.shape.size() == 2 && preprocessed.image_grid_hws.size() >= 2 &&
        preprocessed.channels > 0) {
        const int64_t patches =
            static_cast<int64_t>(preprocessed.image_grid_hws[0]) * preprocessed.image_grid_hws[1];
        pixel_t.shape = {patches, preprocessed.channels};
    }
    if (pixel_t.shape.empty())
        pixel_t.shape = {static_cast<int64_t>(preprocessed.pixel_values.size())};
    pixel_t.dtype = DType::kFloat32;
    return pixel_t;
}

void add_image_grid_input(TensorMap& inputs, const Qwen3VlMoePreprocessedImage& preprocessed,
                          const ITrtModule& encoder) {
    if (!encoder.has_input("image_grid_hws") || preprocessed.image_grid_hws.empty())
        return;

    Tensor grid_t;
    grid_t.data = const_cast<int32_t*>(preprocessed.image_grid_hws.data());
    grid_t.shape = {static_cast<int64_t>(preprocessed.image_grid_hws.size() / 2), 2};
    grid_t.dtype = DType::kInt32;
    inputs["image_grid_hws"] = grid_t;
}

void add_dynamic_vision_metadata(TensorMap& inputs, const Qwen3VlMoePreprocessedImage& preprocessed,
                                 const ITrtModule& encoder) {
    const auto add_float = [&](const char* name, const std::vector<float>& values,
                               std::vector<int64_t> shape) {
        if (encoder.has_input(name)) {
            inputs[name] =
                Tensor{const_cast<float*>(values.data()), std::move(shape), DType::kFloat32};
        }
    };
    const auto add_int = [&](const char* name, const std::vector<int32_t>& values) {
        if (encoder.has_input(name)) {
            inputs[name] = Tensor{const_cast<int32_t*>(values.data()),
                                  {static_cast<int64_t>(values.size())},
                                  DType::kInt32};
        }
    };
    const int64_t patches =
        preprocessed.image_grid_hws.size() >= 2
            ? static_cast<int64_t>(preprocessed.image_grid_hws[0]) * preprocessed.image_grid_hws[1]
            : 0;
    add_float("vision_cos_half", preprocessed.vision_cos_half,
              {patches, preprocessed.vision_rope_half_dim});
    add_float("vision_sin_half", preprocessed.vision_sin_half,
              {patches, preprocessed.vision_rope_half_dim});
    for (int corner = 0; corner < 4; ++corner) {
        const auto index_name = "vision_position_indices_" + std::to_string(corner);
        const auto weight_name = "vision_position_weights_" + std::to_string(corner);
        add_int(index_name.c_str(), preprocessed.vision_position_indices[corner]);
        add_float(weight_name.c_str(), preprocessed.vision_position_weights[corner], {patches, 1});
    }
    add_int("vision_window_indices", preprocessed.vision_window_indices);
    add_int("vision_padded_window_indices", preprocessed.vision_padded_window_indices);
    add_int("vision_compact_window_indices", preprocessed.vision_compact_window_indices);
    add_int("vision_reverse_indices", preprocessed.vision_reverse_indices);
    add_float("vision_window_mask", preprocessed.vision_window_mask,
              {preprocessed.vision_window_count, 1, 1, preprocessed.vision_patches_per_window});
}

bool copy_float_output(const TensorMap& outputs, const std::string& name,
                       std::vector<float>& values) {
    auto it = outputs.find(name);
    if (it == outputs.end())
        return false;

    auto n = it->second.numel();
    values.resize(static_cast<std::size_t>(n));
    std::memcpy(values.data(), it->second.data, n * sizeof(float));
    return true;
}

void copy_deepstack_outputs(const TensorMap& outputs,
                            std::vector<std::vector<float>>* deepstack_features) {
    if (deepstack_features == nullptr)
        return;

    deepstack_features->clear();
    for (std::size_t i = 0;; ++i) {
        const std::string name = "deepstack_features_" + std::to_string(i);
        auto ds_it = outputs.find(name);
        if (ds_it == outputs.end())
            break;
        auto ds_n = ds_it->second.numel();
        deepstack_features->emplace_back(static_cast<std::size_t>(ds_n));
        std::memcpy(deepstack_features->back().data(), ds_it->second.data, ds_n * sizeof(float));
    }
}

int32_t merged_grid_extent(int32_t configured_extent, int32_t fallback_extent, int32_t patch_size,
                           int32_t merge_size) {
    if (patch_size <= 0 || merge_size <= 0)
        return 0;
    const int32_t extent = configured_extent > 0 ? configured_extent : fallback_extent;
    return extent / (patch_size * merge_size);
}

std::pair<int32_t, int32_t> resolve_merged_grid(const Qwen3VlMoePreprocessedImage& preprocessed,
                                                const Qwen3VlMoePreprocessConfig& config) {
    if (preprocessed.image_grid_hws.size() >= 2 && config.merge_size > 0) {
        return {preprocessed.image_grid_hws[0] / config.merge_size,
                preprocessed.image_grid_hws[1] / config.merge_size};
    }
    return {
        merged_grid_extent(config.fixed_image_height, config.fixed_image_size, config.patch_size,
                           config.merge_size),
        merged_grid_extent(config.fixed_image_width, config.fixed_image_size, config.patch_size,
                           config.merge_size),
    };
}

bool add_mrope_prefill_input(ITrtModule& prefill, const std::vector<int32_t>& input_ids,
                             const Qwen3VlMoeMropePositions* mrope, PrefillChunk chunk,
                             std::vector<int32_t>& positions, TensorMap& inputs) {
    if (!prefill.has_input("mrope_position_ids"))
        return true;
    if (mrope == nullptr || mrope->token_positions.size() != input_ids.size())
        return false;
    positions.resize(static_cast<std::size_t>(3 * chunk.count));
    for (int32_t token_index = 0; token_index < chunk.count; ++token_index) {
        for (int32_t axis = 0; axis < 3; ++axis) {
            positions[static_cast<std::size_t>(axis * chunk.count + token_index)] =
                mrope->token_positions[static_cast<std::size_t>(chunk.start + token_index)]
                                      [static_cast<std::size_t>(axis)];
        }
    }
    inputs["mrope_position_ids"] = Tensor{positions.data(), {3, chunk.count}, DType::kInt32};
    return true;
}

// Text-only prompts use the same position on all three MRoPE axes.
Qwen3VlMoeMropePositions text_mrope_positions(std::size_t sequence_length) {
    Qwen3VlMoeMropePositions mrope;
    mrope.token_positions.resize(sequence_length);
    for (std::size_t index = 0; index < sequence_length; ++index)
        mrope.token_positions[index].fill(static_cast<int32_t>(index));
    mrope.next_position = static_cast<int32_t>(sequence_length);
    return mrope;
}

} // namespace

int32_t Qwen3VlMoePipeline::resolve_max_new_tokens(const TextGenerationConfig& cfg,
                                                   std::size_t prompt_length,
                                                   bool default_budget) const {
    if (!default_budget)
        return (cfg.max_new_tokens > 0) ? cfg.max_new_tokens : 128;
    const auto capacity = state_->max_length();
    if (capacity <= 0 || prompt_length >= static_cast<std::size_t>(capacity))
        throw std::invalid_argument("Qwen3-VL-MoE prompt leaves no KV capacity for generation");
    const auto remaining = capacity - static_cast<int32_t>(prompt_length);
    const auto preferred = default_max_new_tokens();
    return std::min(preferred > 0 ? preferred : 128, remaining);
}

TextResult Qwen3VlMoePipeline::generate(const std::string& prompt, const float* image_pixels,
                                        int32_t image_height, int32_t image_width,
                                        const TextGenerationConfig& cfg) {
    return generate(prompt, image_pixels, image_height, image_width, cfg, false);
}

TextResult Qwen3VlMoePipeline::generate(const std::string& prompt, const float* image_pixels,
                                        int32_t image_height, int32_t image_width,
                                        const TextGenerationConfig& cfg, bool default_budget) {
    if (!tokenizer_)
        throw std::runtime_error("Qwen3VlMoePipeline: no tokenizer configured");

    select_lora_adapter(cfg.lora_adapter_id);
    bool valid = image_pixels && image_height > 0 && image_width > 0;
    if (!valid || !vision_encoder_)
        return generate(prompt, cfg, default_budget);

    // Preprocess and encode the image
    auto decoded = convert_float_to_decoded(image_pixels, image_height, image_width);
    auto preprocessed = qwen3_vl_moe_preprocess_decoded_image(decoded, vl_preprocess_);
    if (!preprocessed.ok)
        throw std::runtime_error("Qwen3VlMoePipeline: image preprocessing failed");

    std::vector<float> features;
    std::vector<std::vector<float>> deepstack_features;
    if (!run_vision_encoder(preprocessed, features, &deepstack_features))
        throw std::runtime_error("Qwen3VlMoePipeline: vision encoder failed");

    int32_t dim = infer_feature_dim(*vision_encoder_, config_.vision_output_dim);
    if (dim <= 0)
        throw std::runtime_error("Qwen3VlMoePipeline: cannot determine vision feature dim");
    int32_t nf = static_cast<int32_t>(features.size() / static_cast<std::size_t>(dim));

    // Format prompt, tokenize, generate with vision features
    auto input_ids = tokenizer_->encode(qwen3_vl_moe_format_prompt(prompt, vl_preprocess_, nf));
    const int32_t max_new = resolve_max_new_tokens(cfg, input_ids.size(), default_budget);
    auto sp_vl = qwen3_vl_moe_sampling_params_from_config(cfg, config_.id_eos_ids);
    const auto [merged_grid_height, merged_grid_width] =
        resolve_merged_grid(preprocessed, vl_preprocess_);
    auto out = generate_vl_from_ids(input_ids, features, deepstack_features, nf, dim,
                                    merged_grid_height, merged_grid_width, max_new, sp_vl);

    std::vector<int32_t> new_tokens(out.begin() + static_cast<std::ptrdiff_t>(input_ids.size()),
                                    out.end());
    auto result = TextResult{tokenizer_->decode(new_tokens), std::move(new_tokens)};
    result.setup_ms = last_setup_ms_;
    return result;
}

Qwen3VlMoePipeline::GenerationResult
Qwen3VlMoePipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                 const TextGenerationConfig& cfg) {
    select_lora_adapter(cfg.lora_adapter_id);
    int32_t max_new = cfg.max_new_tokens;
    auto sp = qwen3_vl_moe_sampling_params_from_config(cfg, config_.id_eos_ids);
    return GenerationResult{generate_from_ids(input_ids, max_new, sp)};
}

void Qwen3VlMoePipeline::reset_generation_context(int32_t prompt_length) {
    const auto start = std::chrono::steady_clock::now();
    state_->reset();
    state_->set_prompt_length(prompt_length);
    text_decoder_->reset_execution_context();
    if (prefill_)
        prefill_->reset_execution_context();
    state_->bind_to(*text_decoder_);
    last_setup_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::vector<int32_t> Qwen3VlMoePipeline::generate_from_ids(const std::vector<int32_t>& input_ids,
                                                           int32_t max_new_tokens,
                                                           const Qwen3VlMoeSamplingParams& params) {
    if (max_new_tokens == 0 || input_ids.empty())
        return input_ids;
    if (max_new_tokens < 0 || input_ids.size() > static_cast<std::size_t>(state_->max_length()) ||
        static_cast<std::size_t>(max_new_tokens) >
            static_cast<std::size_t>(state_->max_length()) - input_ids.size())
        throw std::invalid_argument("Qwen3-VL-MoE prompt and output budget exceed KV capacity");

    auto local_sampler = create_qwen3_vl_moe_sampler(params);
    auto* active_sampler = local_sampler.get();
    active_sampler->reset();

    reset_generation_context(static_cast<int32_t>(input_ids.size()));

    std::vector<float> logits;
    const auto mrope = text_mrope_positions(input_ids.size());
    const int32_t embed_dim = prefill_ && prefill_->has_input("input_embed")
                                  ? resolve_input_embed_dim(*prefill_, config_.vision_output_dim)
                                  : 0;
    if (!run_vl_prefill_batched(input_ids, {}, {}, 0, embed_dim, &mrope, logits)) {
        for (const auto token : input_ids)
            run_text_step(token, logits);
    }

    std::vector<int32_t> output = input_ids;
    const int32_t vocab_size = static_cast<int32_t>(logits.size());

    for (int32_t step = 0; step < max_new_tokens; ++step) {
        Qwen3VlMoeSampleResult result = active_sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        if (result.is_eos || qwen3_vl_moe_is_eos_token(params, result.token_id) ||
            step + 1 == max_new_tokens)
            break;
        run_text_step(result.token_id, logits);
    }

    return output;
}

std::vector<int32_t> Qwen3VlMoePipeline::generate_vl_from_ids(
    const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
    const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
    int32_t feature_dim, int32_t merged_grid_height, int32_t merged_grid_width,
    int32_t max_new_tokens, const Qwen3VlMoeSamplingParams& params) {
    if (max_new_tokens == 0 || input_ids.empty())
        return input_ids;
    if (max_new_tokens < 0 || input_ids.size() > static_cast<std::size_t>(state_->max_length()) ||
        static_cast<std::size_t>(max_new_tokens) >
            static_cast<std::size_t>(state_->max_length()) - input_ids.size())
        throw std::invalid_argument("Qwen3-VL-MoE prompt and output budget exceed KV capacity");

    auto local_sampler = create_qwen3_vl_moe_sampler(params);
    auto* active_sampler = local_sampler.get();
    active_sampler->reset();

    reset_generation_context(static_cast<int32_t>(input_ids.size()));

    std::vector<float> logits;
    const bool use_mrope = text_decoder_->has_input("mrope_position_ids");
    const auto mrope =
        use_mrope
            ? qwen3_vl_moe_build_mrope_positions(input_ids, config_.image_token_id, num_features,
                                                 merged_grid_height, merged_grid_width)
            : Qwen3VlMoeMropePositions{};
    if (!run_vl_prefill_batched(input_ids, image_features, deepstack_features, num_features,
                                feature_dim, use_mrope ? &mrope : nullptr, logits)) {
        int32_t feature_index = 0;
        for (std::size_t index = 0; index < input_ids.size(); ++index) {
            const auto tid = input_ids[index];
            const auto* position = use_mrope ? &mrope.token_positions[index] : nullptr;
            run_vl_prefill_token(tid, image_features, deepstack_features, num_features, feature_dim,
                                 feature_index, position, logits);
        }
    }
    state_->mark_prefill_complete();

    std::vector<int32_t> output = input_ids;
    run_vl_decode_loop(active_sampler, params, output, logits, max_new_tokens,
                       use_mrope ? mrope.next_position : -1);
    return output;
}

bool Qwen3VlMoePipeline::run_vl_prefill_batched(
    const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
    const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
    int32_t feature_dim, const Qwen3VlMoeMropePositions* mrope, std::vector<float>& logits) {
    const auto sq = static_cast<int32_t>(input_ids.size());
    auto* kv_cache =
        eligible_vl_prefill_cache(prefill_.get(), state_.get(), config_, sq, feature_dim);
    if (kv_cache == nullptr)
        return false;
    if (!valid_vl_features(image_features, num_features, feature_dim))
        return false;
    if (prefill_->has_input("mrope_position_ids") &&
        (mrope == nullptr || mrope->token_positions.size() != input_ids.size()))
        return false;

    kv_cache->bind_cache_inputs(*prefill_);
    auto embedding_inputs =
        build_vl_sequence_embedding_inputs(input_ids, config_.image_token_id, image_features,
                                           deepstack_features, num_features, feature_dim);
    // Text rows and images without DeepStack outputs feed zero DeepStack rows,
    // as the one-token path does.
    for (std::size_t level = embedding_inputs.deepstack_embed.size();
         prefill_->has_input("deepstack_embed_" + std::to_string(level)); ++level) {
        embedding_inputs.deepstack_embed.emplace_back(
            static_cast<std::size_t>(sq) * static_cast<std::size_t>(feature_dim), 0.0F);
    }

    // Prompts longer than the prefill profile run as consecutive chunks; each
    // chunk attends to the cache rows written by the chunks before it. The
    // prefill engine takes at least two rows, so no chunk is left with one.
    const int32_t rows = config_.prefill_max_length > 0 ? config_.prefill_max_length : sq;
    std::vector<int32_t> mrope_positions;
    std::vector<const void*> present_k;
    std::vector<const void*> present_v;
    for (int32_t start = 0; start < sq;) {
        int32_t count = std::min(rows, sq - start);
        if (sq - start - count == 1)
            --count;
        const PrefillChunk chunk{start, count};
        start += count;
        TensorMap inputs;
        add_vl_prefill_base_inputs(inputs, *state_, input_ids, embedding_inputs, feature_dim,
                                   chunk);
        if (!add_mrope_prefill_input(*prefill_, input_ids, mrope, chunk, mrope_positions, inputs))
            throw std::runtime_error("Qwen3VlMoePipeline: invalid prefill MRoPE positions");
        if (!add_vl_prefill_deepstack_inputs(*prefill_, inputs, embedding_inputs, feature_dim,
                                             chunk))
            throw std::runtime_error("Qwen3VlMoePipeline: invalid prefill DeepStack inputs");

        auto outputs = prefill_->forward(inputs);
        if (chunk.start + chunk.count == sq &&
            !copy_last_prefill_logits(outputs, config_.vocab_size, logits))
            throw std::runtime_error("Qwen3VlMoePipeline: prefill returned no logits");
        if (!gather_vl_prefill_kv_pointers(*prefill_, config_, present_k, present_v))
            throw std::runtime_error("Qwen3VlMoePipeline: prefill returned no present K/V");
        kv_cache->append_prefill_kv(present_k, present_v, chunk.count);
    }
    return true;
}

void Qwen3VlMoePipeline::run_vl_prefill_token(
    int32_t token_id, const std::vector<float>& image_features,
    const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
    int32_t feature_dim, int32_t& feature_index, const std::array<int32_t, 3>* mrope_position,
    std::vector<float>& logits) {
    const bool use_image_embed = token_id == config_.image_token_id && feature_index < num_features;
    if (!use_image_embed) {
        run_text_step_with_embed(token_id, nullptr, 0.0F, {}, 0.0F, mrope_position, logits);
        return;
    }

    const float* embed =
        image_features.data() + static_cast<std::size_t>(feature_index) * feature_dim;
    const auto deepstack_embeds =
        select_deepstack_feature_pointers(deepstack_features, feature_index, feature_dim);
    run_text_step_with_embed(token_id, embed, 1.0F, deepstack_embeds,
                             deepstack_embeds.empty() ? 0.0F : 1.0F, mrope_position, logits);
    ++feature_index;
}

void Qwen3VlMoePipeline::run_vl_decode_loop(Qwen3VlMoeISampler* sampler,
                                            const Qwen3VlMoeSamplingParams& params,
                                            std::vector<int32_t>& output,
                                            std::vector<float>& logits, int32_t max_new_tokens,
                                            int32_t mrope_position) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        Qwen3VlMoeSampleResult result = sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        if (result.is_eos || qwen3_vl_moe_is_eos_token(params, result.token_id) ||
            step + 1 == max_new_tokens)
            break;
        run_text_step(result.token_id, logits, mrope_position);
        if (mrope_position >= 0)
            ++mrope_position;
    }
}

void Qwen3VlMoePipeline::run_text_step(int32_t token_id, std::vector<float>& logits,
                                       int32_t mrope_position) {
    if (mrope_position < 0 || !text_decoder_->has_input("mrope_position_ids")) {
        run_text_step_with_embed(token_id, nullptr, 0.0F, {}, 0.0F, nullptr, logits);
        return;
    }
    std::array<int32_t, 3> mrope_pos{};
    mrope_pos.fill(mrope_position);
    run_text_step_with_embed(token_id, nullptr, 0.0F, {}, 0.0F, &mrope_pos, logits);
}

void Qwen3VlMoePipeline::run_text_step_with_embed(int32_t token_id, const float* input_embed,
                                                  float use_input_embed,
                                                  const std::vector<const float*>& deepstack_embeds,
                                                  float deepstack_active,
                                                  const std::array<int32_t, 3>* mrope_position,
                                                  std::vector<float>& logits) {
    TensorMap inputs;

    Tensor token_t;
    token_t.data = &token_id;
    token_t.shape = {1};
    token_t.dtype = DType::kInt32;
    inputs["token_id"] = token_t;

    state_->prepare_step(inputs);

    if (mrope_position != nullptr && text_decoder_->has_input("mrope_position_ids")) {
        inputs["mrope_position_ids"] = Tensor{const_cast<int32_t*>(mrope_position->data()),
                                              mrope_position_shape(*text_decoder_), DType::kInt32};
    }

    std::vector<float> zero_embed;
    std::vector<float> zero_deepstack;
    add_text_step_embedding_inputs(*text_decoder_, config_, inputs, input_embed, use_input_embed,
                                   deepstack_embeds, deepstack_active, zero_embed, zero_deepstack);

    auto outputs = text_decoder_->forward(inputs);

    auto it = outputs.find("logits");
    if (it == outputs.end())
        throw std::runtime_error("Qwen3VlMoePipeline: no 'logits' output");

    auto n = it->second.numel();
    logits.resize(static_cast<std::size_t>(n));
    std::memcpy(logits.data(), it->second.data, n * sizeof(float));

    state_->advance();
}

bool Qwen3VlMoePipeline::run_vision_encoder(const Qwen3VlMoePreprocessedImage& preprocessed,
                                            std::vector<float>& image_features,
                                            std::vector<std::vector<float>>* deepstack_features) {
    if (!vision_encoder_ || !vision_encoder_->ok())
        return false;

    TensorMap inputs;
    inputs["pixel_values"] = make_pixel_values_tensor(preprocessed, *vision_encoder_);
    add_image_grid_input(inputs, preprocessed, *vision_encoder_);
    add_dynamic_vision_metadata(inputs, preprocessed, *vision_encoder_);

    auto outputs = vision_encoder_->forward(inputs);

    if (!copy_float_output(outputs, "image_features", image_features)) {
        std::cerr << "[trtmc] Vision encoder has no 'image_features' output" << std::endl;
        return false;
    }

    copy_deepstack_outputs(outputs, deepstack_features);
    return true;
}

} // namespace trtmc

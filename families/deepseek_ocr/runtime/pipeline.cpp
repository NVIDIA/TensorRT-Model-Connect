/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_ocr/runtime/pipeline.h"

#include "families/deepseek_ocr/runtime/image_preprocessor.h"
#include "families/deepseek_ocr/runtime/tensor_names.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace trtmc {

namespace {

// The next decode step would store one more K/V row. A full cache ends the
// generation, as max_new_tokens does, instead of dropping the prompt's rows.
// A state without a length limit (max_length() < 0) never fills.
bool kv_cache_full(const DeepseekOcrInferenceState& state) {
    const int32_t max_length = state.max_length();
    return max_length >= 0 && state.position() >= max_length;
}

void validate_pipeline_components(const ITrtModule* text_decoder,
                                  const DeepseekOcrInferenceState* state,
                                  const ITrtModule* prefill) {
    if (text_decoder == nullptr || !text_decoder->ok())
        throw std::runtime_error("DeepseekOcrPipeline: invalid text decoder");
    if (state == nullptr || !state->ok())
        throw std::runtime_error("DeepseekOcrPipeline: invalid inference state");
    if (prefill != nullptr && !prefill->ok())
        throw std::runtime_error("DeepseekOcrPipeline: invalid prefill decoder");
}

void sync_vision_config(DeepseekOcrConfig& config, const DeepseekOcrPreprocessConfig& preprocess) {
    if (config.image_token_id < 0 && preprocess.image_token_id >= 0)
        config.image_token_id = preprocess.image_token_id;
    if (config.vision_output_dim <= 0 && preprocess.vision_output_dim > 0)
        config.vision_output_dim = preprocess.vision_output_dim;
}

Span<const internal::ConfigField> deepseek_ocr_config_fields() {
    static const std::vector<internal::ConfigField> fields{
        {"max_new_tokens", internal::ConfigKind::I64, internal::ConfigValue{INT64_C(128)},
         "Maximum number of new tokens to generate."},
        {"temperature", internal::ConfigKind::F64, internal::ConfigValue{1.0},
         "Sampling temperature (>= 0.0)."},
        {"top_k", internal::ConfigKind::I64, internal::ConfigValue{INT64_C(1)},
         "Top-K sampling limit (1 = greedy unless top_p/min_p active; <= 0 = disabled)."},
        {"top_p", internal::ConfigKind::F64, internal::ConfigValue{1.0},
         "Nucleus sampling probability threshold in [0.0, 1.0]."},
        {"min_p", internal::ConfigKind::F64, internal::ConfigValue{0.0},
         "Minimum probability filter threshold in [0.0, 1.0]."},
        {"seed", internal::ConfigKind::I64, internal::ConfigValue{INT64_C(-1)},
         "Random seed (-1 = deterministic argmax when sampling disabled)."},
        {"eos_token_id", internal::ConfigKind::I64, std::nullopt,
         "Override EOS token ID (-1 or omitted uses the model default)."},
    };
    return {fields.data(), fields.size()};
}

int32_t checked_i32(int64_t value, const char* name, int64_t min_value, int64_t max_value) {
    if (value < min_value || value > max_value)
        throw internal::ConfigError(std::string(name) + " out of range");
    return static_cast<int32_t>(value);
}

float checked_f32(double value, const char* name, double min_value, double max_value) {
    if (!std::isfinite(value) || value < min_value || value > max_value)
        throw internal::ConfigError(std::string(name) + " out of range");
    return static_cast<float>(value);
}

struct ResolvedConfig {
    int32_t max_new_tokens{128};
    DeepseekOcrSamplingParams sampling;
};

ResolvedConfig resolve_config(internal::ConfigView config, int32_t default_eos) {
    internal::validate_config(deepseek_ocr_config_fields(), config);

    ResolvedConfig resolved;
    resolved.sampling.eos_token_id = default_eos;

    const auto i32_min = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
    const auto i32_max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    const auto f32_max = static_cast<double>(std::numeric_limits<float>::max());

    for (const auto& entry : config) {
        if (entry.name == "max_new_tokens") {
            resolved.max_new_tokens = checked_i32(internal::config_value_as<int64_t>(entry.value),
                                                  "max_new_tokens", 1, i32_max);
        } else if (entry.name == "temperature") {
            resolved.sampling.temperature = checked_f32(
                internal::config_value_as<double>(entry.value), "temperature", 0.0, f32_max);
        } else if (entry.name == "top_k") {
            resolved.sampling.top_k = checked_i32(internal::config_value_as<int64_t>(entry.value),
                                                  "top_k", i32_min, i32_max);
        } else if (entry.name == "top_p") {
            resolved.sampling.top_p =
                checked_f32(internal::config_value_as<double>(entry.value), "top_p", 0.0, 1.0);
        } else if (entry.name == "min_p") {
            resolved.sampling.min_p =
                checked_f32(internal::config_value_as<double>(entry.value), "min_p", 0.0, 1.0);
        } else if (entry.name == "seed") {
            resolved.sampling.seed =
                checked_i32(internal::config_value_as<int64_t>(entry.value), "seed", -1, i32_max);
        } else if (entry.name == "eos_token_id") {
            const int32_t eos = checked_i32(internal::config_value_as<int64_t>(entry.value),
                                            "eos_token_id", -1, i32_max);
            resolved.sampling.eos_token_id = (eos >= 0) ? eos : default_eos;
        }
    }
    return resolved;
}

struct ParsedRequest {
    std::string prompt;
    const internal::ImageView* image{nullptr};
};

ParsedRequest parse_request(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User) {
        throw std::invalid_argument(
            "DeepseekOcrPipeline requires exactly one user message without tools");
    }

    ParsedRequest parsed;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            parsed.prompt.append(text->text);
        } else if (const auto* image = std::get_if<internal::ImageView>(&part)) {
            if (parsed.image != nullptr)
                throw std::invalid_argument("DeepseekOcrPipeline supports at most one image");
            parsed.image = image;
        } else {
            throw std::invalid_argument("DeepseekOcrPipeline supports only text and image parts");
        }
    }

    if (parsed.prompt.empty() && parsed.image == nullptr)
        throw std::invalid_argument("DeepseekOcrPipeline requires non-empty text or an image");

    if (parsed.image != nullptr) {
        const auto& img = *parsed.image;
        if (img.pixels == nullptr || img.height <= 0 || img.width <= 0 || img.channels != 3)
            throw std::invalid_argument("DeepseekOcrPipeline: invalid RGB float image");
        const auto h = static_cast<std::size_t>(img.height);
        const auto w = static_cast<std::size_t>(img.width);
        if (h > std::numeric_limits<std::size_t>::max() / w / 3 || img.pixel_count != h * w * 3)
            throw std::invalid_argument("DeepseekOcrPipeline: image pixel_count mismatch");
    }

    return parsed;
}

} // namespace

DeepseekOcrPipeline::DeepseekOcrPipeline(std::unique_ptr<ITrtModule> text_decoder,
                                         std::unique_ptr<ITrtModule> vision_encoder,
                                         std::unique_ptr<DeepseekOcrInferenceState> state,
                                         DeepseekOcrConfig config,
                                         DeepseekOcrPreprocessConfig vl_preprocess,
                                         cudaStream_t stream, std::shared_ptr<ITokenizer> tokenizer,
                                         std::string model_id_str,
                                         std::unique_ptr<ITrtModule> prefill)
    : text_decoder_(std::move(text_decoder)), prefill_(std::move(prefill)),
      vision_encoder_(std::move(vision_encoder)), state_(std::move(state)), config_(config),
      vl_preprocess_(std::move(vl_preprocess)), stream_(stream), tokenizer_(std::move(tokenizer)),
      model_id_(std::move(model_id_str)) {
    validate_pipeline_components(text_decoder_.get(), state_.get(), prefill_.get());
    sync_vision_config(config_, vl_preprocess_);
}

std::vector<internal::TaskInstance> DeepseekOcrPipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, deepseek_ocr_config_fields())};
}

TextResult DeepseekOcrPipeline::run(const internal::ImagesTextToTextRequest& request,
                                    internal::ConfigView config) {
    if (!tokenizer_)
        throw std::runtime_error("DeepseekOcrPipeline: no tokenizer configured");

    const auto resolved = resolve_config(config, config_.id_eos);
    const auto parsed = parse_request(request);

    if (parsed.image == nullptr) {
        auto input_ids = tokenizer_->encode(parsed.prompt);
        auto output_ids = generate_from_ids(input_ids, resolved.max_new_tokens, resolved.sampling);

        std::vector<int32_t> new_tokens(
            output_ids.begin() + static_cast<std::ptrdiff_t>(input_ids.size()), output_ids.end());
        std::string text = tokenizer_->decode(new_tokens);

        auto result = TextResult{std::move(text), std::move(new_tokens)};
        result.setup_ms = last_setup_ms_;
        return result;
    }

    if (!vision_encoder_)
        throw std::runtime_error("DeepseekOcrPipeline: no vision encoder configured");

    const auto decoded =
        convert_float_to_decoded(parsed.image->pixels, parsed.image->height, parsed.image->width);
    const auto preprocessed = deepseek_ocr_preprocess_decoded_image(decoded, vl_preprocess_);
    if (!preprocessed.ok)
        throw std::runtime_error("DeepseekOcrPipeline: image preprocessing failed");

    std::vector<float> features;
    std::vector<std::vector<float>> deepstack_features;
    if (!run_vision_encoder(preprocessed, features, &deepstack_features))
        throw std::runtime_error("DeepseekOcrPipeline: vision encoder failed");

    const int32_t dim = infer_feature_dim(*vision_encoder_, config_.vision_output_dim);
    if (dim <= 0)
        throw std::runtime_error("DeepseekOcrPipeline: cannot determine vision feature dim");
    const int32_t nf = static_cast<int32_t>(features.size() / static_cast<std::size_t>(dim));

    auto input_ids = tokenizer_->encode(deepseek_ocr_format_prompt(parsed.prompt, vl_preprocess_));
    auto out = generate_vl_from_ids(input_ids, features, deepstack_features, nf, dim,
                                    resolved.max_new_tokens, resolved.sampling);

    std::vector<int32_t> new_tokens(out.begin() + static_cast<std::ptrdiff_t>(input_ids.size()),
                                    out.end());
    auto result = TextResult{tokenizer_->decode(new_tokens), std::move(new_tokens)};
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

bool gather_vl_prefill_kv_pointers(ITrtModule& prefill, const DeepseekOcrConfig& config,
                                   std::vector<const void*>& present_k,
                                   std::vector<const void*>& present_v) {
    present_k.resize(static_cast<std::size_t>(config.num_layers));
    present_v.resize(static_cast<std::size_t>(config.num_layers));
    for (int32_t layer = 0; layer < config.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        present_k[index] =
            prefill.device_ptr(deepseek_ocr_expand_layer_name(config.present_k_pattern, layer));
        present_v[index] =
            prefill.device_ptr(deepseek_ocr_expand_layer_name(config.present_v_pattern, layer));
        if (present_k[index] == nullptr || present_v[index] == nullptr)
            return false;
    }
    return true;
}

DeepseekOcrKvCache* eligible_vl_prefill_cache(ITrtModule* prefill, DeepseekOcrInferenceState* state,
                                              const DeepseekOcrConfig& config,
                                              int32_t sequence_length, int32_t feature_dim) {
    if (prefill == nullptr)
        return nullptr;
    if (sequence_length <= 0 || feature_dim <= 0 || config.num_layers <= 0)
        return nullptr;
    if (!prefill->has_input("input_embed"))
        return nullptr;
    if (config.prefill_max_length > 0 && sequence_length > config.prefill_max_length)
        return nullptr;
    return dynamic_cast<DeepseekOcrKvCache*>(state);
}

bool valid_vl_features(const std::vector<float>& image_features, int32_t num_features,
                       int32_t feature_dim) {
    if (num_features < 0)
        return false;
    const auto required =
        static_cast<std::size_t>(num_features) * static_cast<std::size_t>(feature_dim);
    return image_features.size() >= required;
}

void add_vl_prefill_base_inputs(TensorMap& inputs, DeepseekOcrInferenceState& state,
                                const std::vector<int32_t>& input_ids,
                                VlSequenceEmbeddingInputs& embedding_inputs, int32_t feature_dim) {
    const auto sequence_length = static_cast<int32_t>(input_ids.size());
    inputs["token_id"] =
        Tensor{const_cast<int32_t*>(input_ids.data()), {sequence_length}, DType::kInt32};
    state.prepare_step(inputs, sequence_length);
    inputs["input_embed"] = Tensor{
        embedding_inputs.input_embed.data(), {sequence_length, feature_dim}, DType::kFloat32};
    inputs["use_input_embed"] =
        Tensor{embedding_inputs.use_input_embed.data(), {sequence_length, 1}, DType::kFloat32};
}

bool add_vl_prefill_deepstack_inputs(ITrtModule& prefill, TensorMap& inputs,
                                     VlSequenceEmbeddingInputs& embedding_inputs,
                                     int32_t sequence_length, int32_t feature_dim) {
    if (!prefill.has_input("deepstack_active"))
        return true;
    inputs["deepstack_active"] =
        Tensor{embedding_inputs.deepstack_active.data(), {sequence_length, 1}, DType::kFloat32};
    for (std::size_t level = 0;; ++level) {
        const auto name = "deepstack_embed_" + std::to_string(level);
        if (!prefill.has_input(name))
            break;
        if (level >= embedding_inputs.deepstack_embed.size())
            return false;
        inputs[name] = Tensor{embedding_inputs.deepstack_embed[level].data(),
                              {sequence_length, feature_dim},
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
    throw std::runtime_error("DeepseekOcrPipeline: invalid input embedding dimension");
}

std::vector<int64_t> selector_shape(const ITrtModule& decoder, const std::string& name) {
    return decoder.input_rank(name) == 2 ? std::vector<int64_t>{1, 1} : std::vector<int64_t>{1};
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

void add_text_step_embedding_inputs(ITrtModule& decoder, const DeepseekOcrConfig& config,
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

Tensor make_pixel_values_tensor(const DeepseekOcrPreprocessedImage& preprocessed,
                                const ITrtModule& encoder) {
    Tensor pixel_t;
    pixel_t.data = const_cast<float*>(preprocessed.pixel_values.data());
    for (const auto& info : encoder.input_info()) {
        if (info.name == "pixel_values") {
            pixel_t.shape = info.shape;
            break;
        }
    }
    if (pixel_t.shape.empty())
        pixel_t.shape = {static_cast<int64_t>(preprocessed.pixel_values.size())};
    pixel_t.dtype = DType::kFloat32;
    return pixel_t;
}

void add_image_grid_input(TensorMap& inputs, const DeepseekOcrPreprocessedImage& preprocessed,
                          const ITrtModule& encoder) {
    if (!encoder.has_input("image_grid_hws") || preprocessed.image_grid_hws.empty())
        return;

    Tensor grid_t;
    grid_t.data = const_cast<int32_t*>(preprocessed.image_grid_hws.data());
    grid_t.shape = {static_cast<int64_t>(preprocessed.image_grid_hws.size() / 2), 2};
    grid_t.dtype = DType::kInt32;
    inputs["image_grid_hws"] = grid_t;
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

} // namespace

void DeepseekOcrPipeline::reset_generation_context(int32_t prompt_length) {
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

std::vector<int32_t>
DeepseekOcrPipeline::generate_from_ids(const std::vector<int32_t>& input_ids,
                                       int32_t max_new_tokens,
                                       const DeepseekOcrSamplingParams& params) {
    if (max_new_tokens == 0 || input_ids.empty())
        return input_ids;

    auto local_sampler = create_deepseek_ocr_sampler(params);
    auto* active_sampler = local_sampler.get();
    active_sampler->reset();

    reset_generation_context(static_cast<int32_t>(input_ids.size()));

    std::vector<float> logits;

    for (std::size_t i = 0; i + 1 < input_ids.size(); ++i)
        run_text_step(input_ids[i], logits);

    run_text_step(input_ids.back(), logits);

    std::vector<int32_t> output = input_ids;
    const int32_t vocab_size = static_cast<int32_t>(logits.size());

    for (int32_t step = 0; step < max_new_tokens; ++step) {
        DeepseekOcrSampleResult result = active_sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        if (result.is_eos)
            break;
        if (kv_cache_full(*state_))
            break;
        run_text_step(result.token_id, logits);
    }

    return output;
}

std::vector<int32_t> DeepseekOcrPipeline::generate_vl_from_ids(
    const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
    const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
    int32_t feature_dim, int32_t max_new_tokens, const DeepseekOcrSamplingParams& params) {
    if (max_new_tokens == 0 || input_ids.empty())
        return input_ids;

    auto local_sampler = create_deepseek_ocr_sampler(params);
    auto* active_sampler = local_sampler.get();
    active_sampler->reset();

    reset_generation_context(static_cast<int32_t>(input_ids.size()));

    std::vector<float> logits;
    if (!run_vl_prefill_batched(input_ids, image_features, deepstack_features, num_features,
                                feature_dim, logits)) {
        int32_t feature_index = 0;
        for (const auto& tid : input_ids)
            run_vl_prefill_token(tid, image_features, deepstack_features, num_features, feature_dim,
                                 feature_index, logits);
    }
    state_->mark_prefill_complete();

    std::vector<int32_t> output = input_ids;
    run_vl_decode_loop(active_sampler, params, output, logits, max_new_tokens);
    return output;
}

bool DeepseekOcrPipeline::run_vl_prefill_batched(
    const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
    const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
    int32_t feature_dim, std::vector<float>& logits) {
    const auto sq = static_cast<int32_t>(input_ids.size());
    auto* kv_cache =
        eligible_vl_prefill_cache(prefill_.get(), state_.get(), config_, sq, feature_dim);
    if (kv_cache == nullptr)
        return false;
    if (!valid_vl_features(image_features, num_features, feature_dim))
        return false;

    kv_cache->bind_cache_inputs(*prefill_);
    auto embedding_inputs =
        build_vl_sequence_embedding_inputs(input_ids, config_.image_token_id, image_features,
                                           deepstack_features, num_features, feature_dim);

    TensorMap inputs;
    add_vl_prefill_base_inputs(inputs, *state_, input_ids, embedding_inputs, feature_dim);
    if (!add_vl_prefill_deepstack_inputs(*prefill_, inputs, embedding_inputs, sq, feature_dim))
        return false;

    auto outputs = prefill_->forward(inputs);
    if (!copy_last_prefill_logits(outputs, config_.vocab_size, logits))
        return false;

    std::vector<const void*> present_k;
    std::vector<const void*> present_v;
    if (!gather_vl_prefill_kv_pointers(*prefill_, config_, present_k, present_v))
        return false;
    kv_cache->write_prefill_kv(present_k, present_v, sq);
    return true;
}

void DeepseekOcrPipeline::run_vl_prefill_token(
    int32_t token_id, const std::vector<float>& image_features,
    const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
    int32_t feature_dim, int32_t& feature_index, std::vector<float>& logits) {
    const bool use_image_embed = token_id == config_.image_token_id && feature_index < num_features;
    if (!use_image_embed) {
        run_text_step_with_embed(token_id, nullptr, 0.0F, {}, 0.0F, logits);
        return;
    }

    const float* embed =
        image_features.data() + static_cast<std::size_t>(feature_index) * feature_dim;
    const auto deepstack_embeds =
        select_deepstack_feature_pointers(deepstack_features, feature_index, feature_dim);
    run_text_step_with_embed(token_id, embed, 1.0F, deepstack_embeds,
                             deepstack_embeds.empty() ? 0.0F : 1.0F, logits);
    ++feature_index;
}

void DeepseekOcrPipeline::run_vl_decode_loop(DeepseekOcrISampler* sampler,
                                             const DeepseekOcrSamplingParams& params,
                                             std::vector<int32_t>& output,
                                             std::vector<float>& logits, int32_t max_new_tokens) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        DeepseekOcrSampleResult result = sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        if (result.is_eos)
            break;
        if (kv_cache_full(*state_))
            break;
        run_text_step(result.token_id, logits);
    }
}

void DeepseekOcrPipeline::run_text_step(int32_t token_id, std::vector<float>& logits) {
    run_text_step_with_embed(token_id, nullptr, 0.0F, {}, 0.0F, logits);
}

void DeepseekOcrPipeline::run_text_step_with_embed(
    int32_t token_id, const float* input_embed, float use_input_embed,
    const std::vector<const float*>& deepstack_embeds, float deepstack_active,
    std::vector<float>& logits) {
    TensorMap inputs;

    Tensor token_t;
    token_t.data = &token_id;
    token_t.shape = {1};
    token_t.dtype = DType::kInt32;
    inputs["token_id"] = token_t;

    state_->prepare_step(inputs);

    std::vector<float> zero_embed;
    std::vector<float> zero_deepstack;
    add_text_step_embedding_inputs(*text_decoder_, config_, inputs, input_embed, use_input_embed,
                                   deepstack_embeds, deepstack_active, zero_embed, zero_deepstack);

    auto outputs = text_decoder_->forward(inputs);

    auto it = outputs.find("logits");
    if (it == outputs.end())
        throw std::runtime_error("DeepseekOcrPipeline: no 'logits' output");

    auto n = it->second.numel();
    logits.resize(static_cast<std::size_t>(n));
    std::memcpy(logits.data(), it->second.data, n * sizeof(float));

    state_->advance();
}

bool DeepseekOcrPipeline::run_vision_encoder(const DeepseekOcrPreprocessedImage& preprocessed,
                                             std::vector<float>& image_features,
                                             std::vector<std::vector<float>>* deepstack_features) {
    if (!vision_encoder_ || !vision_encoder_->ok())
        return false;

    TensorMap inputs;
    inputs["pixel_values"] = make_pixel_values_tensor(preprocessed, *vision_encoder_);
    add_image_grid_input(inputs, preprocessed, *vision_encoder_);

    auto outputs = vision_encoder_->forward(inputs);

    if (!copy_float_output(outputs, "image_features", image_features)) {
        std::cerr << "[trtmc] Vision encoder has no 'image_features' output" << std::endl;
        return false;
    }

    copy_deepstack_outputs(outputs, deepstack_features);
    return true;
}

} // namespace trtmc

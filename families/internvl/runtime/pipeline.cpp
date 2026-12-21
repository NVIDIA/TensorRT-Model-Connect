/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/internvl/runtime/pipeline.h"

#include "families/internvl/runtime/image_preprocessor.h"
#include "families/internvl/runtime/internvl_generation_budget.h"
#include "families/internvl/runtime/tensor_names.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace trtmc {

namespace {

// The next decode step would store one more K/V row. A full cache ends the
// generation, as max_new_tokens does, instead of dropping the prompt's rows.
// A state without a length limit (max_length() < 0) never fills.
bool kv_cache_full(const InternvlInferenceState& state) {
    const int32_t max_length = state.max_length();
    return max_length >= 0 && state.position() >= max_length;
}

void validate_pipeline_components(const ITrtModule* text_decoder,
                                  const InternvlInferenceState* state, const ITrtModule* prefill) {
    if (text_decoder == nullptr || !text_decoder->ok())
        throw std::runtime_error("InternVlPipeline: invalid text decoder");
    if (state == nullptr || !state->ok())
        throw std::runtime_error("InternVlPipeline: invalid inference state");
    if (prefill != nullptr && !prefill->ok())
        throw std::runtime_error("InternVlPipeline: invalid prefill decoder");
}

void sync_vision_config(InternVlConfig& config, const InternVlPreprocessConfig& preprocess) {
    if (config.image_token_id < 0 && preprocess.image_token_id >= 0)
        config.image_token_id = preprocess.image_token_id;
    if (config.vision_output_dim <= 0 && preprocess.vision_output_dim > 0)
        config.vision_output_dim = preprocess.vision_output_dim;
}

} // namespace

InternVlPipeline::InternVlPipeline(std::unique_ptr<ITrtModule> text_decoder,
                                   std::unique_ptr<ITrtModule> vision_encoder,
                                   std::unique_ptr<InternvlInferenceState> state,
                                   InternVlConfig config, InternVlPreprocessConfig vl_preprocess,
                                   cudaStream_t stream, std::shared_ptr<ITokenizer> tokenizer,
                                   std::string model_id_str, std::unique_ptr<ITrtModule> prefill)
    : text_decoder_(std::move(text_decoder)), prefill_(std::move(prefill)),
      vision_encoder_(std::move(vision_encoder)), state_(std::move(state)), config_(config),
      vl_preprocess_(std::move(vl_preprocess)), stream_(stream), tokenizer_(std::move(tokenizer)),
      model_id_(std::move(model_id_str)) {
    validate_pipeline_components(text_decoder_.get(), state_.get(), prefill_.get());
    sync_vision_config(config_, vl_preprocess_);
}

std::vector<internal::TaskInstance> InternVlPipeline::task_bindings() {
    std::vector<internal::TaskInstance> out;
    const auto& prep = vl_preprocess_;
    const auto tiles = prep.preprocessor_type == "dynamic_tiles_chw" ? prep.min_image_tiles : 1;
    const int64_t views = int64_t{tiles} + (tiles > 1 && prep.use_thumbnail ? 1 : 0);
    const int64_t pads = views * prep.num_image_pad_tokens;
    bool image_fits = false;
    if (vision_encoder_ && tokenizer_ && tiles > 0 && pads > 0 &&
        pads < config_.prefill_max_length) {
        const auto ids =
            tokenizer_->encode(internvl_format_prompt("", prep, static_cast<int32_t>(views)));
        image_fits = ids.size() < static_cast<std::size_t>(config_.prefill_max_length) &&
                     std::count(ids.begin(), ids.end(), config_.image_token_id) == pads;
    }
    if (image_fits)
        out.push_back(internal::bind<internal::IImagesTextToText>(*this, task_fields_.entries));
    else if (config_.primary_task == internal::IImagesTextToText::kTask)
        throw std::invalid_argument("InternVL image prefix does not fit the primary profile");
    out.push_back(internal::bind<internal::ITextContinuation>(*this, task_fields_.entries));
    return out;
}
void InternVlPipeline::validate_text_size(std::size_t bytes) const {
    if (bytes > 256 * 1024)
        throw internal::ConfigError("InternVL input exceeds 256 KiB");
    const auto width = tokenizer_ ? tokenizer_->max_input_bytes_per_token() : 0;
    const auto capacity = state_->max_length();
    if (width && bytes && capacity >= 0 &&
        (bytes - 1) / width >= static_cast<std::size_t>(capacity))
        throw internal::ConfigError("InternVL text exceeds the decoder cache profile");
}
void InternVlPipeline::validate_ids(const std::vector<int32_t>& ids) const {
    const int32_t cap = state_->max_length();
    if (ids.size() > INT32_MAX || (cap >= 0 && ids.size() > static_cast<size_t>(cap)))
        throw internal::ConfigError("InternVL prompt exceeds the cache profile");
    if (std::any_of(ids.begin(), ids.end(),
                    [&](int32_t token) { return token < 0 || token >= config_.vocab_size; }))
        throw std::invalid_argument("InternVL prefix contains an out-of-vocabulary token");
}
TextResult InternVlPipeline::run(const internal::TextContinuationRequest& input,
                                 internal::ConfigView opts) {
    const auto cfg = internvl::task_config(opts, task_fields_, config_.vocab_size, false);
    if (const auto* text = std::get_if<std::string_view>(&input.prefix)) {
        if (!text->empty() && !text->data())
            throw std::invalid_argument("InternVL text prefix has no storage");
        validate_text_size(text->size());
        return generate(std::string(*text), cfg);
    }
    const auto cap = state_->max_length();
    const auto ids = internvl::token_prefix(std::get<Span<const int32_t>>(input.prefix),
                                            cap < 0 ? INT32_MAX : cap, config_.vocab_size);
    std::lock_guard<std::mutex> lock(generation_mutex_);
    return continue_text(ids, cfg);
}
TextResult InternVlPipeline::generate(const std::string& prompt, const TextGenerationConfig& cfg) {
    if (!tokenizer_)
        throw std::runtime_error("InternVL requires a tokenizer");
    validate_text_size(prompt.size());
    std::lock_guard<std::mutex> lock(generation_mutex_);
    return continue_text(tokenizer_->encode(prompt), cfg);
}
TextResult InternVlPipeline::continue_text(const std::vector<int32_t>& input_ids,
                                           const TextGenerationConfig& cfg) {
    if (!tokenizer_)
        throw std::runtime_error("InternVL requires a tokenizer");
    validate_ids(input_ids);
    if (input_ids.empty())
        return {};
    auto [max_new, eos] = resolve_gen_limits(cfg);
    auto sp = internvl_sampling_params_from_config(cfg, eos);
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
    if (feature_dim <= 0 || sq > std::vector<float>().max_size() / static_cast<size_t>(feature_dim))
        throw std::runtime_error("InternVL prompt embedding size exceeds its addressable storage");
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

bool gather_vl_prefill_kv_pointers(ITrtModule& prefill, const InternVlConfig& config,
                                   std::vector<const void*>& present_k,
                                   std::vector<const void*>& present_v) {
    present_k.resize(static_cast<std::size_t>(config.num_layers));
    present_v.resize(static_cast<std::size_t>(config.num_layers));
    for (int32_t layer = 0; layer < config.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        present_k[index] =
            prefill.device_ptr(internvl_expand_layer_name(config.present_k_pattern, layer));
        present_v[index] =
            prefill.device_ptr(internvl_expand_layer_name(config.present_v_pattern, layer));
        if (present_k[index] == nullptr || present_v[index] == nullptr)
            return false;
    }
    return true;
}

InternvlKvCache* eligible_vl_prefill_cache(ITrtModule* prefill, InternvlInferenceState* state,
                                           const InternVlConfig& config, int32_t sequence_length,
                                           int32_t feature_dim) {
    if (prefill == nullptr)
        return nullptr;
    if (sequence_length <= 0 || feature_dim <= 0 || config.num_layers <= 0)
        return nullptr;
    if (!prefill->has_input("input_embed"))
        return nullptr;
    if (config.prefill_max_length > 0 && sequence_length > config.prefill_max_length)
        return nullptr;
    return dynamic_cast<InternvlKvCache*>(state);
}

bool valid_vl_features(const std::vector<float>& image_features, int32_t num_features,
                       int32_t feature_dim) {
    if (num_features < 0)
        return false;
    const auto required =
        static_cast<std::size_t>(num_features) * static_cast<std::size_t>(feature_dim);
    return image_features.size() >= required;
}

void add_vl_prefill_base_inputs(TensorMap& inputs, InternvlInferenceState& state,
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

std::size_t float_elements(const Tensor& tensor) {
    if (tensor.dtype != DType::kFloat32 || !tensor.data ||
        reinterpret_cast<std::uintptr_t>(tensor.data) % alignof(float) || tensor.shape.empty())
        throw std::runtime_error("InternVL expected a nonempty F32 tensor");
    std::size_t n = 1;
    for (const auto dim : tensor.shape) {
        if (dim <= 0 || static_cast<uint64_t>(dim) > PTRDIFF_MAX / sizeof(float) / n)
            throw std::runtime_error("invalid InternVL F32 tensor shape");
        n *= static_cast<std::size_t>(dim);
    }
    return n;
}

bool copy_last_prefill_logits(const TensorMap& outputs, int32_t vocab_size,
                              std::vector<float>& logits) {
    const auto logits_it = outputs.find("logits");
    if (logits_it == outputs.end())
        return false;
    const auto size = static_cast<std::size_t>(vocab_size);
    const auto& tensor = logits_it->second;
    const auto n = float_elements(tensor);
    if (vocab_size <= 0 || tensor.shape.back() != vocab_size || n < size)
        throw std::runtime_error("InternVL prefill logits do not match its vocabulary");
    const auto offset = n - size;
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
    throw std::runtime_error("InternVlPipeline: invalid input embedding dimension");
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

void add_text_step_embedding_inputs(ITrtModule& decoder, const InternVlConfig& config,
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

Tensor make_pixel_values_tensor(const InternVlPreprocessedImage& preprocessed,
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
    if (float_elements(pixel_t) != preprocessed.pixel_values.size())
        throw std::runtime_error("InternVL preprocessed pixel count disagrees with vision plan");
    return pixel_t;
}

void add_image_grid_input(TensorMap& inputs, const InternVlPreprocessedImage& preprocessed,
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

    const auto n = float_elements(it->second);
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
        const auto ds_n = float_elements(ds_it->second);
        deepstack_features->emplace_back(static_cast<std::size_t>(ds_n));
        std::memcpy(deepstack_features->back().data(), ds_it->second.data, ds_n * sizeof(float));
    }
}

} // namespace

std::pair<int32_t, int32_t>
InternVlPipeline::resolve_gen_limits(const TextGenerationConfig& cfg) const {
    int32_t max_new = (cfg.max_new_tokens > 0) ? cfg.max_new_tokens : 128;
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    return {max_new, eos};
}

TextResult InternVlPipeline::generate(const std::string& prompt, const float* image_pixels,
                                      int32_t image_height, int32_t image_width,
                                      const TextGenerationConfig& cfg) {
    if (!tokenizer_)
        throw std::runtime_error("InternVlPipeline: no tokenizer configured");

    bool valid = image_pixels && image_height > 0 && image_width > 0;
    if (!valid || !vision_encoder_)
        return generate(prompt, cfg);

    std::lock_guard<std::mutex> lock(generation_mutex_);
    validate_text_size(prompt.size());
    auto decoded = convert_float_to_decoded(image_pixels, image_height, image_width);
    auto prep = internvl_preprocess_decoded_image(decoded, vl_preprocess_);
    return answer_image(image_ids(prompt, prep.num_tiles), prep, cfg);
}

std::vector<int32_t> InternVlPipeline::image_ids(const std::string& prompt, int32_t tiles) const {
    if (!tokenizer_ || tiles < 1 || vl_preprocess_.num_image_pad_tokens <= 0 ||
        std::int64_t{tiles} * vl_preprocess_.num_image_pad_tokens > INT32_MAX)
        throw std::invalid_argument("InternVL invalid visual prompt geometry");
    const auto visual_rows = std::int64_t{tiles} * vl_preprocess_.num_image_pad_tokens;
    if (state_->max_length() >= 0 && visual_rows > state_->max_length())
        throw internal::ConfigError("InternVL visual tokens exceed the decoder cache profile");
    const auto ids = tokenizer_->encode(internvl_format_prompt(prompt, vl_preprocess_, tiles));
    validate_ids(ids);
    if (std::count(ids.begin(), ids.end(), config_.image_token_id) !=
        std::int64_t{tiles} * vl_preprocess_.num_image_pad_tokens)
        throw std::invalid_argument("InternVL instruction contains a reserved image token");
    return ids;
}

TextResult InternVlPipeline::run(const internal::ImagesTextToTextRequest& request,
                                 internal::ConfigView opts) {
    const auto in = internvl::image_prompt(request);
    validate_text_size(in.prompt.size());
    const auto cfg = internvl::task_config(opts, task_fields_, config_.vocab_size, false);
    if (!vision_encoder_ || !tokenizer_)
        throw std::runtime_error("InternVL visual task requires its vision plan and tokenizer");
    const auto h = static_cast<int32_t>(in.image.height), w = static_cast<int32_t>(in.image.width);
    int32_t tiles = 1;
    if (vl_preprocess_.preprocessor_type == "dynamic_tiles_chw") {
        const auto grid =
            internvl_tile_grid(h, w, vl_preprocess_.fixed_image_size,
                               vl_preprocess_.min_image_tiles, vl_preprocess_.max_image_tiles);
        tiles = grid.first * grid.second;
        if (tiles > 1 && vl_preprocess_.use_thumbnail)
            ++tiles;
    }
    std::lock_guard<std::mutex> lock(generation_mutex_);
    const auto ids = image_ids(std::string(in.prompt), tiles);
    std::vector<uint8_t> owned;
    const auto pixels = internvl::rgb_bytes(in.image, owned);
    const auto preprocessed = internvl_preprocess_rgb(pixels, h, w, vl_preprocess_);
    if (preprocessed.num_tiles != tiles)
        throw std::runtime_error("InternVL preprocessor tile count mismatch");
    return answer_image(ids, preprocessed, cfg);
}

TextResult InternVlPipeline::answer_image(const std::vector<int32_t>& input_ids,
                                          const InternVlPreprocessedImage& preprocessed,
                                          const TextGenerationConfig& cfg) {
    if (!preprocessed.ok)
        throw std::runtime_error("InternVlPipeline: image preprocessing failed");

    std::vector<float> features;
    std::vector<std::vector<float>> deepstack_features;
    if (preprocessed.num_tiles > 1) {
        // Dynamic tiling: encode every tile on its own and splice the
        // features in tile order, as the reference model does.
        const std::size_t tile_values =
            preprocessed.pixel_values.size() / static_cast<std::size_t>(preprocessed.num_tiles);
        // Copy the metadata once and only the current tile's pixels per tile:
        // copying the whole multi-tile buffer per tile costs O(tiles^2).
        InternVlPreprocessedImage tile_image;
        tile_image.image_grid_hws = preprocessed.image_grid_hws;
        tile_image.channels = preprocessed.channels;
        tile_image.height = preprocessed.height;
        tile_image.width = preprocessed.width;
        tile_image.num_tiles = 1;
        tile_image.ok = preprocessed.ok;
        for (int32_t tile = 0; tile < preprocessed.num_tiles; ++tile) {
            const auto first =
                preprocessed.pixel_values.begin() + static_cast<std::ptrdiff_t>(tile * tile_values);
            tile_image.pixel_values.assign(first, first + static_cast<std::ptrdiff_t>(tile_values));
            std::vector<float> tile_features;
            std::vector<std::vector<float>> tile_deepstack;
            if (!run_vision_encoder(tile_image, tile_features, &tile_deepstack))
                throw std::runtime_error("InternVlPipeline: vision encoder failed");
            if (!tile_deepstack.empty())
                throw std::runtime_error(
                    "InternVlPipeline: dynamic image tiles do not support deepstack features");
            features.insert(features.end(), tile_features.begin(), tile_features.end());
        }
    } else if (!run_vision_encoder(preprocessed, features, &deepstack_features)) {
        throw std::runtime_error("InternVlPipeline: vision encoder failed");
    }

    int32_t dim = infer_feature_dim(*vision_encoder_, config_.vision_output_dim);
    if (dim <= 0)
        throw std::runtime_error("InternVlPipeline: cannot determine vision feature dim");
    const auto nf = std::int64_t{preprocessed.num_tiles} * vl_preprocess_.num_image_pad_tokens;
    if (nf <= 0 || nf > INT32_MAX ||
        static_cast<uint64_t>(nf) > SIZE_MAX / static_cast<size_t>(dim) ||
        features.size() != static_cast<size_t>(nf) * dim)
        throw std::runtime_error("InternVL output rows disagree with the input image placeholders");
    auto [max_new, eos] = resolve_gen_limits(cfg);
    // Up to max_image_tiles tiles of placeholders make the prompt long; stop
    // generation at the dense cache instead of sliding it over image tokens.
    max_new = internvl::generation_budget(static_cast<int32_t>(input_ids.size()), max_new,
                                          state_ ? state_->max_length() : 0);
    auto sp_vl = internvl_sampling_params_from_config(cfg, eos);
    auto out =
        generate_vl_from_ids(input_ids, features, deepstack_features, nf, dim, max_new, sp_vl);

    std::vector<int32_t> new_tokens(out.begin() + static_cast<std::ptrdiff_t>(input_ids.size()),
                                    out.end());
    auto result = TextResult{tokenizer_->decode(new_tokens), std::move(new_tokens)};
    result.setup_ms = last_setup_ms_;
    return result;
}

InternVlPipeline::GenerationResult
InternVlPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                               const TextGenerationConfig& cfg) {
    std::lock_guard<std::mutex> lock(generation_mutex_);
    validate_ids(input_ids);
    int32_t max_new = cfg.max_new_tokens;
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    auto sp = internvl_sampling_params_from_config(cfg, eos);
    return GenerationResult{generate_from_ids(input_ids, max_new, sp)};
}

void InternVlPipeline::reset_generation_context(int32_t prompt_length) {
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

std::vector<int32_t> InternVlPipeline::generate_from_ids(const std::vector<int32_t>& input_ids,
                                                         int32_t max_new_tokens,
                                                         const InternVlSamplingParams& params) {
    if (max_new_tokens == 0 || input_ids.empty())
        return input_ids;

    auto local_sampler = create_internvl_sampler(params);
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
        InternVlSampleResult result = active_sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        if (result.is_eos)
            break;
        if (kv_cache_full(*state_))
            break;
        run_text_step(result.token_id, logits);
    }

    return output;
}

std::vector<int32_t> InternVlPipeline::generate_vl_from_ids(
    const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
    const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
    int32_t feature_dim, int32_t max_new_tokens, const InternVlSamplingParams& params) {
    if (max_new_tokens == 0 || input_ids.empty())
        return input_ids;

    auto local_sampler = create_internvl_sampler(params);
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

bool InternVlPipeline::run_vl_prefill_batched(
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

    kv_cache->validate_prefill_outputs(*prefill_, sq);
    kv_cache->bind_cache_inputs(*prefill_);
    // Valid-prefix decoders write the prompt's K/V straight into the cache
    // (no device copies, and no host download of the present outputs).
    const bool kv_in_place = kv_cache->bind_present_to_cache_rows(*prefill_, sq);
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
    if (kv_in_place) {
        kv_cache->commit_cache_rows(sq);
        return true;
    }

    std::vector<const void*> present_k;
    std::vector<const void*> present_v;
    if (!gather_vl_prefill_kv_pointers(*prefill_, config_, present_k, present_v))
        return false;
    kv_cache->write_prefill_kv(present_k, present_v, sq);
    return true;
}

void InternVlPipeline::run_vl_prefill_token(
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

void InternVlPipeline::run_vl_decode_loop(InternVlISampler* sampler,
                                          const InternVlSamplingParams& params,
                                          std::vector<int32_t>& output, std::vector<float>& logits,
                                          int32_t max_new_tokens) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        InternVlSampleResult result = sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        if (result.is_eos)
            break;
        if (kv_cache_full(*state_))
            break;
        run_text_step(result.token_id, logits);
    }
}

void InternVlPipeline::run_text_step(int32_t token_id, std::vector<float>& logits) {
    run_text_step_with_embed(token_id, nullptr, 0.0F, {}, 0.0F, logits);
}

void InternVlPipeline::run_text_step_with_embed(int32_t token_id, const float* input_embed,
                                                float use_input_embed,
                                                const std::vector<const float*>& deepstack_embeds,
                                                float deepstack_active,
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
        throw std::runtime_error("InternVlPipeline: no 'logits' output");

    const auto n = float_elements(it->second);
    if (it->second.shape.back() != config_.vocab_size ||
        n != static_cast<size_t>(config_.vocab_size))
        throw std::runtime_error("InternVL decode logits do not match its vocabulary");
    logits.resize(static_cast<std::size_t>(n));
    std::memcpy(logits.data(), it->second.data, n * sizeof(float));

    state_->advance();
}

bool InternVlPipeline::run_vision_encoder(const InternVlPreprocessedImage& preprocessed,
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

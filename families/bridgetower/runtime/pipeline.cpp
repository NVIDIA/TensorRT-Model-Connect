/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bridgetower/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::bridgetower {
namespace {

constexpr const char* kEmbeddingSpace = "bridgetower";

std::vector<float> copy_float_output(const TensorMap& outputs, const char* name,
                                     std::size_t expected_count) {
    const auto found = outputs.find(name);
    if (found == outputs.end()) {
        throw std::runtime_error(std::string("bridgetower engine did not return ") + name);
    }
    const auto& tensor = found->second;
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 ||
        tensor.numel() != expected_count) {
        throw std::runtime_error(std::string("bridgetower engine returned an unusable ") + name);
    }
    std::vector<float> values(expected_count);
    std::memcpy(values.data(), tensor.data, expected_count * sizeof(float));
    if (!std::all_of(values.begin(), values.end(),
                     [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error(std::string("bridgetower engine produced non-finite ") + name);
    }
    return values;
}

void validate_image_view(const internal::ImageView& image) {
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3U / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3U * sizeof(float)) {
        throw std::invalid_argument("bridgetower requires contiguous float32 RGB input");
    }
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   std::unique_ptr<ITrtModule> cross_modal, std::shared_ptr<Tokenizer> tokenizer,
                   RuntimeConfig config, std::string primary_task)
    : vision_(std::move(vision)), text_(std::move(text)), cross_modal_(std::move(cross_modal)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      primary_task_(std::move(primary_task)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || !cross_modal_ ||
        !cross_modal_->ok()) {
        throw std::runtime_error("bridgetower pipeline: invalid engine module");
    }
    if (!tokenizer_) {
        throw std::runtime_error("bridgetower pipeline: missing tokenizer");
    }
    if (tokenizer_->vocab_size() > config_.vocab_size) {
        throw std::runtime_error("bridgetower tokenizer vocab exceeds embedding table rows");
    }
    if (tokenizer_->cls_id() != config_.bos_token_id ||
        tokenizer_->sep_id() != config_.eos_token_id) {
        throw std::runtime_error("bridgetower tokenizer cls/sep disagree with runtime config");
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    std::vector<internal::TaskInstance> bindings;
    if (config_.has_itc_heads) {
        bindings.push_back(internal::bind<internal::IImageTextToEmbedding>(*this));
        bindings.push_back(internal::bind<internal::IImageToEmbedding>(*this));
        bindings.push_back(internal::bind<internal::ITextToEmbedding>(*this));
    }
    if (config_.has_itm_head) {
        bindings.push_back(internal::bind<internal::ITextImageToRelevance>(*this));
    }
    return bindings;
}

Pipeline::VisionOutputs Pipeline::run_vision(const internal::ImageView& image) {
    validate_image_view(image);
    auto pixel_values = preprocess_image(
        static_cast<const float*>(image.data), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), config_.preprocess);
    Tensor pixels;
    pixels.data = pixel_values.data();
    pixels.shape = {1, 3, config_.preprocess.crop_size, config_.preprocess.crop_size};
    pixels.dtype = DType::kFloat32;

    const std::size_t bridge_count = static_cast<std::size_t>(config_.num_cross_layers) *
                                     static_cast<std::size_t>(config_.num_image_tokens) *
                                     static_cast<std::size_t>(config_.hidden_size);
    const std::lock_guard<std::mutex> guard(vision_mutex_);
    auto outputs = vision_->forward({{"pixel_values", pixels}});
    VisionOutputs result;
    result.image_bridge = copy_float_output(outputs, "image_bridge", bridge_count);
    if (config_.has_itc_heads) {
        result.image_embed_raw = copy_float_output(
            outputs, "image_embed_raw", static_cast<std::size_t>(config_.contrastive_hidden_size));
    }
    return result;
}

Pipeline::TextOutputs Pipeline::run_text(std::string_view text) {
    auto input_ids =
        tokenizer_->encode(text, static_cast<std::size_t>(config_.max_sequence_length));
    auto position_ids = make_position_ids(input_ids, config_.pad_token_id);
    const auto seq_len = static_cast<std::int32_t>(input_ids.size());
    std::vector<std::int32_t> attention_mask(input_ids.size(), 1);

    Tensor ids_tensor{input_ids.data(), {1, seq_len}, DType::kInt32};
    Tensor pos_tensor{position_ids.data(), {1, seq_len}, DType::kInt32};
    Tensor mask_tensor{attention_mask.data(), {1, seq_len}, DType::kInt32};

    const std::size_t bridge_count = static_cast<std::size_t>(config_.num_cross_layers) *
                                     static_cast<std::size_t>(seq_len) *
                                     static_cast<std::size_t>(config_.hidden_size);
    const std::lock_guard<std::mutex> guard(text_mutex_);
    auto outputs = text_->forward(
        {{"input_ids", ids_tensor}, {"position_ids", pos_tensor}, {"attention_mask", mask_tensor}});
    TextOutputs result;
    result.text_bridge = copy_float_output(outputs, "text_bridge", bridge_count);
    if (config_.has_itc_heads) {
        result.text_embed_raw = copy_float_output(
            outputs, "text_embed_raw", static_cast<std::size_t>(config_.contrastive_hidden_size));
    }
    result.attention_mask = std::move(attention_mask);
    result.seq_len = seq_len;
    return result;
}

Pipeline::CrossModalOutputs Pipeline::run_cross_modal(const VisionOutputs& vision,
                                                      const TextOutputs& text) {
    Tensor img_bridge{const_cast<float*>(vision.image_bridge.data()),
                      {1, config_.num_cross_layers, config_.num_image_tokens, config_.hidden_size},
                      DType::kFloat32};
    Tensor txt_bridge{const_cast<float*>(text.text_bridge.data()),
                      {1, config_.num_cross_layers, text.seq_len, config_.hidden_size},
                      DType::kFloat32};
    Tensor mask_tensor{
        const_cast<std::int32_t*>(text.attention_mask.data()), {1, text.seq_len}, DType::kInt32};

    const std::lock_guard<std::mutex> guard(cross_modal_mutex_);
    auto outputs = cross_modal_->forward({{"image_bridge", img_bridge},
                                          {"text_bridge", txt_bridge},
                                          {"attention_mask", mask_tensor}});
    CrossModalOutputs result;
    if (config_.has_itc_heads) {
        result.cross_embed_raw = copy_float_output(
            outputs, "cross_embed_raw", static_cast<std::size_t>(config_.contrastive_hidden_size));
    }
    if (config_.has_itm_head) {
        result.itm_logits = copy_float_output(outputs, "itm_logits", 2U);
    }
    return result;
}

internal::SemanticEmbeddingResult
Pipeline::run(const internal::ImageTextToEmbeddingRequest& request, internal::ConfigView config) {
    if (!config.empty()) {
        throw internal::ConfigError("bridgetower has no runtime configuration");
    }
    if (!config_.has_itc_heads) {
        throw std::runtime_error("bridgetower bundle does not carry ITC heads");
    }
    const auto vision = run_vision(request.image);
    const auto text = run_text(request.text);
    const auto cross = run_cross_modal(vision, text);

    internal::SemanticEmbeddingResult result;
    result.values = l2_normalize_fp64(cross.cross_embed_raw.data(), cross.cross_embed_raw.size());
    result.embedding_space = kEmbeddingSpace;
    result.pooling = "cross_modal_cls";
    result.normalization = "l2";
    return result;
}

internal::SemanticEmbeddingResult Pipeline::run(const internal::ImageToEmbeddingRequest& request,
                                                internal::ConfigView config) {
    if (!config.empty()) {
        throw internal::ConfigError("bridgetower has no runtime configuration");
    }
    if (!config_.has_itc_heads) {
        throw std::runtime_error("bridgetower bundle does not carry ITC heads");
    }
    const auto vision = run_vision(request.image);

    internal::SemanticEmbeddingResult result;
    result.values = l2_normalize_fp64(vision.image_embed_raw.data(), vision.image_embed_raw.size());
    result.embedding_space = kEmbeddingSpace;
    result.pooling = "cls";
    result.normalization = "l2";
    return result;
}

internal::SemanticEmbeddingResult Pipeline::run(const internal::TextToEmbeddingRequest& request,
                                                internal::ConfigView config) {
    if (!config.empty()) {
        throw internal::ConfigError("bridgetower has no runtime configuration");
    }
    if (!config_.has_itc_heads) {
        throw std::runtime_error("bridgetower bundle does not carry ITC heads");
    }
    if (request.role != internal::EmbeddingRole::Default) {
        throw std::invalid_argument("bridgetower embeds queries and documents the same way");
    }
    const auto text = run_text(request.text);

    internal::SemanticEmbeddingResult result;
    result.values = l2_normalize_fp64(text.text_embed_raw.data(), text.text_embed_raw.size());
    result.embedding_space = kEmbeddingSpace;
    result.pooling = "cls";
    result.normalization = "l2";
    return result;
}

internal::RelevanceResult Pipeline::run(const internal::TextImageToRelevanceRequest& request,
                                        internal::ConfigView config) {
    if (!config.empty()) {
        throw internal::ConfigError("bridgetower has no runtime configuration");
    }
    if (!config_.has_itm_head) {
        throw std::runtime_error("bridgetower bundle does not carry an ITM head");
    }
    const auto vision = run_vision(request.document);
    const auto text = run_text(request.query);
    const auto cross = run_cross_modal(vision, text);

    internal::RelevanceResult result;
    // Matches BridgeTowerForImageAndTextRetrieval: logits[0, 1] is the match logit.
    result.score = cross.itm_logits[1];
    result.kind = internal::ScoreKind::Logit;
    return result;
}

} // namespace trtmc::bridgetower

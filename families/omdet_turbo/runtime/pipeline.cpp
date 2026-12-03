/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omdet_turbo/runtime/pipeline.h"

#include "families/omdet_turbo/runtime/postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::omdet_turbo {
namespace {

constexpr float kMaskedAttnBias = -1.0e9F;

const internal::ConfigField kFields[] = {
    {"score_threshold", internal::ConfigKind::F64, std::nullopt,
     "Minimum sigmoid confidence score in [0, 1]; uses bundle default when unset"},
    {"nms_threshold", internal::ConfigKind::F64, std::nullopt,
     "Per-class NMS IoU threshold in [0, 1]; uses bundle default when unset"},
    {"max_num_det", internal::ConfigKind::I64, std::nullopt,
     "Maximum top-k proposals before filtering; defaults to num_queries"},
    {"task", internal::ConfigKind::String, std::nullopt,
     "Optional task prompt overriding 'Detect <classes>.'"},
};

float unit_threshold(internal::ConfigView supplied, std::string_view name, float fallback) {
    const auto val = internal::config_get<double>(supplied, kFields, name);
    if (!val.has_value())
        return fallback;
    if (!std::isfinite(*val) || *val < 0.0 || *val > 1.0)
        throw internal::ConfigError(std::string("omdet_turbo ") + std::string(name) +
                                    " must lie in [0, 1]");
    return static_cast<float>(*val);
}

std::int32_t max_det_option(internal::ConfigView supplied, std::int32_t fallback) {
    const auto val = internal::config_get<std::int64_t>(supplied, kFields, "max_num_det");
    if (!val.has_value())
        return fallback;
    if (*val <= 0 || *val > std::numeric_limits<std::int32_t>::max())
        throw internal::ConfigError("omdet_turbo max_num_det must be a positive int32");
    return static_cast<std::int32_t>(*val);
}

const Tensor& require_f32_output(const TensorMap& outputs, const char* name) {
    const auto found = outputs.find(name);
    if (found == outputs.end())
        throw std::runtime_error(std::string("omdet_turbo engine did not return ") + name);
    if (found->second.data == nullptr || found->second.dtype != DType::kFloat32 ||
        found->second.numel() <= 0) {
        throw std::runtime_error(std::string("omdet_turbo engine returned unusable ") + name);
    }
    return found->second;
}

} // namespace

OmDetTurboPipeline::OmDetTurboPipeline(std::unique_ptr<ITrtModule> text_encoder,
                                       std::unique_ptr<ITrtModule> detector,
                                       std::unique_ptr<ClipBpeTokenizer> tokenizer,
                                       RuntimeConfig config)
    : text_encoder_(std::move(text_encoder)), detector_(std::move(detector)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!text_encoder_ || !text_encoder_->ok() || !detector_ || !detector_->ok())
        throw std::runtime_error("OmDetTurboPipeline: invalid TensorRT engine");
    if (!tokenizer_)
        throw std::runtime_error("OmDetTurboPipeline: missing tokenizer");
    if (config_.max_text_len <= 1 || config_.text_hidden_size <= 0 ||
        config_.class_embed_dim <= 0 || config_.num_queries <= 0 || config_.max_classes <= 0 ||
        config_.max_text_batch <= 0) {
        throw std::runtime_error("OmDetTurboPipeline: invalid runtime config dimensions");
    }
}

std::vector<internal::TaskInstance> OmDetTurboPipeline::task_bindings() {
    return {internal::bind<internal::IImageTextToBoxes>(*this, kFields)};
}

internal::GroundedBoxesResult
OmDetTurboPipeline::run(const internal::ImageTextToBoxesRequest& request,
                        internal::ConfigView config) {
    const float score_threshold =
        unit_threshold(config, "score_threshold", config_.score_threshold);
    const float nms_threshold = unit_threshold(config, "nms_threshold", config_.nms_threshold);
    const std::int32_t max_num_det = max_det_option(config, config_.num_queries);
    const auto explicit_task =
        internal::config_get<std::string_view>(config, kFields, "task").value_or("");

    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3U / sizeof(float) ||
        image.byte_size != static_cast<std::size_t>(image.height) *
                               static_cast<std::size_t>(image.width) * 3U * sizeof(float)) {
        throw std::invalid_argument("omdet_turbo requires contiguous float32 RGB input");
    }
    if (request.text.empty())
        throw std::invalid_argument("omdet_turbo requires a non-empty class prompt");

    const auto classes = split_classes(request.text, config_.max_classes);
    const bool has_explicit_task =
        explicit_task.find_first_not_of(" \t\r\n") != std::string_view::npos;
    const auto task_prompt = build_task_prompt(classes, explicit_task);
    const auto num_classes = static_cast<std::int32_t>(classes.size());
    const std::int32_t seq_len = config_.max_text_len;

    // 1. Encode task prompt (B=1) -> task_features [1, seq_len, text_hidden_size].
    auto encoded_task = has_explicit_task ? tokenizer_->encode(task_prompt)
                                          : tokenizer_->encode_generated_task(task_prompt);
    std::int32_t task_eos_flat = encoded_task.eos_index;
    Tensor task_ids_t{encoded_task.input_ids.data(), {1, seq_len}, DType::kInt32};
    Tensor task_eos_t{&task_eos_flat, {1}, DType::kInt32};
    auto task_out =
        text_encoder_->forward({{"input_ids", task_ids_t}, {"eos_flat_indices", task_eos_t}});
    const Tensor& task_hidden_t = require_f32_output(task_out, "last_hidden_state");
    if (task_hidden_t.shape.size() != 3 || task_hidden_t.shape[0] != 1 ||
        task_hidden_t.shape[1] != seq_len || task_hidden_t.shape[2] != config_.text_hidden_size) {
        throw std::runtime_error("omdet_turbo text_encoder returned unexpected task hidden shape");
    }
    const auto task_elems =
        static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(config_.text_hidden_size);
    std::vector<float> task_features(task_elems);
    std::memcpy(task_features.data(), task_hidden_t.data, task_elems * sizeof(float));

    // Build joint self-attention mask bias [1, 1, 1, num_queries + seq_len].
    const auto fusion_len =
        static_cast<std::size_t>(config_.num_queries) + static_cast<std::size_t>(seq_len);
    std::vector<float> task_attn_bias(fusion_len, 0.0F);
    for (std::int32_t t = encoded_task.attention_length; t < seq_len; ++t) {
        task_attn_bias[static_cast<std::size_t>(config_.num_queries) +
                       static_cast<std::size_t>(t)] = kMaskedAttnBias;
    }

    // 2. Encode class labels in chunks of <= max_text_batch -> class_features [1, C, cls_dim].
    std::vector<float> class_features(static_cast<std::size_t>(num_classes) *
                                      static_cast<std::size_t>(config_.class_embed_dim));
    for (std::int32_t offset = 0; offset < num_classes; offset += config_.max_text_batch) {
        const std::int32_t chunk = std::min(config_.max_text_batch, num_classes - offset);
        std::vector<std::int32_t> batch_ids(static_cast<std::size_t>(chunk) *
                                            static_cast<std::size_t>(seq_len));
        std::vector<std::int32_t> batch_eos(static_cast<std::size_t>(chunk));
        for (std::int32_t i = 0; i < chunk; ++i) {
            const auto enc = tokenizer_->encode(classes[static_cast<std::size_t>(offset + i)]);
            std::copy(enc.input_ids.begin(), enc.input_ids.end(),
                      batch_ids.begin() +
                          static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) *
                                                      static_cast<std::size_t>(seq_len)));
            batch_eos[static_cast<std::size_t>(i)] = i * seq_len + enc.eos_index;
        }
        Tensor ids_t{batch_ids.data(), {chunk, seq_len}, DType::kInt32};
        Tensor eos_t{batch_eos.data(), {chunk}, DType::kInt32};
        auto cls_out = text_encoder_->forward({{"input_ids", ids_t}, {"eos_flat_indices", eos_t}});
        const Tensor& cls_emb_t = require_f32_output(cls_out, "class_embeddings");
        if (cls_emb_t.shape.size() != 2 || cls_emb_t.shape[0] != chunk ||
            cls_emb_t.shape[1] != config_.class_embed_dim) {
            throw std::runtime_error(
                "omdet_turbo text_encoder returned unexpected class_embeddings shape");
        }
        const std::size_t copy_elems =
            static_cast<std::size_t>(chunk) * static_cast<std::size_t>(config_.class_embed_dim);
        std::memcpy(class_features.data() + static_cast<std::size_t>(offset) *
                                                static_cast<std::size_t>(config_.class_embed_dim),
                    cls_emb_t.data, copy_elems * sizeof(float));
    }

    // 3. Preprocess image and run detector engine.
    auto pixel_values = preprocess_image(
        static_cast<const float*>(image.data), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), config_.preprocess);

    Tensor pixels_t{pixel_values.data(),
                    {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w},
                    DType::kFloat32};
    Tensor class_t{
        class_features.data(), {1, num_classes, config_.class_embed_dim}, DType::kFloat32};
    Tensor task_t{task_features.data(), {1, seq_len, config_.text_hidden_size}, DType::kFloat32};
    Tensor bias_t{
        task_attn_bias.data(), {1, 1, 1, static_cast<std::int64_t>(fusion_len)}, DType::kFloat32};

    auto det_out = detector_->forward({{"pixel_values", pixels_t},
                                       {"class_features", class_t},
                                       {"task_features", task_t},
                                       {"task_attn_bias", bias_t}});

    const Tensor& logits_t = require_f32_output(det_out, "decoder_class_logits");
    const Tensor& coords_t = require_f32_output(det_out, "decoder_coord_logits");
    if (logits_t.shape.size() != 3 || logits_t.shape[0] != 1 ||
        logits_t.shape[1] != config_.num_queries || logits_t.shape[2] != num_classes ||
        coords_t.shape.size() != 3 || coords_t.shape[0] != 1 ||
        coords_t.shape[1] != config_.num_queries || coords_t.shape[2] != 4) {
        throw std::runtime_error("omdet_turbo detector returned unexpected output shapes");
    }

    internal::GroundedBoxesResult result;
    result.boxes = postprocess_detections(
        static_cast<const float*>(logits_t.data), static_cast<const float*>(coords_t.data),
        config_.num_queries, classes, static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), score_threshold, nms_threshold, max_num_det);
    result.parse_complete = true;
    return result;
}

} // namespace trtmc::omdet_turbo

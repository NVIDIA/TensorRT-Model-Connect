/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/owlvit/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <utility>
#include <vector>

namespace trtmc {

namespace {

const internal::ConfigField kFields[] = {
    {"score_threshold", internal::ConfigKind::F64, std::nullopt,
     "Minimum score for a patch to be reported; the family default is used when unset"},
};

float sigmoid(float value) {
    return 1.0F / (1.0F + std::exp(-value));
}

double threshold_from(internal::ConfigView supplied, std::string_view name, double fallback) {
    const auto value = internal::config_get<double>(supplied, kFields, name);
    if (!value.has_value())
        return fallback;
    if (!std::isfinite(*value) || *value < 0.0 || *value > 1.0)
        throw internal::ConfigError("owlvit score_threshold must lie in [0, 1]");
    return *value;
}

const Tensor& require_output(const TensorMap& outputs, const char* name) {
    const auto found = outputs.find(name);
    if (found == outputs.end())
        throw std::runtime_error(std::string("owlvit engine did not return ") + name);
    if (found->second.data == nullptr || found->second.dtype != DType::kFloat32 ||
        found->second.numel() <= 0)
        throw std::runtime_error(std::string("owlvit engine returned an unusable ") + name);
    return found->second;
}

const float* require_matrix(const TensorMap& outputs, const char* name, std::int64_t rows,
                            std::int64_t columns) {
    const Tensor& tensor = require_output(outputs, name);
    if (tensor.shape.size() != 2 || tensor.shape[0] != rows || tensor.shape[1] != columns)
        throw std::runtime_error(std::string("owlvit output has unexpected shape: ") + name);
    return static_cast<const float*>(tensor.data);
}

std::string_view trim(std::string_view value) {
    bool blank = true;
    for (std::size_t i = 0; i < value.size();) {
        UChar32 cp;
        U8_NEXT(value.data(), i, value.size(), cp);
        if (!u_isUWhiteSpace(cp)) {
            blank = false;
            break;
        }
    }
    if (blank)
        return {};
    const auto first = value.find_first_not_of(" \t\n\r");
    if (first == std::string_view::npos)
        return {};
    const auto last = value.find_last_not_of(" \t\n\r");
    return value.substr(first, last - first + 1);
}

} // namespace

std::vector<std::string> split_owlvit_phrases(std::string_view text) {
    if (text.size() > kOwlViTMaxPromptBytes)
        throw std::invalid_argument("owlvit prompt exceeds the 65536-byte preprocessing limit");
    std::vector<std::string> phrases;
    std::size_t start = 0;
    while (start <= text.size()) {
        const auto stop = text.find('.', start);
        auto phrase = trim(text.substr(
            start, stop == std::string_view::npos ? std::string_view::npos : stop - start));
        if (!phrase.empty()) {
            if (phrases.size() == kOwlViTMaxPhrases)
                throw std::invalid_argument("owlvit prompt exceeds the 64-phrase limit");
            phrases.emplace_back(phrase);
        }
        if (stop == std::string_view::npos)
            break;
        start = stop + 1;
    }
    return phrases;
}

OwlViTPipeline::OwlViTPipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                               std::shared_ptr<ITokenizer> tokenizer, OwlViTRuntimeConfig config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!vision_ || !text_)
        throw std::runtime_error("OwlViTPipeline: missing engine");
    if (!tokenizer_)
        throw std::runtime_error("OwlViTPipeline: missing tokenizer");
    if (config_.num_patches != config_.grid * config_.grid)
        throw std::runtime_error("OwlViTPipeline: patch count is not the square of the grid");
}

std::vector<internal::TaskInstance> OwlViTPipeline::task_bindings() {
    std::vector<internal::TaskInstance> bindings;
    bindings.push_back(internal::bind<internal::IImageTextToBoxes>(*this, kFields));
    return bindings;
}

std::vector<float> OwlViTPipeline::embed_query(const std::string& phrase) {
    auto ids = tokenizer_->encode(phrase);
    if (ids.empty())
        throw std::runtime_error("owlvit tokenizer returned no tokens");

    // Preserve EOS through truncation, then select the reference first-argmax row.
    const auto end_id = ids.back();
    const auto limit = static_cast<std::size_t>(config_.max_text_len);
    if (ids.size() > limit) {
        ids.resize(limit);
        ids.back() = end_id;
    }
    ids.resize(limit, static_cast<std::int32_t>(config_.pad_token_id));
    const auto eos_index =
        static_cast<std::int32_t>(std::max_element(ids.begin(), ids.end()) - ids.begin());

    Tensor input_ids{ids.data(), {config_.max_text_len}, DType::kInt32};
    std::int32_t index = eos_index;
    Tensor eos{&index, {1}, DType::kInt32};
    auto outputs = text_->forward({{"input_ids", input_ids}, {"eos_index", eos}});
    const float* values = require_matrix(outputs, "query_embeds", 1, config_.query_dim);
    return std::vector<float>(values, values + config_.query_dim);
}

internal::GroundedBoxesResult OwlViTPipeline::run(const internal::ImageTextToBoxesRequest& request,
                                                  internal::ConfigView config) {
    const double threshold = threshold_from(config, "score_threshold", config_.score_threshold);

    const internal::ImageView& image = request.image;
    validate_owlvit_source_image_size(image.height, image.width);
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float)) {
        throw std::invalid_argument("owlvit requires contiguous float32 RGB input");
    }
    if (request.text.empty())
        throw std::invalid_argument("owlvit requires a text prompt");

    const auto phrases = split_owlvit_phrases(request.text);
    if (phrases.empty())
        throw std::invalid_argument("owlvit prompt contains no phrases");

    auto pixel_values = preprocess_owlvit_image(
        static_cast<const float*>(image.data), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), config_.preprocess);
    Tensor pixels{pixel_values.data(),
                  {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w},
                  DType::kFloat32};
    auto outputs = vision_->forward({{"pixel_values", pixels}});

    const std::int32_t patches = config_.num_patches;
    const float* boxes = require_matrix(outputs, "pred_boxes", patches, 4);
    const float* embeds = require_matrix(outputs, "class_embeds", patches, config_.query_dim);
    const float* shift = require_matrix(outputs, "logit_shift", patches, 1);
    const float* scale = require_matrix(outputs, "logit_scale", patches, 1);

    std::vector<std::vector<float>> queries;
    queries.reserve(phrases.size());
    for (const auto& phrase : phrases)
        queries.push_back(embed_query(phrase));

    // OWL-ViT directly stretches the image; undo each axis separately.
    const float source_width = static_cast<float>(image.width);
    const float source_height = static_cast<float>(image.height);

    internal::GroundedBoxesResult result;
    for (std::int32_t patch = 0; patch < patches; ++patch) {
        const float* row = embeds + static_cast<std::size_t>(patch) * config_.query_dim;
        float best = -std::numeric_limits<float>::infinity();
        std::size_t label = 0;
        for (std::size_t q = 0; q < queries.size(); ++q) {
            float dot = 0.0F;
            for (std::int32_t d = 0; d < config_.query_dim; ++d)
                dot += row[d] * queries[q][static_cast<std::size_t>(d)];
            const float logit = (dot + shift[patch]) * scale[patch];
            if (logit > best) {
                best = logit;
                label = q;
            }
        }
        const float score = sigmoid(best);
        if (score <= threshold)
            continue;

        const float* box = boxes + static_cast<std::size_t>(patch) * 4;
        internal::GroundedBox grounded;
        grounded.box.x_min = (box[0] - box[2] * 0.5F) * source_width;
        grounded.box.y_min = (box[1] - box[3] * 0.5F) * source_height;
        grounded.box.x_max = (box[0] + box[2] * 0.5F) * source_width;
        grounded.box.y_max = (box[1] + box[3] * 0.5F) * source_height;
        grounded.label = phrases[label];
        grounded.confidence = score;
        result.boxes.push_back(std::move(grounded));
    }
    std::sort(result.boxes.begin(), result.boxes.end(),
              [](const internal::GroundedBox& left, const internal::GroundedBox& right) {
                  return left.confidence.value_or(0.0F) > right.confidence.value_or(0.0F);
              });
    return result;
}

} // namespace trtmc

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::cohere_compass {
namespace {

constexpr std::string_view kImage = "<|VISION_START|><|IMAGE_PAD|><|VISION_END|>";
constexpr std::string_view kTurn = "<|START_OF_TURN_TOKEN|>";
constexpr std::string_view kClose = "<|END_OF_TURN_TOKEN|>";

Span<const internal::ConfigField> fields() {
    static const std::vector<internal::ConfigField> options{
        {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
         "Maximum generated tokens including EOS."},
        {"temperature", internal::ConfigKind::F64, internal::ConfigValue{0.0},
         "Greedy decoding uses temperature 0."},
    };
    return {options.data(), options.size()};
}

std::pair<std::string, internal::ImageView>
format_request(const internal::ImagesTextToTextRequest& request) {
    if (request.messages.size() != 1 || request.messages[0].role != internal::MessageRole::User ||
        !request.tools.empty())
        throw std::invalid_argument("Cohere Compass expects one user message without tools");
    const internal::ImageView* image = nullptr;
    std::string prompt(kTurn);
    prompt += "<|USER_TOKEN|>";
    for (const auto& part : request.messages[0].parts) {
        if (const auto* candidate = std::get_if<internal::ImageView>(&part)) {
            if (image)
                throw std::invalid_argument("Cohere Compass accepts one image per request");
            image = candidate;
            prompt += kImage;
        } else if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            constexpr std::size_t kMaxTextBytes = 65536;
            if (text->text.size() > kMaxTextBytes ||
                prompt.size() + text->text.size() > kMaxTextBytes ||
                text->text.find("<|") != std::string_view::npos ||
                text->text.find("<BOS_TOKEN>") != std::string_view::npos)
                throw std::invalid_argument("invalid Cohere Compass user text");
            prompt += text->text;
        } else {
            throw std::invalid_argument("Cohere Compass accepts image and text parts");
        }
    }
    if (!image)
        throw std::invalid_argument("Cohere Compass requires an image");
    prompt += kClose;
    prompt += kTurn;
    prompt += "<|CHATBOT_TOKEN|>";
    return {std::move(prompt), *image};
}

const float* checked_output(const TensorMap& tensors, const std::string& name,
                            const std::vector<std::int64_t>& shape) {
    const auto& tensor = tensors.at(name);
    if (tensor.dtype != DType::kFloat32 || !tensor.data || tensor.shape != shape)
        throw std::runtime_error("unexpected Cohere Compass engine output " + name);
    const auto* start = static_cast<const float*>(tensor.data);
    if (!std::all_of(start, start + tensor.numel(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("nonfinite Cohere Compass engine output " + name);
    return start;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<Tokenizer> tokenizer, RuntimeConfig config)
    : vision_(std::move(vision)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields())};
}

std::vector<std::vector<float>> Pipeline::encode_image(VisionInput& image) {
    const auto count = image.grid_h * image.grid_w;
    const auto width = 3 * config_.vision.temporal * config_.vision.patch * config_.vision.patch;
    const auto dim = config_.vision.head_dim;
    const auto outputs = vision_->forward({
        {"patches", {image.patches.data(), {count, width}, DType::kFloat32}},
        {"position_indices", {image.position_indices.data(), {count, 4}, DType::kInt32}},
        {"position_factors", {image.position_factors.data(), {count, 4}, DType::kFloat32}},
        {"vision_cos", {image.cosines.data(), {count, dim}, DType::kFloat32}},
        {"vision_sin", {image.sines.data(), {count, dim}, DType::kFloat32}},
    });
    const auto merged = count / (config_.vision.merge * config_.vision.merge);
    std::vector<std::vector<float>> result;
    for (int i = 0; i <= config_.deepstack; ++i) {
        const auto name = i == 0 ? "features" : "deepstack_" + std::to_string(i - 1);
        const auto* data = checked_output(outputs, name, {merged, config_.width});
        result.emplace_back(data, data + std::size_t(merged) * config_.width);
    }
    return result;
}

std::int32_t Pipeline::decode(std::vector<std::int32_t>& ids,
                              const std::vector<Position>& positions, int image_row,
                              const std::vector<std::vector<float>>& features) {
    const auto length = static_cast<std::int32_t>(ids.size());
    auto last = length - 1;
    const auto image_count = static_cast<int>(features.at(0).size() / config_.width);
    const auto data_size = std::size_t(length) * config_.width;
    const auto offset = std::size_t(image_row) * config_.width;
    std::vector<std::vector<float>> aligned;
    aligned.reserve(features.size());
    for (const auto& feature : features) {
        auto& data = aligned.emplace_back(data_size);
        std::copy(feature.begin(), feature.end(), data.data() + offset);
    }
    std::vector<std::int32_t> mask(length);
    std::fill_n(mask.data() + image_row, image_count, 1);
    std::vector<float> cosines, sines;
    text_rope(positions, config_.axes, config_.theta, cosines, sines);

    TensorMap inputs{
        {"token_ids", {ids.data(), {length}, DType::kInt32}},
        {"last_token", {&last, {1}, DType::kInt32}},
        {"image_mask", {mask.data(), {length, 1}, DType::kInt32}},
        {"image_features", {aligned[0].data(), {length, config_.width}, DType::kFloat32}},
        {"text_cos", {cosines.data(), {length, config_.head_dim}, DType::kFloat32}},
        {"text_sin", {sines.data(), {length, config_.head_dim}, DType::kFloat32}},
    };
    for (int i = 0; i < config_.deepstack; ++i)
        inputs.emplace("deepstack_" + std::to_string(i),
                       Tensor{aligned[i + 1].data(), {length, config_.width}, DType::kFloat32});
    auto causal = config_.full_attention ? attention_mask(length, length) : std::vector<float>{};
    auto sliding = config_.sliding_attention ? attention_mask(length, config_.sliding_window)
                                             : std::vector<float>{};
    if (config_.full_attention)
        inputs.emplace("causal_mask", Tensor{causal.data(), {1, length, length}, DType::kFloat32});
    if (config_.sliding_attention)
        inputs.emplace("sliding_mask",
                       Tensor{sliding.data(), {1, length, length}, DType::kFloat32});
    const auto outputs = decoder_->forward(inputs);
    const auto* logits = checked_output(outputs, "logits", {1, config_.vocab});
    return static_cast<std::int32_t>(
        std::max_element(logits, logits + tokenizer_->vocabulary_size()) - logits);
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView config) {
    internal::validate_config(fields(), config);
    const auto temperature = internal::config_get<double>(config, fields(), "temperature").value();
    const auto limits = internal::config_get<std::int64_t>(config, fields(), "max_new_tokens");
    if ((limits && (*limits < 1 || *limits >= config_.max_tokens)) || temperature != 0)
        throw std::invalid_argument("invalid Cohere Compass greedy generation options");
    const std::lock_guard lock(mutex_);
    const auto [chat, image] = format_request(request);
    const auto started = std::chrono::steady_clock::now();
    auto prepared = prepare_image(image, config_.vision);
    const int h = prepared.grid_h / config_.vision.merge,
              w = prepared.grid_w / config_.vision.merge;
    const int count = h * w;
    auto ids = tokenizer_->encode(chat, config_.max_tokens);
    const auto placeholder = std::find(ids.begin(), ids.end(), config_.image_id);
    if (placeholder == ids.end() ||
        std::find(placeholder + 1, ids.end(), config_.image_id) != ids.end())
        throw std::invalid_argument("expected a single image marker from the chat template");
    const int prefix = static_cast<int>(placeholder - ids.begin());
    const int suffix = static_cast<int>(ids.size()) - prefix - 1;
    const int available = config_.max_tokens - prefix - suffix - count;
    const auto budget = limits.value_or(std::min(128, available));
    if (budget < 1 || budget > available)
        throw std::invalid_argument("image, prompt and output budget exceed the bundle capacity");
    ids.insert(placeholder, count - 1, config_.image_id);
    auto positions = text_positions(prefix, h, w, suffix);
    const auto features = encode_image(prepared);
    auto next = decode(ids, positions, prefix, features);
    const auto prefilled = std::chrono::steady_clock::now();
    std::vector<std::int32_t> output{next};
    while (next != config_.eos && output.size() < static_cast<std::size_t>(budget)) {
        ids.push_back(next);
        const int position = positions.back()[0] + 1;
        positions.push_back({position, position, position});
        next = decode(ids, positions, prefix, features);
        output.push_back(next);
    }
    const auto finished = std::chrono::steady_clock::now();
    using Milliseconds = std::chrono::duration<double, std::milli>;
    auto text = tokenizer_->decode(output);
    return {std::move(text), std::move(output), Milliseconds(prefilled - started).count(),
            Milliseconds(finished - prefilled).count()};
}

} // namespace trtmc::cohere_compass

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/got_ocr2/runtime/pipeline.h"

#include "families/got_ocr2/runtime/submission.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace trtmc::got_ocr2 {
namespace {

Span<const internal::ConfigField> fields() {
    static const std::vector<internal::ConfigField> result{
        {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
         "Maximum generated tokens including EOS; default from the checkpoint bundle."},
        {"temperature", internal::ConfigKind::F64, internal::ConfigValue{0.0},
         "Only deterministic greedy generation (0) is supported."},
    };
    return {result.data(), result.size()};
}

internal::ImageView request_image(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("GOT-OCR 2.0 requires exactly one user message without tools");
    const internal::ImageView* image = nullptr;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* candidate = std::get_if<internal::ImageView>(&part)) {
            if (image)
                throw std::invalid_argument("GOT-OCR 2.0 supports exactly one image");
            image = candidate;
        } else if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            if (!text->text.empty())
                throw std::invalid_argument("GOT-OCR 2.0 accepts image-only OCR with empty text");
        } else {
            throw std::invalid_argument("GOT-OCR 2.0 does not accept reasoning or tool input");
        }
    }
    if (!image)
        throw std::invalid_argument("GOT-OCR 2.0 requires an image");
    return *image;
}

std::vector<float> output(const TensorMap& outputs, const char* name,
                          const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || (!found->second.data && found->second.numel()))
        throw std::runtime_error(std::string("GOT-OCR 2.0 engine output violates its contract: ") +
                                 name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("GOT-OCR 2.0 engine output contains nonfinite values");
    return result;
}

double milliseconds(std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
                   std::vector<float> embedding, Tokenizer tokenizer, RuntimeConfig config)
    : vision_(std::move(vision)), decoder_(std::move(decoder)), embedding_(std::move(embedding)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (embedding_.size() != static_cast<std::size_t>(kHiddenSize) * kVocabularySize)
        throw std::invalid_argument("GOT-OCR 2.0 embedding shape is invalid");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields())};
}

std::vector<float> Pipeline::embed(std::int32_t id) const {
    if (id < 0 || id >= kVocabularySize)
        throw std::invalid_argument("GOT-OCR 2.0 input token is outside the vocabulary");
    const auto begin = embedding_.begin() + static_cast<std::size_t>(id) * kHiddenSize;
    return {begin, begin + kHiddenSize};
}

std::vector<float> Pipeline::prompt(const internal::ImageView& image) {
    auto pixels = preprocess(image, config_.image);
    const auto vision = submit(
        vision_,
        TensorMap{
            {"pixel_values", {pixels.data(), {1, 3, kImageSize, kImageSize}, DType::kFloat32}},
        });
    const auto features = output(vision, "image_features", {kImageTokens, kHiddenSize});
    std::vector<float> embeddings;
    embeddings.reserve(static_cast<std::size_t>(config_.prompt_length()) * kHiddenSize);
    const auto append_tokens = [&](const std::vector<std::int32_t>& ids) {
        for (const auto id : ids) {
            const auto begin = embedding_.begin() + static_cast<std::size_t>(id) * kHiddenSize;
            embeddings.insert(embeddings.end(), begin, begin + kHiddenSize);
        }
    };
    append_tokens(config_.prompt_prefix_ids);
    embeddings.insert(embeddings.end(), features.begin(), features.end());
    append_tokens(config_.prompt_suffix_ids);
    return embeddings;
}

std::vector<float> Pipeline::decode(const std::vector<float>& embedding, State& state) {
    if (embedding.empty() || embedding.size() % static_cast<std::size_t>(kHiddenSize))
        throw std::invalid_argument("GOT-OCR 2.0 decoder embedding shape is invalid");
    const auto length = static_cast<std::int32_t>(embedding.size() / kHiddenSize);
    if (state.length < 0 || length > config_.max_sequence_length - state.length)
        throw std::invalid_argument(
            "GOT-OCR 2.0 decoder input exceeds the bundle sequence capacity");
    std::vector<std::int32_t> positions(static_cast<std::size_t>(length));
    std::iota(positions.begin(), positions.end(), state.length);
    const auto total = state.length + length;
    std::vector<float> mask(static_cast<std::size_t>(length) * total, 0.0F);
    for (std::int32_t row = 0; row < length; ++row)
        std::fill(mask.begin() + static_cast<std::size_t>(row) * total + state.length + row + 1,
                  mask.begin() + static_cast<std::size_t>(row + 1) * total, -1.0e30F);
    float empty = 0;
    const std::vector<std::int64_t> cache_shape{kLayers, kHeads, state.length, kHeadSize};
    const auto outputs = submit(
        decoder_,
        TensorMap{
            {"inputs_embeds",
             {const_cast<float*>(embedding.data()), {length, kHiddenSize}, DType::kFloat32}},
            {"position_ids", {positions.data(), {length}, DType::kInt32}},
            {"attention_mask", {mask.data(), {length, total}, DType::kFloat32}},
            {"past_key",
             {state.key.empty() ? &empty : state.key.data(), cache_shape, DType::kFloat32}},
            {"past_value",
             {state.value.empty() ? &empty : state.value.data(), cache_shape, DType::kFloat32}},
        });
    auto logits = output(outputs, "logits", {1, kVocabularySize});
    const std::vector<std::int64_t> present_shape{kLayers, kHeads, total, kHeadSize};
    auto key = output(outputs, "present_key", present_shape);
    auto value = output(outputs, "present_value", present_shape);
    state = {std::move(key), std::move(value), total};
    return logits;
}

bool Pipeline::is_eos(std::int32_t id) const {
    return std::find(config_.eos_token_ids.begin(), config_.eos_token_ids.end(), id) !=
           config_.eos_token_ids.end();
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView supplied) {
    internal::validate_config(fields(), supplied);
    const auto maximum = internal::config_get<std::int64_t>(supplied, fields(), "max_new_tokens")
                             .value_or(config_.max_new_tokens);
    const auto temperature =
        internal::config_get<double>(supplied, fields(), "temperature").value();
    if (maximum <= 0 || maximum > config_.max_sequence_length - config_.prompt_length() ||
        !std::isfinite(temperature) || temperature != 0)
        throw std::invalid_argument("GOT-OCR 2.0 requires a positive token budget that fits the "
                                    "remaining context and greedy temperature 0");
    const auto image = request_image(request);
    const std::lock_guard lock(run_mutex_);
    if (!vision_ || !decoder_)
        throw std::runtime_error(
            "GOT-OCR 2.0 requires reloading the model after a failed submission");
    const auto started = std::chrono::steady_clock::now();
    auto prepared = prompt(image);
    State state;
    auto logits = decode(prepared, state);
    const auto prefilled = std::chrono::steady_clock::now();
    std::vector<std::int32_t> tokens;
    for (std::int64_t index = 0; index < maximum; ++index) {
        const auto token = static_cast<std::int32_t>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
        tokens.push_back(token);
        if (is_eos(token) || index + 1 == maximum)
            break;
        logits = decode(embed(token), state);
    }
    const auto finished = std::chrono::steady_clock::now();
    return {tokenizer_.decode(tokens), tokens, milliseconds(started, prefilled),
            milliseconds(prefilled, finished)};
}

} // namespace trtmc::got_ocr2

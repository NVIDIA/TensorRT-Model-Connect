/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl/runtime/pipeline.h"

#include "families/deepseek_vl/runtime/geometry.h"
#include "families/deepseek_vl/runtime/image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace trtmc::deepseek_vl {
namespace {

using Shape = std::vector<std::int64_t>;

Span<const internal::ConfigField> fields() {
    static const std::vector<internal::ConfigField> values{
        {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
         "Maximum generated tokens including EOS."},
        {"temperature", internal::ConfigKind::F64, internal::ConfigValue{0.0},
         "Greedy generation requires temperature 0."},
    };
    return {values.data(), values.size()};
}

struct Input {
    internal::ImageView image;
    std::string_view question;
};

Input parse_request(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("DeepSeek-VL requires one user message without tools");
    const auto& parts = request.messages[0].parts;
    if (parts.empty() || parts.size() > 2 || !std::holds_alternative<internal::ImageView>(parts[0]))
        throw std::invalid_argument("DeepSeek-VL requires one image followed by optional text");
    Input input{std::get<internal::ImageView>(parts[0]), {}};
    if (parts.size() == 2) {
        const auto* text = std::get_if<internal::TextPartView>(&parts[1]);
        if (!text)
            throw std::invalid_argument("DeepSeek-VL accepts only text after the image");
        input.question = text->text;
    }
    return input;
}

void check_tensor(const ITrtModule& engine, const char* name, DType dtype, const Shape& shape,
                  bool input) {
    const auto actual = engine.tensor_shape(name);
    if (!(input ? engine.has_input(name) : engine.has_output(name)) ||
        engine.tensor_dtype(name) != dtype || actual.size() != shape.size() ||
        !std::equal(shape.begin(), shape.end(), actual.begin(), [](auto expected, auto dimension) {
            return expected == -1 || expected == dimension;
        }))
        throw std::runtime_error(std::string("DeepSeek-VL engine has invalid tensor ") + name);
}

void check_profile(const ITrtModule& engine, const char* name, const Shape& minimum,
                   const Shape& maximum) {
    if (engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != minimum ||
        engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != maximum)
        throw std::runtime_error(std::string("DeepSeek-VL engine has invalid profile for ") + name);
}

std::vector<float> read_output(const TensorMap& outputs, const char* name, const Shape& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || !found->second.data)
        throw std::runtime_error(
            std::string("DeepSeek-VL engine output has invalid shape or dtype: ") + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("DeepSeek-VL engine output is nonfinite: ") + name);
    return result;
}

float fp16(const char* data) {
    const auto low = static_cast<unsigned char>(data[0]);
    const auto high = static_cast<unsigned char>(data[1]);
    const auto bits = static_cast<std::uint32_t>(low) | (static_cast<std::uint32_t>(high) << 8U);
    const auto sign = (bits & 0x8000U) << 16U;
    const auto exponent = (bits >> 10U) & 31U;
    const auto mantissa = bits & 1023U;
    if (exponent == 0)
        return std::ldexp(static_cast<float>(mantissa), -24) * (sign ? -1.0F : 1.0F);
    if (exponent == 31)
        throw std::runtime_error("DeepSeek-VL embedding contains nonfinite FP16 values");
    const auto fp32_bits = sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
    float value;
    static_assert(sizeof(value) == sizeof(fp32_bits));
    std::memcpy(&value, &fp32_bits, sizeof(value));
    return value;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
                   std::vector<char> embedding, Tokenizer tokenizer, std::int32_t capacity,
                   std::int32_t default_output_tokens)
    : vision_(std::move(vision)), decoder_(std::move(decoder)), embedding_(std::move(embedding)),
      tokenizer_(std::move(tokenizer)), capacity_(capacity),
      default_output_tokens_(default_output_tokens) {
    if (!vision_ || !decoder_ || !vision_->ok() || !decoder_->ok() ||
        embedding_.size() != static_cast<std::size_t>(kVocabulary) * kWidth * 2 ||
        capacity_ <= kImageTokens || capacity_ > kMaximumContext || default_output_tokens_ <= 0 ||
        default_output_tokens_ > capacity_ - kImageTokens)
        throw std::invalid_argument("DeepSeek-VL has invalid runtime configuration");

    check_tensor(*vision_, "pixel_values", DType::kFloat32, {1, 3, kImageSize, kImageSize}, true);
    check_tensor(*vision_, "image_features", DType::kFloat32, {kImageTokens, kWidth}, false);
    check_tensor(*decoder_, "inputs_embeds", DType::kFloat32, {-1, kWidth}, true);
    check_tensor(*decoder_, "position_ids", DType::kInt32, {-1}, true);
    check_tensor(*decoder_, "attention_mask", DType::kFloat32, {-1, -1}, true);
    check_tensor(*decoder_, "logits", DType::kFloat32, {1, kVocabulary}, false);
    const Shape cache_shape{kLayers, kKvHeads, -1, kHeadDim};
    const Shape cache_min{kLayers, kKvHeads, 0, kHeadDim};
    const Shape cache_max{kLayers, kKvHeads, capacity_ - 1, kHeadDim};
    if (decoder_->optimization_profile_count() != 1)
        throw std::runtime_error("DeepSeek-VL requires one decoder optimization profile");
    check_profile(*decoder_, "inputs_embeds", {1, kWidth}, {capacity_, kWidth});
    check_profile(*decoder_, "position_ids", {1}, {capacity_});
    check_profile(*decoder_, "attention_mask", {1, 1}, {capacity_, 2 * capacity_ - 1});
    for (const auto* name : {"past_key", "past_value"}) {
        check_tensor(*decoder_, name, DType::kFloat32, cache_shape, true);
        check_profile(*decoder_, name, cache_min, cache_max);
    }
    for (const auto* name : {"present_key", "present_value"})
        check_tensor(*decoder_, name, DType::kFloat32, cache_shape, false);
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields())};
}

void Pipeline::embed(std::int32_t id, Span<float> row) const {
    if (id < 0 || id >= kVocabulary || row.size() != kWidth)
        throw std::invalid_argument("DeepSeek-VL token embedding is out of range");
    const auto* source = embedding_.data() + static_cast<std::size_t>(id) * kWidth * 2;
    for (std::size_t column = 0; column < row.size(); ++column)
        row[column] = fp16(source + column * 2);
}

std::vector<float> Pipeline::decode(Span<const float> embeddings, State& state) {
    const auto length = static_cast<std::int32_t>(embeddings.size() / kWidth);
    const auto total = state.length + length;
    if (length <= 0 || embeddings.size() % kWidth != 0 || total > capacity_)
        throw std::invalid_argument("DeepSeek-VL decoder input exceeds its profile");

    std::vector<std::int32_t> positions(length);
    std::iota(positions.begin(), positions.end(), state.length);
    std::vector<float> mask(static_cast<std::size_t>(length) * total);
    for (std::int32_t row = 0; row < length; ++row) {
        const auto start = mask.begin() + static_cast<std::size_t>(row) * total;
        std::fill(start + state.length + row + 1, start + total, -1.0e30F);
    }
    float empty = 0;
    const Shape past{kLayers, kKvHeads, state.length, kHeadDim};
    const Shape present{kLayers, kKvHeads, total, kHeadDim};
    const auto outputs = decoder_->forward({
        {"inputs_embeds",
         {const_cast<float*>(embeddings.data()), {length, kWidth}, DType::kFloat32}},
        {"position_ids", {positions.data(), {length}, DType::kInt32}},
        {"attention_mask", {mask.data(), {length, total}, DType::kFloat32}},
        {"past_key", {state.keys.empty() ? &empty : state.keys.data(), past, DType::kFloat32}},
        {"past_value",
         {state.values.empty() ? &empty : state.values.data(), past, DType::kFloat32}},
    });
    auto logits = read_output(outputs, "logits", {1, kVocabulary});
    state = {read_output(outputs, "present_key", present),
             read_output(outputs, "present_value", present), total};
    return logits;
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView config) {
    internal::validate_config(fields(), config);
    const auto requested = internal::config_get<std::int64_t>(config, fields(), "max_new_tokens");
    const auto temperature = internal::config_get<double>(config, fields(), "temperature").value();
    const auto maximum = requested.value_or(default_output_tokens_);
    if (maximum <= 0 || maximum > capacity_ - kImageTokens || temperature != 0.0)
        throw std::invalid_argument(
            "DeepSeek-VL requires a positive token budget and temperature 0");
    const auto input = parse_request(request);
    const auto prompt = tokenizer_.prompt(input.question, capacity_ - maximum);
    auto pixels = preprocess(input.image);

    std::lock_guard lock(mutex_);
    const auto started = std::chrono::steady_clock::now();
    auto features = read_output(
        vision_->forward(
            {{"pixel_values", {pixels.data(), {1, 3, kImageSize, kImageSize}, DType::kFloat32}}}),
        "image_features", {kImageTokens, kWidth});
    std::vector<float> embeddings(prompt.size() * kWidth);
    std::size_t patch = 0;
    for (std::size_t index = 0; index < prompt.size(); ++index) {
        const Span<float> row{embeddings.data() + index * kWidth, kWidth};
        if (prompt[index] == kImageId) {
            std::copy_n(features.data() + patch * kWidth, kWidth, row.begin());
            ++patch;
        } else {
            embed(prompt[index], row);
        }
    }
    State state;
    auto logits = decode({embeddings.data(), embeddings.size()}, state);
    const auto prefilled = std::chrono::steady_clock::now();
    std::vector<std::int32_t> tokens;
    tokens.reserve(maximum);
    std::vector<float> next(kWidth);
    for (std::int64_t index = 0; index < maximum; ++index) {
        const auto token = static_cast<std::int32_t>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
        tokens.push_back(token);
        if (token == kEosId || index + 1 == maximum)
            break;
        embed(token, {next.data(), next.size()});
        logits = decode({next.data(), next.size()}, state);
    }
    const auto finished = std::chrono::steady_clock::now();
    using Milliseconds = std::chrono::duration<double, std::milli>;
    return {tokenizer_.decode(tokens), tokens, Milliseconds(prefilled - started).count(),
            Milliseconds(finished - prefilled).count()};
}

} // namespace trtmc::deepseek_vl

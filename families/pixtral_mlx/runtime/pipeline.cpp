/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pixtral_mlx/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace trtmc::pixtral_mlx {
namespace {
const std::array<internal::ConfigField, 1> fields{
    {{"max_new_tokens", internal::ConfigKind::I64, int64_t{128},
      "Greedy generation limit, 1 through 128"}}};
const Tensor& output(const TensorMap& values, const char* name, DType dtype, size_t count) {
    const auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != dtype ||
        found->second.numel() != count)
        throw std::runtime_error("pixtral_mlx invalid component output");
    return found->second;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> language,
                   std::unique_ptr<ITokenizer> tokenizer, RuntimeConfig config)
    : vision_(std::move(vision)), language_(std::move(language)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!vision_ || !language_ || !vision_->ok() || !language_->ok() || !tokenizer_ ||
        config_.height != 512 || config_.width != 512 || config_.image_tokens != 1024 ||
        config_.hidden_size != 5120 || config_.vocab_size != 131072 ||
        config_.max_sequence_length != 2048 || config_.normalization.size() != 3 ||
        config_.control_strings.empty())
        throw std::invalid_argument("pixtral_mlx requires its complete fixed inference profile");
    for (const auto& channel : config_.normalization) {
        if (channel.size() != 256)
            throw std::invalid_argument("pixtral_mlx invalid image normalization table");
        for (float value : channel)
            if (!std::isfinite(value))
                throw std::invalid_argument("pixtral_mlx nonfinite image normalization");
    }
    if (vision_->tensor_dtype("image_features") != DType::kFloat16 ||
        language_->tensor_dtype("logits") != DType::kFloat32)
        throw std::invalid_argument("pixtral_mlx engine precision does not match the profile");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, {fields.data(), fields.size()})};
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView options) {
    internal::validate_config({fields.data(), fields.size()}, options);
    int64_t limit = 128;
    for (const auto& option : options)
        if (option.name == "max_new_tokens")
            limit = internal::config_value_as<int64_t>(option.value);
    if (limit < 1 || limit > 128)
        throw internal::ConfigError("pixtral_mlx max_new_tokens must be 1 through 128");
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User ||
        request.messages[0].parts.size() != 2)
        throw std::invalid_argument(
            "pixtral_mlx accepts one user message with one image and one text part");
    const internal::ImageView* image = nullptr;
    bool has_text = false;
    std::string formatted = config_.prompt_prefix;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* value = std::get_if<internal::TextPartView>(&part)) {
            if (has_text || value->text.find_first_not_of(" \t\r\n") == std::string_view::npos)
                throw std::invalid_argument("pixtral_mlx requires one nonempty text part");
            has_text = true;
            for (unsigned char byte : value->text)
                if (byte > 127 || (byte < 32 && byte != '\t' && byte != '\n' && byte != '\r'))
                    throw std::invalid_argument("pixtral_mlx accepts printable ASCII questions");
            for (const auto& control : config_.control_strings)
                if (!control.empty() && value->text.find(control) != std::string_view::npos)
                    throw std::invalid_argument(
                        "pixtral_mlx questions cannot contain tokenizer control tokens");
            formatted += value->text;
        } else if (const auto* value = std::get_if<internal::ImageView>(&part)) {
            if (image)
                throw std::invalid_argument("pixtral_mlx accepts one image");
            image = value;
            for (int row = 0; row < 32; ++row) {
                for (int column = 0; column < 32; ++column)
                    formatted += "[IMG]";
                formatted += row < 31 ? "[IMG_BREAK]" : "[IMG_END]";
            }
        } else {
            throw std::invalid_argument("pixtral_mlx accepts image and text parts");
        }
    }
    constexpr size_t kValues = 512 * 512 * 3;
    const bool bytes =
        image && image->format == internal::ImageFormat::UInt8 && image->byte_size == kValues;
    const bool floats = image && image->format == internal::ImageFormat::Float32 &&
                        image->byte_size == kValues * sizeof(float);
    if (!image || !has_text || !(bytes || floats) || image->height != 512 || image->width != 512 ||
        image->channels != 3 || !image->data)
        throw std::invalid_argument(
            "pixtral_mlx requires contiguous 512x512 RGB pixels (UInt8, or Float32 in [0, 1])");
    // The normalization table is indexed by byte value; Float32 pixels in [0, 1]
    // are decoded bytes divided by 255, so rounding recovers the bytes.
    std::vector<uint8_t> converted;
    if (floats) {
        const auto* values = static_cast<const float*>(image->data);
        converted.resize(kValues);
        for (size_t index = 0; index < kValues; ++index) {
            const float value = values[index];
            if (!(value >= 0.0f && value <= 1.0f))
                throw std::invalid_argument("pixtral_mlx Float32 pixels must be in [0, 1]");
            converted[index] = static_cast<uint8_t>(std::lround(value * 255.0f));
        }
    }
    formatted += config_.prompt_suffix;
    auto ids = tokenizer_->encode(formatted);
    if (ids.size() < 1059 || ids.size() > 1920)
        throw std::invalid_argument(
            "pixtral_mlx formatted prompt must fit its 1920-token input profile");
    std::vector<int32_t> indices(ids.size(), -1);
    int32_t slot = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == 10)
            indices[i] = slot++;
    if (slot != 1024)
        throw std::invalid_argument("pixtral_mlx image token count is invalid");
    const auto* pixels = floats ? converted.data() : static_cast<const uint8_t*>(image->data);
    std::vector<float> normalized(3 * 512 * 512);
    for (size_t channel = 0; channel < 3; ++channel)
        for (size_t pixel = 0; pixel < 512 * 512; ++pixel)
            normalized[channel * 512 * 512 + pixel] =
                config_.normalization[channel][pixels[pixel * 3 + channel]];
    auto vision_values = vision_->forward(
        {{"pixel_values", {normalized.data(), {1, 3, 512, 512}, DType::kFloat32}}});
    const auto& vision_output =
        output(vision_values, "image_features", DType::kFloat16, 1024 * 5120);
    const auto* raw_features = static_cast<const uint16_t*>(vision_output.data);
    std::vector<uint16_t> features(raw_features, raw_features + 1024 * 5120);
    for (uint16_t value : features)
        if ((value & 0x7c00) == 0x7c00)
            throw std::runtime_error("pixtral_mlx nonfinite image features");
    std::vector<int32_t> generated;
    for (int64_t step = 0; step < limit; ++step) {
        const int64_t length = static_cast<int64_t>(ids.size());
        auto values = language_->forward(
            {{"input_ids", {ids.data(), {1, length}, DType::kInt32}},
             {"image_features", {features.data(), {1, 1024, 5120}, DType::kFloat16}},
             {"image_indices", {indices.data(), {1, length}, DType::kInt32}}});
        const auto& tensor = output(values, "logits", DType::kFloat32, 131072);
        const auto* logits = static_cast<const float*>(tensor.data);
        for (size_t i = 0; i < 131072; ++i)
            if (!std::isfinite(logits[i]))
                throw std::runtime_error("pixtral_mlx nonfinite language logits");
        const auto token = static_cast<int32_t>(std::max_element(logits, logits + 131072) - logits);
        generated.push_back(token);
        if (token == 2)
            break;
        ids.push_back(token);
        indices.push_back(-1);
    }
    auto visible = generated;
    if (!visible.empty() && visible.back() == 2)
        visible.pop_back();
    return {tokenizer_->decode(visible), std::move(generated)};
}
} // namespace trtmc::pixtral_mlx

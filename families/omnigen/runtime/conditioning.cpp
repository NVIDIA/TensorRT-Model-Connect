/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omnigen/runtime/conditioning.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::omnigen {
namespace {

constexpr std::string_view kPrefix =
    "<|user|>\nGenerate an image according to the following instructions\n";
constexpr std::string_view kSuffix = "<|end|>\n<|assistant|>\n<|diffusion|>";
constexpr std::string_view kPlaceholder = "<|image_1|>";

} // namespace

std::string image_instruction(std::string_view prompt) {
    if (prompt.empty() || prompt.size() > 2048)
        throw std::invalid_argument("OmniGen needs a nonempty instruction of at most 2048 bytes");
    const auto marker = prompt.find("<|image_");
    if (marker == std::string_view::npos)
        return std::string(kImageTag) + " " + std::string(prompt);
    const auto tag = prompt.find(kImageTag);
    if (tag == std::string_view::npos || marker != tag + 5 ||
        prompt.find("<|image_", marker + kPlaceholder.size()) != std::string_view::npos)
        throw std::invalid_argument(
            "OmniGen supports exactly one explicit <img><|image_1|></img> tag");
    return std::string(prompt);
}

Prompt tokenize(const Tokenizer& tokenizer, std::string_view instruction, int image_tokens) {
    const std::string text = std::string(kPrefix) + std::string(instruction) + std::string(kSuffix);
    const auto marker = text.find(kPlaceholder);
    if (marker == std::string::npos) {
        if (image_tokens != 0 || instruction.find("<|image_") != std::string_view::npos)
            throw std::invalid_argument("OmniGen instruction has an invalid image tag");
        auto ids = tokenizer.encode(text);
        if (ids.size() > kTextTokens)
            throw std::invalid_argument("OmniGen conditioning exceeds 256 text tokens");
        return {std::move(ids), -1};
    }
    if (image_tokens <= 0 || image_tokens > 4096)
        throw std::invalid_argument("OmniGen image token count out of bounds");
    auto head = tokenizer.encode(std::string_view(text).substr(0, marker));
    auto tail = tokenizer.encode(std::string_view(text).substr(marker + kPlaceholder.size()));
    if (head.size() + tail.size() - 1 > kTextTokens)
        throw std::invalid_argument("OmniGen conditioning exceeds 256 text tokens");
    const auto start = static_cast<int>(head.size());
    head.resize(head.size() + image_tokens, 0);
    head.insert(head.end(), tail.begin() + 1, tail.end()); // Only the first chunk keeps BOS.
    return {std::move(head), start};
}

Condition condition(Prompt prompt, int image_tokens) {
    if (image_tokens <= 0 || image_tokens > 4096)
        throw std::invalid_argument("OmniGen image token count out of bounds");
    const int prefix = image_tokens + kTextTokens;
    if (prompt.ids.size() > static_cast<std::size_t>(prefix) || prompt.image_start < -1 ||
        (prompt.image_start >= 0 &&
         static_cast<std::size_t>(prompt.image_start + image_tokens) > prompt.ids.size()))
        throw std::invalid_argument("OmniGen invalid prompt layout");
    const int padding = prefix - static_cast<int>(prompt.ids.size());
    const int image_begin = prompt.image_start < 0 ? -1 : padding + prompt.image_start;
    const int image_end = image_begin < 0 ? -1 : image_begin + image_tokens;
    const int sequence = prefix + 1 + image_tokens;
    Condition result;
    result.ids.assign(padding, 2);
    result.ids.insert(result.ids.end(), prompt.ids.begin(), prompt.ids.end());
    result.slots.assign(prefix, -1);
    for (int token = image_begin; token >= 0 && token < image_end; ++token)
        result.slots[token] = token - image_begin;
    result.mask.assign(static_cast<std::size_t>(sequence) * sequence, kMasked);
    for (int row = 0; row < sequence; ++row) {
        float* scores = result.mask.data() + static_cast<std::size_t>(row) * sequence;
        if (row < padding || row > prefix) {
            const int first = row < padding ? 0 : padding;
            std::fill(scores + first, scores + sequence, 0.0F);
        } else {
            const int past = row >= image_begin && row < image_end ? image_end : row + 1;
            std::fill(scores + padding, scores + past, 0.0F);
        }
    }
    return result;
}

std::pair<std::vector<float>, std::vector<float>> rotary(int padding, int length, int actual_max,
                                                         const RopeFactors& factors) {
    if (padding < 0 || padding >= length || length > 8449 || actual_max < length - padding ||
        actual_max > length)
        throw std::invalid_argument("OmniGen invalid rotary geometry");
    const auto& factor = factors[actual_max > 4096];
    const float scale = static_cast<float>(std::sqrt(1.0 + std::log(32.0) / std::log(4096.0)));
    std::vector<float> cosine(static_cast<std::size_t>(length) * kHeadDim);
    std::vector<float> sine(cosine.size());
    for (int dim = 0; dim < kHeadDim / 2; ++dim) {
        const float exponent = static_cast<float>(2 * dim) / kHeadDim;
        const float frequency = 1.0F / (factor[dim] * std::pow(10000.0F, exponent));
        for (int token = 0; token < length; ++token) {
            const float angle = static_cast<float>(std::max(0, token - padding)) * frequency;
            const auto offset = static_cast<std::size_t>(token) * kHeadDim + dim;
            cosine[offset] = cosine[offset + kHeadDim / 2] = std::cos(angle) * scale;
            sine[offset] = sine[offset + kHeadDim / 2] = std::sin(angle) * scale;
        }
    }
    return {std::move(cosine), std::move(sine)};
}

std::array<float, 256> time_embedding(float value) {
    std::array<float, 256> features;
    for (std::size_t i = 0; i < 128; ++i) {
        const float exponent = (-std::log(10000.0) * static_cast<double>(i)) / 128.0;
        const float angle = value * std::exp(exponent);
        features[i] = std::cos(angle);
        features[i + 128] = std::sin(angle);
    }
    return features;
}

} // namespace trtmc::omnigen

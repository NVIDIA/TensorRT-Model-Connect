/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/udop/runtime/request.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::udop {
namespace {

using nlohmann::json;

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum generated tokens, including the stop token."},
    {"ocr_words_json", internal::ConfigKind::String, std::nullopt,
     "Required JSON array of [word, [x0, y0, x1, y1]] entries in reading order. "
     "Coordinates are integers normalized to [0, 1000]."},
};

Box coordinate_box(const json& value) {
    if (!value.is_array() || value.size() != 4)
        throw std::invalid_argument("UDOP OCR entries need four box coordinates");
    Box box{};
    for (std::size_t index = 0; index < box.size(); ++index) {
        const auto& coordinate = value[index];
        if (!coordinate.is_number_unsigned() || coordinate.get<std::uint64_t>() > 1000)
            throw std::invalid_argument("UDOP OCR box coordinates must be integers in [0, 1000]");
        box[index] = coordinate.get<double>();
    }
    if (box[0] >= box[2] || box[1] >= box[3])
        throw std::invalid_argument("UDOP OCR entries need nonempty ordered boxes");
    return box;
}

void append_tokens(std::vector<LocatedToken>& tokens, const std::vector<std::int32_t>& ids,
                   const Box& box) {
    if (tokens.size() >= kTextCapacity || ids.size() >= kTextCapacity - tokens.size())
        throw std::invalid_argument("UDOP layout requires more than 512 tokens");
    for (auto id : ids)
        tokens.push_back({id, box});
}

} // namespace

Span<const internal::ConfigField> config_fields() noexcept {
    return {kFields, std::size(kFields)};
}

DocumentRequest read_document(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("UDOP needs one user message without tools");
    const internal::ImageView* image = nullptr;
    const internal::TextPartView* prompt = nullptr;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* view = std::get_if<internal::ImageView>(&part); view && !image) {
            image = view;
        } else if (const auto* text = std::get_if<internal::TextPartView>(&part); text && !prompt) {
            prompt = text;
        } else {
            throw std::invalid_argument("UDOP needs exactly one document image and one prompt");
        }
    }
    if (!image || !prompt || prompt->text.empty())
        throw std::invalid_argument("UDOP needs a document image and a nonempty prompt");
    return {image, prompt->text};
}

std::vector<LocatedToken> encode_document(const Tokenizer& tokenizer, std::string_view prompt,
                                          std::string_view ocr_json) {
    if (ocr_json.empty() || ocr_json.size() > (64U << 10) ||
        ocr_json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("UDOP needs OCR words JSON of at most 64 KiB");
    const auto ocr = json::parse(ocr_json);
    if (!ocr.is_array() || ocr.empty() || ocr.size() > kTextCapacity)
        throw std::invalid_argument("UDOP requires an array of 1 to 512 OCR words");

    std::vector<LocatedToken> tokens;
    const auto question = tokenizer.encode(prompt);
    if (question.empty())
        throw std::invalid_argument("UDOP needs a nonempty prompt");
    append_tokens(tokens, question, {});
    constexpr Box kSeparator{1000, 1000, 1000, 1000};
    tokens.push_back({1, kSeparator});
    for (const auto& entry : ocr) {
        if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string())
            throw std::invalid_argument("UDOP OCR entries must be [word, box] arrays");
        const auto ids = tokenizer.encode(entry[0].get_ref<const std::string&>());
        if (ids.empty())
            throw std::invalid_argument("UDOP OCR words must contain text");
        append_tokens(tokens, ids, coordinate_box(entry[1]));
    }
    tokens.push_back({1, kSeparator});
    return tokens;
}

} // namespace trtmc::udop

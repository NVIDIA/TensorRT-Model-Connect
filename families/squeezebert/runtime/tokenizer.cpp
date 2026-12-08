/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/squeezebert/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::squeezebert {
namespace {

constexpr std::array<std::string_view, 5> special_tokens{"[PAD]", "[UNK]", "[CLS]", "[SEP]",
                                                         "[MASK]"};

int32_t utf8_size(std::string_view text) {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("SqueezeBERT text exceeds the UTF-8 size limit");
    }
    return static_cast<int32_t>(text.size());
}

UChar32 next_codepoint(std::string_view text, int32_t& pos, int32_t size) {
    UChar32 value{};
    U8_NEXT(reinterpret_cast<const uint8_t*>(text.data()), pos, size, value);
    if (value < 0) {
        throw std::invalid_argument("SqueezeBERT text is not valid UTF-8");
    }
    return value;
}

std::u32string decode_utf8(std::string_view text) {
    std::u32string result;
    const auto size = utf8_size(text);
    for (int32_t pos = 0; pos < size;) {
        result.push_back(static_cast<char32_t>(next_codepoint(text, pos, size)));
    }
    return result;
}

bool is_chinese_character(UChar32 c) {
    constexpr std::array<std::pair<UChar32, UChar32>, 8> blocks{{
        {0x4e00, 0x9fff},
        {0x3400, 0x4dbf},
        {0x20000, 0x2a6df},
        {0x2a700, 0x2b73f},
        {0x2b740, 0x2b81f},
        {0x2b920, 0x2ceaf},
        {0xf900, 0xfaff},
        {0x2f800, 0x2fa1f},
    }};
    return std::any_of(blocks.begin(), blocks.end(),
                       [&](const auto& range) { return c >= range.first && c <= range.second; });
}

bool is_removed(UChar32 c) {
    if (c == U'\t' || c == U'\r' || c == U'\n') {
        return false;
    }
    // The reference retains unassigned code points as WordPiece input.
    const auto category = u_charType(c);
    return c == 0xfffd || category == U_CONTROL_CHAR || category == U_FORMAT_CHAR ||
           category == U_PRIVATE_USE_CHAR;
}

bool is_punctuation(UChar32 c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) ||
           (c >= 123 && c <= 126) || u_ispunct(c);
}

icu::UnicodeString normalize(std::string_view text) {
    const auto size = utf8_size(text);
    icu::UnicodeString cleaned;
    for (int32_t pos = 0; pos < size;) {
        const auto c = next_codepoint(text, pos, size);
        if (is_removed(c)) {
            continue;
        }
        if (is_chinese_character(c)) {
            cleaned.append(UChar32(' ')).append(c).append(UChar32(' '));
        } else {
            cleaned.append(u_isUWhiteSpace(c) ? UChar32(' ') : c);
        }
    }
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfd = icu::Normalizer2::getNFDInstance(status);
    icu::UnicodeString result;
    if (U_SUCCESS(status)) {
        nfd->normalize(cleaned, result, status);
    }
    if (U_FAILURE(status) || cleaned.isBogus() || result.isBogus()) {
        throw std::runtime_error("SqueezeBERT Unicode normalization failed");
    }
    return result;
}

} // namespace

Tokenizer::Tokenizer(const nlohmann::json& json, int32_t vocab_size, int32_t pad_id) {
    const auto& vocab = json.at("vocab");
    if (!vocab.is_object() || vocab.size() > static_cast<std::size_t>(vocab_size)) {
        throw std::runtime_error("SqueezeBERT tokenizer vocabulary exceeds model vocabulary");
    }
    std::vector<bool> used(vocab.size());
    for (const auto& [token, id] : vocab.items()) {
        if (token.empty() || token.find('\0') != std::string::npos || !id.is_number_unsigned() ||
            id.get<uint64_t>() >= used.size() || used[id.get<std::size_t>()]) {
            throw std::runtime_error("invalid SqueezeBERT vocabulary entry");
        }
        used[id.get<std::size_t>()] = true;
        vocab_.emplace(decode_utf8(token), id.get<int32_t>());
    }
    for (const auto token : special_tokens) {
        if (vocab_.find(decode_utf8(token)) == vocab_.end()) {
            throw std::runtime_error("missing SqueezeBERT special token");
        }
    }
    cls_id_ = vocab_.at(U"[CLS]");
    sep_id_ = vocab_.at(U"[SEP]");
    unk_id_ = vocab_.at(U"[UNK]");
    if (vocab_.at(U"[PAD]") != pad_id) {
        throw std::runtime_error("SqueezeBERT tokenizer padding ID mismatch");
    }
}

void Tokenizer::append_word(const std::u32string& word, std::size_t limit,
                            std::vector<int32_t>& ids) const {
    if (word.empty() || ids.size() >= limit) {
        return;
    }
    if (word.size() > 100) {
        ids.push_back(unk_id_);
        return;
    }
    std::vector<int32_t> pieces;
    for (std::size_t start = 0; start < word.size();) {
        auto end = word.size();
        for (; end > start; --end) {
            auto piece = word.substr(start, end - start);
            if (start != 0) {
                piece.insert(0, U"##");
            }
            const auto match = vocab_.find(piece);
            if (match != vocab_.end()) {
                pieces.push_back(match->second);
                break;
            }
        }
        if (end == start) {
            ids.push_back(unk_id_);
            return;
        }
        start = end;
    }
    pieces.resize(std::min(pieces.size(), limit - ids.size()));
    ids.insert(ids.end(), pieces.begin(), pieces.end());
}

void Tokenizer::append_text(std::string_view text, std::size_t limit,
                            std::vector<int32_t>& ids) const {
    const auto normalized = normalize(text);
    std::u32string word;
    for (int32_t pos = 0; pos < normalized.length() && ids.size() < limit;) {
        const auto c = normalized.char32At(pos);
        pos += U16_LENGTH(c);
        if (u_charType(c) == U_NON_SPACING_MARK) {
            continue;
        }
        const auto lower = static_cast<char32_t>(u_tolower(c));
        if (lower == U' ' || is_punctuation(static_cast<UChar32>(lower))) {
            append_word(word, limit, ids);
            word.clear();
            if (lower != U' ') {
                append_word(std::u32string(1, lower), limit, ids);
            }
        } else if (word.size() <= 100) {
            word.push_back(lower);
        }
    }
    append_word(word, limit, ids);
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
    if (max_tokens < 2) {
        throw std::invalid_argument("SqueezeBERT needs room for CLS and SEP");
    }
    std::vector<int32_t> ids{cls_id_};
    const auto limit = max_tokens - 1;
    std::size_t position = 0;
    for (auto bracket = text.find('['); bracket != std::string_view::npos;
         bracket = text.find('[', bracket + 1)) {
        const auto tail = text.substr(bracket);
        const auto special =
            std::find_if(special_tokens.begin(), special_tokens.end(),
                         [&](auto token) { return tail.substr(0, token.size()) == token; });
        if (special == special_tokens.end()) {
            continue;
        }
        append_text(text.substr(position, bracket - position), limit, ids);
        if (ids.size() < limit) {
            ids.push_back(vocab_.at(decode_utf8(*special)));
        }
        position = bracket + special->size();
    }
    append_text(text.substr(position), limit, ids);
    ids.push_back(sep_id_);
    return ids;
}

} // namespace trtmc::squeezebert

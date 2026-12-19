/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prophetnet/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

namespace trtmc::prophetnet {
namespace {

constexpr std::array<std::string_view, 5> kSpecials{"[UNK]", "[SEP]", "[PAD]", "[MASK]", "[X_SEP]"};

bool cjk(UChar32 c) {
    return (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff) ||
           (c >= 0xf900 && c <= 0xfaff) || (c >= 0x20000 && c <= 0x2a6df) ||
           (c >= 0x2a700 && c <= 0x2b73f) || (c >= 0x2b740 && c <= 0x2b81f) ||
           (c >= 0x2b820 && c <= 0x2ceaf) || (c >= 0x2f800 && c <= 0x2fa1f);
}

bool punctuation(UChar32 c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) ||
           (c >= 123 && c <= 126) || u_ispunct(c);
}

bool control(UChar32 c) {
    if (c == '\t' || c == '\n' || c == '\r')
        return false;
    const auto cat = u_charType(c);
    return c == 0xfffd || cat == U_CONTROL_CHAR || cat == U_FORMAT_CHAR ||
           cat == U_PRIVATE_USE_CHAR || cat == U_SURROGATE || cat == U_UNASSIGNED;
}

std::string utf8(const icu::UnicodeString& value) {
    std::string result;
    value.toUTF8String(result);
    return result;
}

void replace_all(std::string& text, std::string_view what, std::string_view replacement) {
    std::size_t pos = 0;
    while ((pos = text.find(what, pos)) != std::string::npos) {
        text.replace(pos, what.size(), replacement);
        pos += replacement.size();
    }
}

} // namespace

Tokenizer::Tokenizer(std::string_view data, std::int32_t vocab, std::int32_t pad) {
    const auto json = nlohmann::json::parse(data);
    const auto& entries = json.at("tokens");
    if (!entries.is_array() || entries.size() != static_cast<std::size_t>(vocab))
        throw std::invalid_argument("Invalid ProphetNet vocabulary size");
    tokens_ = entries.get<std::vector<std::string>>();
    for (std::int32_t id = 0; id < vocab; ++id) {
        if (tokens_[id].empty() || !ids_.emplace(tokens_[id], id).second)
            throw std::invalid_argument("Invalid ProphetNet vocabulary entry");
    }
    for (auto token : kSpecials)
        specials_.push_back(ids_.at(std::string(token)));
    unk_ = specials_.front();
    sep_ = ids_.at("[SEP]");
    if (ids_.at("[PAD]") != pad)
        throw std::invalid_argument("ProphetNet tokenizer has inconsistent special IDs");
}

void Tokenizer::append_word(std::string_view word, std::vector<std::int32_t>& ids) const {
    std::vector<std::size_t> offsets;
    for (std::size_t i = 0; i < word.size(); ++i) {
        if ((static_cast<unsigned char>(word[i]) & 0xc0) != 0x80)
            offsets.push_back(i);
    }
    if (offsets.size() > 100) {
        ids.push_back(unk_);
        return;
    }
    offsets.push_back(word.size());
    const auto original = ids.size();
    for (std::size_t begin = 0; begin + 1 < offsets.size();) {
        auto end = offsets.size() - 1;
        for (; end > begin; --end) {
            std::string piece = begin == 0 ? "" : "##";
            piece.append(word.substr(offsets[begin], offsets[end] - offsets[begin]));
            const auto found = ids_.find(piece);
            if (found != ids_.end()) {
                ids.push_back(found->second);
                break;
            }
        }
        if (end == begin) {
            ids.resize(original);
            ids.push_back(unk_);
            return;
        }
        begin = end;
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view source, std::size_t capacity) const {
    if (capacity == 0 ||
        source.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("Invalid ProphetNet input capacity or byte length");
    if (capacity == 1)
        return {sep_};
    std::vector<std::int32_t> ids;
    UErrorCode error = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(error);
    const auto* nfd = icu::Normalizer2::getNFDInstance(error);
    if (U_FAILURE(error))
        throw std::runtime_error("ICU normalization unavailable");

    const auto append_text = [&](std::string_view part) {
        auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(part.data(), static_cast<std::int32_t>(part.size())));
        icu::UnicodeString clean;
        for (std::int32_t i = 0; i < input.length();) {
            const auto c = input.char32At(i);
            i += U16_LENGTH(c);
            if (control(c))
                continue;
            if (u_isUWhiteSpace(c)) {
                clean.append(static_cast<UChar32>(' '));
            } else if (cjk(c)) {
                clean.append(static_cast<UChar32>(' ')).append(c).append(static_cast<UChar32>(' '));
            } else {
                clean.append(c);
            }
        }
        auto composed = nfc->normalize(clean, error);
        composed.toLower(icu::Locale::getRoot());
        const auto normalized = nfd->normalize(composed, error);
        if (U_FAILURE(error))
            throw std::runtime_error("ProphetNet input normalization failed");
        icu::UnicodeString word;
        const auto flush = [&] {
            if (!word.isEmpty()) {
                append_word(utf8(word), ids);
                word.remove();
            }
        };
        for (std::int32_t i = 0; i < normalized.length() && ids.size() < capacity - 1;) {
            const auto c = normalized.char32At(i);
            i += U16_LENGTH(c);
            if (u_charType(c) == U_NON_SPACING_MARK)
                continue;
            if (u_isUWhiteSpace(c) || punctuation(c)) {
                flush();
                if (punctuation(c) && ids.size() < capacity - 1)
                    append_word(utf8(icu::UnicodeString(c)), ids);
            } else {
                word.append(c);
            }
        }
        if (ids.size() < capacity - 1)
            flush();
    };

    std::array<std::size_t, kSpecials.size()> offsets;
    for (std::size_t i = 0; i < offsets.size(); ++i)
        offsets[i] = source.find(kSpecials[i]);

    std::size_t begin = 0;
    while (begin < source.size() && ids.size() < capacity - 1) {
        const auto next = std::min_element(offsets.begin(), offsets.end());
        if (*next == std::string_view::npos) {
            append_text(source.substr(begin));
            break;
        }
        append_text(source.substr(begin, *next - begin));
        if (ids.size() >= capacity - 1)
            break;
        const auto selected = static_cast<std::size_t>(next - offsets.begin());
        ids.push_back(specials_[selected]);
        begin = *next + kSpecials[selected].size();
        if (ids.size() < capacity - 1)
            *next = source.find(kSpecials[selected], begin);
    }
    if (ids.size() >= capacity)
        ids.resize(capacity - 1);
    ids.push_back(sep_);
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string result;
    for (auto id : ids) {
        if (std::find(specials_.begin(), specials_.end(), id) != specials_.end())
            continue;
        const auto& token = tokens_.at(static_cast<std::size_t>(id));
        if (token.compare(0, 2, "##") == 0 && !result.empty()) {
            result.append(token, 2);
        } else {
            if (!result.empty())
                result += ' ';
            result += token;
        }
    }
    for (const auto& [before, after] :
         std::array<std::pair<std::string_view, std::string_view>, 10>{{{" .", "."},
                                                                        {" ?", "?"},
                                                                        {" !", "!"},
                                                                        {" ,", ","},
                                                                        {" ' ", "'"},
                                                                        {" n't", "n't"},
                                                                        {" 'm", "'m"},
                                                                        {" 's", "'s"},
                                                                        {" 've", "'ve"},
                                                                        {" 're", "'re"}}})
        replace_all(result, before, after);
    return result;
}

} // namespace trtmc::prophetnet

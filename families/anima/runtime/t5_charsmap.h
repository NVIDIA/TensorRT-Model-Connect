/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unicode/ubrk.h>
#include <unicode/utext.h>
#include <unicode/utf8.h>
#include <vector>

namespace trtmc::anima {

// SentencePiece's serialized normalization map: a little-endian Darts trie
// followed by NUL-terminated UTF-8 replacements. It belongs to the checkpoint;
// substituting a generic Unicode normalization algorithm changes token IDs.
class CharsMap {
  public:
    void load(const std::string& encoded) {
        std::vector<unsigned char> bytes;
        unsigned value = 0;
        int bits = 0;
        const std::string alphabet =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (const unsigned char c : encoded) {
            if (c == '=')
                break;
            const auto position = alphabet.find(c);
            if (position == std::string::npos)
                throw std::runtime_error("anima invalid normalization map encoding");
            value = (value << 6) | static_cast<unsigned>(position);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                bytes.push_back(static_cast<unsigned char>((value >> bits) & 255U));
            }
        }
        auto word = [&bytes](std::size_t index) -> std::uint32_t {
            if (index > bytes.size() || bytes.size() - index < 4)
                throw std::runtime_error("anima truncated normalization map");
            return std::uint32_t(bytes[index]) | (std::uint32_t(bytes[index + 1]) << 8) |
                   (std::uint32_t(bytes[index + 2]) << 16) |
                   (std::uint32_t(bytes[index + 3]) << 24);
        };
        const auto size = word(0);
        if (size == 0 || size % 4 || size > bytes.size() - 4)
            throw std::runtime_error("anima invalid normalization trie size");
        units_.clear();
        for (std::size_t index = 4; index < size + 4U; index += 4)
            units_.push_back(word(index));
        replacements_.assign(bytes.begin() + size + 4U, bytes.end());
    }

    std::string normalize(const std::string& input) const {
        if (input.empty())
            return {};
        UErrorCode status = U_ZERO_ERROR;
        const std::unique_ptr<UText, decltype(&utext_close)> text(
            utext_openUTF8(nullptr, input.data(), static_cast<std::int64_t>(input.size()), &status),
            &utext_close);
        const std::unique_ptr<UBreakIterator, decltype(&ubrk_close)> graphemes(
            ubrk_open(UBRK_CHARACTER, "", nullptr, 0, &status), &ubrk_close);
        if (U_FAILURE(status))
            throw std::runtime_error("anima could not initialize Unicode grapheme boundaries");
        ubrk_setUText(graphemes.get(), text.get(), &status);
        if (U_FAILURE(status))
            throw std::runtime_error("anima could not segment T5 input");

        // The checkpoint tokenizer applies the shortest matching rewrite to
        // short graphemes, with a codepoint-by-codepoint fallback.
        std::string result;
        const std::string_view bytes(input);
        auto start = ubrk_first(graphemes.get());
        for (auto end = ubrk_next(graphemes.get()); end != UBRK_DONE;
             start = end, end = ubrk_next(graphemes.get())) {
            const auto grapheme = bytes.substr(start, end - start);
            if (grapheme.size() < 6 && rewrite(grapheme, result))
                continue;
            for (auto offset = start; offset < end;) {
                const auto previous = offset;
                UChar32 cp;
                U8_NEXT(input.data(), offset, end, cp);
                if (cp < 0)
                    throw std::invalid_argument("anima invalid T5 UTF-8 input");
                const auto character = bytes.substr(previous, offset - previous);
                if (!rewrite(character, result))
                    result.append(character);
            }
        }
        return result;
    }

  private:
    bool rewrite(std::string_view chunk, std::string& result) const {
        std::uint32_t node = offset(units_[0]);
        for (const unsigned char byte : chunk) {
            if (byte == 0)
                break;
            node ^= byte;
            if (node >= units_.size())
                break;
            const auto unit = units_[node];
            if ((unit & 0x800000FFU) != byte)
                break;
            node ^= offset(unit);
            if (!(unit & 0x100U))
                continue;
            if (node >= units_.size())
                throw std::runtime_error("anima invalid normalization leaf");
            const auto replacement = units_[node] & 0x7FFFFFFFU;
            if (replacement >= replacements_.size())
                throw std::runtime_error("anima invalid normalization replacement");
            const auto end = replacements_.find('\0', replacement);
            if (end == std::string::npos)
                throw std::runtime_error("anima unterminated normalization replacement");
            result.append(replacements_, replacement, end - replacement);
            return true;
        }
        return false;
    }

    static std::uint32_t offset(std::uint32_t unit) {
        return (unit >> 10) << ((unit & 0x200U) >> 6);
    }
    std::vector<std::uint32_t> units_;
    std::string replacements_;
};

} // namespace trtmc::anima

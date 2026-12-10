/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::longt5 {

// SentencePiece's serialized normalization map: a little-endian Darts trie
// followed by NUL-terminated UTF-8 replacements. It belongs to the checkpoint;
// substituting a generic Unicode normalization algorithm changes token IDs.
// Darts-clone unit encoding is documented in the family NOTICE.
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
                throw std::runtime_error("LongT5 invalid normalization map encoding");
            value = (value << 6) | static_cast<unsigned>(position);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                bytes.push_back(static_cast<unsigned char>((value >> bits) & 255U));
            }
        }
        auto word = [&bytes](std::size_t index) -> std::uint32_t {
            if (index > bytes.size() || bytes.size() - index < 4)
                throw std::runtime_error("LongT5 truncated normalization map");
            return std::uint32_t(bytes[index]) | (std::uint32_t(bytes[index + 1]) << 8) |
                   (std::uint32_t(bytes[index + 2]) << 16) |
                   (std::uint32_t(bytes[index + 3]) << 24);
        };
        const auto size = word(0);
        if (size == 0 || size % 4 || size > bytes.size() - 4)
            throw std::runtime_error("LongT5 invalid normalization trie size");
        units_.clear();
        for (std::size_t index = 4; index < size + 4U; index += 4)
            units_.push_back(word(index));
        replacements_.assign(bytes.begin() + size + 4U, bytes.end());
    }

    std::optional<std::string_view> prefix_replacement(std::string_view input) const {
        std::uint32_t node = offset(units_.front());
        for (const unsigned char byte : input) {
            if (byte == 0)
                break;
            node ^= byte;
            if (node >= units_.size())
                break;
            const auto unit = units_[node];
            if ((unit & 0x800000FFU) != byte)
                break;
            node ^= offset(unit);
            if ((unit & 0x100U) == 0)
                continue;
            if (node >= units_.size())
                throw std::runtime_error("LongT5 invalid normalization leaf");
            const auto replacement = units_[node] & 0x7FFFFFFFU;
            if (replacement >= replacements_.size())
                throw std::runtime_error("LongT5 invalid normalization replacement");
            const auto end = replacements_.find('\0', replacement);
            if (end == std::string::npos)
                throw std::runtime_error("LongT5 unterminated normalization replacement");
            return std::string_view(replacements_).substr(replacement, end - replacement);
        }
        return std::nullopt;
    }

  private:
    static std::uint32_t offset(std::uint32_t unit) {
        return (unit >> 10) << ((unit & 0x200U) >> 6);
    }
    std::vector<std::uint32_t> units_;
    std::string replacements_;
};

} // namespace trtmc::longt5

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/reformer/runtime/byte_codec.h"

#include <algorithm>
#include <stdexcept>

namespace trtmc::reformer {
namespace {

constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";

bool is_continuation(unsigned char byte) noexcept {
    return (byte & 0xC0U) == 0x80U;
}

std::string decode_utf8_replace(const std::vector<unsigned char>& raw) {
    std::string out;
    out.reserve(raw.size());
    const std::size_t n = raw.size();
    std::size_t i = 0;
    while (i < n) {
        const unsigned char b0 = raw[i];
        if (b0 <= 0x7FU) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 1 < n && is_continuation(raw[i + 1])) {
                out.push_back(static_cast<char>(b0));
                out.push_back(static_cast<char>(raw[i + 1]));
                i += 2;
            } else {
                out.append(kReplacementChar);
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0U && b0 <= 0xEFU) {
            const unsigned char lo = (b0 == 0xE0U) ? 0xA0U : 0x80U;
            const unsigned char hi = (b0 == 0xEDU) ? 0x9FU : 0xBFU;
            if (i + 1 < n && raw[i + 1] >= lo && raw[i + 1] <= hi) {
                if (i + 2 < n && is_continuation(raw[i + 2])) {
                    out.push_back(static_cast<char>(b0));
                    out.push_back(static_cast<char>(raw[i + 1]));
                    out.push_back(static_cast<char>(raw[i + 2]));
                    i += 3;
                } else {
                    out.append(kReplacementChar);
                    i += 2;
                }
            } else {
                out.append(kReplacementChar);
                ++i;
            }
            continue;
        }
        if (b0 >= 0xF0U && b0 <= 0xF4U) {
            const unsigned char lo = (b0 == 0xF0U) ? 0x90U : 0x80U;
            const unsigned char hi = (b0 == 0xF4U) ? 0x8FU : 0xBFU;
            if (i + 1 < n && raw[i + 1] >= lo && raw[i + 1] <= hi) {
                if (i + 2 < n && is_continuation(raw[i + 2])) {
                    if (i + 3 < n && is_continuation(raw[i + 3])) {
                        out.push_back(static_cast<char>(b0));
                        out.push_back(static_cast<char>(raw[i + 1]));
                        out.push_back(static_cast<char>(raw[i + 2]));
                        out.push_back(static_cast<char>(raw[i + 3]));
                        i += 4;
                    } else {
                        out.append(kReplacementChar);
                        i += 3;
                    }
                } else {
                    out.append(kReplacementChar);
                    i += 2;
                }
            } else {
                out.append(kReplacementChar);
                ++i;
            }
            continue;
        }
        out.append(kReplacementChar);
        ++i;
    }
    return out;
}

} // namespace

ByteCodec::ByteCodec(std::int32_t vocab_size, std::vector<std::int32_t> eos_token_ids)
    : vocab_size_(vocab_size), eos_token_ids_(std::move(eos_token_ids)) {
    if (vocab_size_ <= 0)
        throw std::invalid_argument("Reformer ByteCodec vocab_size must be positive");
    for (const auto id : eos_token_ids_) {
        if (id < 0 || id >= vocab_size_)
            throw std::invalid_argument("Reformer ByteCodec EOS id is outside the vocabulary");
    }
}

bool ByteCodec::is_eos(std::int32_t id) const noexcept {
    return std::find(eos_token_ids_.begin(), eos_token_ids_.end(), id) != eos_token_ids_.end();
}

std::vector<std::int32_t> ByteCodec::encode(std::string_view text, std::size_t max_tokens) const {
    if (text.size() > max_tokens) {
        throw std::invalid_argument("Reformer prefix exceeds the maximum of " +
                                    std::to_string(max_tokens) + " tokens");
    }
    std::vector<std::int32_t> ids;
    ids.reserve(text.size());
    for (const char ch : text) {
        const auto id = static_cast<std::int32_t>(static_cast<unsigned char>(ch)) + 2;
        if (id >= vocab_size_) {
            throw std::invalid_argument("Reformer byte token ID " + std::to_string(id) +
                                        " exceeds vocab_size " + std::to_string(vocab_size_));
        }
        ids.push_back(id);
    }
    return ids;
}

std::string ByteCodec::decode(Span<const std::int32_t> ids) const {
    std::vector<unsigned char> raw;
    raw.reserve(ids.size());
    for (const auto id : ids) {
        if (id < 0 || id >= vocab_size_) {
            throw std::invalid_argument("Reformer decode token ID " + std::to_string(id) +
                                        " is outside the vocabulary");
        }
        if (id <= 1 || is_eos(id) || id > 257)
            continue;
        raw.push_back(static_cast<unsigned char>(id - 2));
    }
    return decode_utf8_replace(raw);
}

} // namespace trtmc::reformer

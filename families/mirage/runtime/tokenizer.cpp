/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mirage/runtime/tokenizer.h"

#include <cctype>
#include <stdexcept>

namespace trtmc::mirage {
namespace {

constexpr const char* kMetaSpace = "\xE2\x96\x81";
constexpr const char* kReplacementChar = "\xEF\xBF\xBD";

std::string sanitize_utf8_replace(const std::string& raw) {
    std::string clean;
    clean.reserve(raw.size());
    const std::size_t n = raw.size();
    std::size_t i = 0;
    while (i < n) {
        const auto c0 = static_cast<unsigned char>(raw[i]);
        if (c0 < 0x80) {
            clean.push_back(static_cast<char>(c0));
            ++i;
            continue;
        }
        if (c0 >= 0xC2 && c0 <= 0xDF) {
            if (i + 1 < n) {
                const auto c1 = static_cast<unsigned char>(raw[i + 1]);
                if ((c1 & 0xC0) == 0x80) {
                    clean.append(raw, i, 2);
                    i += 2;
                    continue;
                }
            }
            clean += kReplacementChar;
            ++i;
            continue;
        }
        if (c0 >= 0xE0 && c0 <= 0xEF) {
            if (i + 2 < n) {
                const auto c1 = static_cast<unsigned char>(raw[i + 1]);
                const auto c2 = static_cast<unsigned char>(raw[i + 2]);
                const bool valid_c1 = (c0 == 0xE0)   ? (c1 >= 0xA0 && c1 <= 0xBF)
                                      : (c0 == 0xED) ? (c1 >= 0x80 && c1 <= 0x9F)
                                                     : ((c1 & 0xC0) == 0x80);
                if (valid_c1 && (c2 & 0xC0) == 0x80) {
                    clean.append(raw, i, 3);
                    i += 3;
                    continue;
                }
            }
            clean += kReplacementChar;
            // Maximal subpart of an ill-formed subsequence (Unicode Standard / Python
            // errors="replace"):
            if (i + 1 < n) {
                const auto c1 = static_cast<unsigned char>(raw[i + 1]);
                const bool valid_c1 = (c0 == 0xE0)   ? (c1 >= 0xA0 && c1 <= 0xBF)
                                      : (c0 == 0xED) ? (c1 >= 0x80 && c1 <= 0x9F)
                                                     : ((c1 & 0xC0) == 0x80);
                i += valid_c1 ? 2 : 1;
            } else {
                ++i;
            }
            continue;
        }
        if (c0 >= 0xF0 && c0 <= 0xF4) {
            if (i + 3 < n) {
                const auto c1 = static_cast<unsigned char>(raw[i + 1]);
                const auto c2 = static_cast<unsigned char>(raw[i + 2]);
                const auto c3 = static_cast<unsigned char>(raw[i + 3]);
                const bool valid_c1 = (c0 == 0xF0)   ? (c1 >= 0x90 && c1 <= 0xBF)
                                      : (c0 == 0xF4) ? (c1 >= 0x80 && c1 <= 0x8F)
                                                     : ((c1 & 0xC0) == 0x80);
                if (valid_c1 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                    clean.append(raw, i, 4);
                    i += 4;
                    continue;
                }
            }
            clean += kReplacementChar;
            if (i + 1 < n) {
                const auto c1 = static_cast<unsigned char>(raw[i + 1]);
                const bool valid_c1 = (c0 == 0xF0)   ? (c1 >= 0x90 && c1 <= 0xBF)
                                      : (c0 == 0xF4) ? (c1 >= 0x80 && c1 <= 0x8F)
                                                     : ((c1 & 0xC0) == 0x80);
                if (valid_c1) {
                    if (i + 2 < n && (static_cast<unsigned char>(raw[i + 2]) & 0xC0) == 0x80)
                        i += 3;
                    else
                        i += 2;
                } else {
                    ++i;
                }
            } else {
                ++i;
            }
            continue;
        }
        clean += kReplacementChar;
        ++i;
    }
    return clean;
}

bool parse_byte_piece(const std::string& piece, unsigned char& out) {
    if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece[5] != '>')
        return false;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'A' && c <= 'F')
            return 10 + (c - 'A');
        if (c >= 'a' && c <= 'f')
            return 10 + (c - 'a');
        return -1;
    };
    const int hi = hex(piece[3]);
    const int lo = hex(piece[4]);
    if (hi < 0 || lo < 0)
        return false;
    out = static_cast<unsigned char>((hi << 4) | lo);
    return true;
}

} // namespace

MirageDetokenizer::MirageDetokenizer(TokenizerData data) : data_(std::move(data)) {
    if (data_.pieces.empty() || data_.pieces.size() != data_.types.size())
        throw std::runtime_error("mirage tokenizer.json has mismatched pieces and types");
}

std::string MirageDetokenizer::decode(
    const std::vector<std::int32_t>& token_ids, std::int32_t ref_base,
    const std::unordered_map<std::int32_t, std::array<std::int32_t, 4>>& ref_bboxes) const {
    std::string raw;
    for (const std::int32_t id : token_ids) {
        if (id >= ref_base) {
            const auto found = ref_bboxes.find(id);
            if (found != ref_bboxes.end()) {
                const auto& b = found->second;
                raw += "[" + std::to_string(b[0]) + "," + std::to_string(b[1]) + "," +
                       std::to_string(b[2]) + "," + std::to_string(b[3]) + "]";
            } else {
                raw += "<r" + std::to_string(id - ref_base) + ">";
            }
            continue;
        }
        if (id < 0 || static_cast<std::size_t>(id) >= data_.pieces.size())
            continue;
        const std::int32_t kind = data_.types[static_cast<std::size_t>(id)];
        if (kind == 1 || kind == 2)
            continue;
        const std::string& piece = data_.pieces[static_cast<std::size_t>(id)];
        if (kind == 4) {
            unsigned char byte = 0;
            if (parse_byte_piece(piece, byte))
                raw.push_back(static_cast<char>(byte));
            continue;
        }
        raw += piece;
    }

    const std::string utf8 = sanitize_utf8_replace(raw);
    std::string out;
    out.reserve(utf8.size());
    const std::size_t meta_len = 3;
    for (std::size_t pos = 0; pos < utf8.size();) {
        if (pos + meta_len <= utf8.size() && utf8.compare(pos, meta_len, kMetaSpace) == 0) {
            out.push_back(' ');
            pos += meta_len;
        } else {
            out.push_back(utf8[pos]);
            ++pos;
        }
    }
    if (data_.add_dummy_prefix && !out.empty() && out.front() == ' ')
        out.erase(out.begin());
    return out;
}

} // namespace trtmc::mirage

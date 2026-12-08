/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/plbart/runtime/tokenizer.h"

#include "families/plbart/runtime/bundle_json.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::plbart {

namespace {

constexpr std::string_view kMetaspace = "\xE2\x96\x81";

// Return the byte length of a valid UTF-8 codepoint starting at s[pos], or 1 on malformed input.
std::size_t utf8_char_len(std::string_view s, std::size_t pos) {
    const auto b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80)
        return 1;
    auto is_cont = [&](std::size_t idx) {
        return idx < s.size() && (static_cast<unsigned char>(s[idx]) & 0xC0U) == 0x80U;
    };
    if ((b0 & 0xE0U) == 0xC0U) {
        if (b0 < 0xC2U || !is_cont(pos + 1))
            return 1;
        return 2;
    }
    if ((b0 & 0xF0U) == 0xE0U) {
        if (!is_cont(pos + 1) || !is_cont(pos + 2))
            return 1;
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        if ((b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 >= 0xA0U))
            return 1;
        return 3;
    }
    if ((b0 & 0xF8U) == 0xF0U) {
        if (b0 > 0xF4U || !is_cont(pos + 1) || !is_cont(pos + 2) || !is_cont(pos + 3))
            return 1;
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        if ((b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 >= 0x90U))
            return 1;
        return 4;
    }
    return 1;
}

std::vector<unsigned char> decode_base64(std::string_view encoded) {
    if (encoded.empty())
        return {};
    if (encoded.size() % 4 != 0)
        throw std::invalid_argument("Invalid PLBART precompiled_charsmap base64 length");

    auto decode_char = [](char ch) -> int {
        if (ch >= 'A' && ch <= 'Z')
            return ch - 'A';
        if (ch >= 'a' && ch <= 'z')
            return ch - 'a' + 26;
        if (ch >= '0' && ch <= '9')
            return ch - '0' + 52;
        if (ch == '+')
            return 62;
        if (ch == '/')
            return 63;
        return -1;
    };

    std::vector<unsigned char> bytes;
    bytes.reserve((encoded.size() / 4) * 3);
    for (std::size_t i = 0; i < encoded.size(); i += 4) {
        std::uint32_t value = 0;
        std::size_t padding = 0;
        for (std::size_t j = 0; j < 4; ++j) {
            const char ch = encoded[i + j];
            value <<= 6;
            if (ch == '=') {
                if (i + 4 != encoded.size() || j < 2)
                    throw std::invalid_argument("Invalid PLBART base64 padding");
                ++padding;
            } else {
                const int digit = decode_char(ch);
                if (padding != 0 || digit < 0)
                    throw std::invalid_argument("Invalid PLBART base64 character");
                value |= static_cast<std::uint32_t>(digit);
            }
        }
        if ((padding == 1 && (value & 0xFFU) != 0) || (padding == 2 && (value & 0xFFFFU) != 0))
            throw std::invalid_argument("Invalid PLBART base64 trailing bits");
        bytes.push_back(static_cast<unsigned char>((value >> 16) & 0xFFU));
        if (padding < 2)
            bytes.push_back(static_cast<unsigned char>((value >> 8) & 0xFFU));
        if (padding == 0)
            bytes.push_back(static_cast<unsigned char>(value & 0xFFU));
    }
    return bytes;
}

void replace_all(std::string& text, std::string_view from, std::string_view to) {
    std::size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool is_ascii_space(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f';
}

} // namespace

struct Tokenizer::PrecompiledNormalizer {
    std::vector<std::uint32_t> units;
    std::vector<char> replacements;

    explicit PrecompiledNormalizer(std::string_view encoded) {
        const auto bytes = decode_base64(encoded);
        if (bytes.empty())
            return;
        if (bytes.size() <= 4)
            throw std::invalid_argument("Invalid PLBART precompiled_charsmap header");
        const std::uint32_t trie_bytes = static_cast<std::uint32_t>(bytes[0]) |
                                         (static_cast<std::uint32_t>(bytes[1]) << 8) |
                                         (static_cast<std::uint32_t>(bytes[2]) << 16) |
                                         (static_cast<std::uint32_t>(bytes[3]) << 24);
        if (trie_bytes < 1024 || trie_bytes % 1024 != 0 || trie_bytes >= bytes.size() - 4)
            throw std::invalid_argument("Invalid PLBART precompiled_charsmap trie size");

        units.reserve(trie_bytes / 4);
        for (std::size_t pos = 4; pos < 4 + trie_bytes; pos += 4) {
            units.push_back(static_cast<std::uint32_t>(bytes[pos]) |
                            (static_cast<std::uint32_t>(bytes[pos + 1]) << 8) |
                            (static_cast<std::uint32_t>(bytes[pos + 2]) << 16) |
                            (static_cast<std::uint32_t>(bytes[pos + 3]) << 24));
        }
        replacements.assign(bytes.begin() + 4 + trie_bytes, bytes.end());
        if (replacements.empty() || replacements.back() != '\0')
            throw std::invalid_argument("Invalid PLBART precompiled_charsmap string pool");
        if (label(units[0]) != 0 || (units[0] & 256U) != 0 || offset(units[0]) == 0)
            throw std::invalid_argument("Invalid PLBART precompiled_charsmap root");
        for (std::size_t i = 0; i < units.size(); ++i) {
            const auto unit = units[i];
            if (label(unit) <= 255U) {
                const auto child = i ^ offset(unit);
                if ((child | 255U) >= units.size())
                    throw std::invalid_argument("Invalid PLBART precompiled_charsmap trie offset");
                if ((unit & 256U) != 0 && (units[child] & 0x80000000U) == 0)
                    throw std::invalid_argument("Invalid PLBART precompiled_charsmap leaf");
            } else if ((unit & 0x7FFFFFFFU) >= replacements.size()) {
                throw std::invalid_argument(
                    "Invalid PLBART precompiled_charsmap replacement offset");
            }
        }
    }

    std::string normalize(std::string_view text) const {
        if (units.empty())
            return std::string(text);
        std::string result;
        result.reserve(text.size());
        for (std::size_t pos = 0; pos < text.size();) {
            std::size_t node = offset(units[0]);
            std::size_t matched = 0;
            std::size_t replacement = 0;
            for (std::size_t i = pos; i < text.size(); ++i) {
                const auto byte = static_cast<unsigned char>(text[i]);
                if (byte == 0)
                    break;
                node ^= byte;
                const auto unit = units[node];
                if (label(unit) != byte)
                    break;
                node ^= offset(unit);
                if ((unit & 256U) != 0) {
                    matched = i - pos + 1;
                    replacement = units[node] & 0x7FFFFFFFU;
                }
            }
            if (matched != 0) {
                result.append(replacements.data() + replacement);
                pos += matched;
            } else {
                const auto length = std::min(utf8_char_len(text, pos), text.size() - pos);
                result.append(text.data() + pos, length);
                pos += length;
            }
        }
        return result;
    }

    static std::uint32_t label(std::uint32_t unit) { return unit & 0x800000FFU; }
    static std::uint32_t offset(std::uint32_t unit) { return (unit >> 10) << ((unit & 512U) >> 6); }
};

Tokenizer::Tokenizer(std::string_view json_text, std::int32_t model_vocab_size) {
    if (model_vocab_size < 8)
        throw std::invalid_argument("PLBART model_vocab_size is too small");
    const auto json = parse_bundle_json(json_text);
    if (!json.is_object())
        throw std::invalid_argument("PLBART tokenizer.json must be a JSON object");

    const auto read_u32 = [&](const char* key, std::uint64_t low, std::uint64_t high) {
        if (!json.contains(key) || !json.at(key).is_number_unsigned())
            throw std::invalid_argument(std::string("Invalid PLBART tokenizer field: ") + key);
        const auto val = json.at(key).get<std::uint64_t>();
        if (val < low || val > high)
            throw std::invalid_argument(std::string("Out-of-range PLBART tokenizer field: ") + key);
        return static_cast<std::int32_t>(val);
    };
    const auto read_bool = [&](const char* key) {
        if (!json.contains(key) || !json.at(key).is_boolean())
            throw std::invalid_argument(std::string("Invalid PLBART tokenizer boolean: ") + key);
        return json.at(key).get<bool>();
    };

    fairseq_offset_ = read_u32("fairseq_offset", 1, 1);
    vocab_size_ = read_u32("vocab_size", static_cast<std::uint64_t>(model_vocab_size),
                           static_cast<std::uint64_t>(model_vocab_size));
    const auto bos_id = read_u32("bos_token_id", 0, static_cast<std::uint64_t>(vocab_size_ - 1));
    const auto pad_id = read_u32("pad_token_id", 0, static_cast<std::uint64_t>(vocab_size_ - 1));
    const auto eos_id = read_u32("eos_token_id", 0, static_cast<std::uint64_t>(vocab_size_ - 1));
    unk_token_id_ = read_u32("unk_token_id", 0, static_cast<std::uint64_t>(vocab_size_ - 1));
    if (bos_id != 0 || pad_id != 1 || eos_id != 2 || unk_token_id_ != 3)
        throw std::invalid_argument("PLBART tokenizer requires Fairseq IDs 0/1/2/3");

    add_dummy_prefix_ = read_bool("add_dummy_prefix");
    remove_extra_whitespaces_ = read_bool("remove_extra_whitespaces");
    escape_whitespaces_ = read_bool("escape_whitespaces");
    clean_up_tokenization_spaces_ = read_bool("clean_up_tokenization_spaces");

    if (!json.contains("precompiled_charsmap") || !json.at("precompiled_charsmap").is_string())
        throw std::invalid_argument("PLBART tokenizer requires precompiled_charsmap string");
    normalizer_ =
        std::make_unique<PrecompiledNormalizer>(json.at("precompiled_charsmap").get<std::string>());

    if (!json.contains("pieces") || !json.at("pieces").is_array())
        throw std::invalid_argument("PLBART tokenizer requires pieces array");
    const auto& pieces = json.at("pieces");
    if (pieces.size() < 4 || pieces.size() + static_cast<std::size_t>(fairseq_offset_) >
                                 static_cast<std::size_t>(vocab_size_))
        throw std::invalid_argument("PLBART tokenizer piece count out of range");

    sp_pieces_.resize(pieces.size());
    normal_vocab_.reserve(pieces.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const auto& row = pieces[i];
        if (!row.is_array() || row.size() != 2 || !row[0].is_string() || !row[1].is_number())
            throw std::invalid_argument("Invalid PLBART tokenizer piece row");
        const auto text = row[0].get<std::string>();
        const auto score = row[1].get<float>();
        if (!std::isfinite(score))
            throw std::invalid_argument("Non-finite PLBART tokenizer piece score");
        sp_pieces_[i] = text;
        if (i >= 3) {
            if (text.empty())
                throw std::invalid_argument("Empty PLBART normal piece");
            const auto fairseq_id = static_cast<std::int32_t>(i) + fairseq_offset_;
            if (!normal_vocab_.emplace(text, std::make_pair(fairseq_id, score)).second)
                throw std::invalid_argument("Duplicate PLBART normal piece");
        }
    }

    if (!json.contains("special_tokens") || !json.at("special_tokens").is_array())
        throw std::invalid_argument("PLBART tokenizer requires special_tokens array");
    special_trie_.emplace_back();
    std::unordered_set<std::string> seen_special_text;
    for (const auto& entry : json.at("special_tokens")) {
        if (!entry.is_object() || !entry.contains("token") || !entry.contains("id") ||
            !entry.at("token").is_string() || !entry.at("id").is_number_unsigned())
            throw std::invalid_argument("Invalid PLBART special_tokens entry");
        const auto token = entry.at("token").get<std::string>();
        const auto raw_id = entry.at("id").get<std::uint64_t>();
        if (token.empty() || raw_id >= static_cast<std::uint64_t>(vocab_size_))
            throw std::invalid_argument("Invalid PLBART special token text or ID");
        const auto id = static_cast<std::int32_t>(raw_id);
        if (!seen_special_text.insert(token).second || !special_ids_.insert(id).second)
            throw std::invalid_argument("Duplicate PLBART special token");
        special_id_to_token_.emplace(id, token);

        std::size_t node = 0;
        for (unsigned char byte : token) {
            auto [it, inserted] = special_trie_[node].children.emplace(byte, special_trie_.size());
            if (inserted)
                special_trie_.emplace_back();
            node = it->second;
        }
        special_trie_[node].token_id = id;
    }

    if (!json.contains("suffix_tokens") || !json.at("suffix_tokens").is_array())
        throw std::invalid_argument("PLBART tokenizer requires suffix_tokens array");
    for (const auto& item : json.at("suffix_tokens")) {
        if (!item.is_number_unsigned())
            throw std::invalid_argument("Invalid PLBART suffix token ID");
        const auto raw_id = item.get<std::uint64_t>();
        if (raw_id >= static_cast<std::uint64_t>(vocab_size_))
            throw std::invalid_argument("Out-of-range PLBART suffix token ID");
        suffix_tokens_.push_back(static_cast<std::int32_t>(raw_id));
    }

    for (std::int32_t id = 0; id < vocab_size_; ++id) {
        const bool is_special = special_ids_.count(id) > 0;
        const bool is_normal = id >= fairseq_offset_ + 3 &&
                               static_cast<std::size_t>(id - fairseq_offset_) < sp_pieces_.size();
        if (is_special == is_normal)
            throw std::invalid_argument("PLBART tokenizer must map every vocabulary ID uniquely");
    }
}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::string Tokenizer::normalize_chunk(std::string_view chunk) const {
    if (chunk.empty())
        return {};
    std::string mapped = normalizer_ ? normalizer_->normalize(chunk) : std::string(chunk);

    std::string cleaned;
    cleaned.reserve(mapped.size() + 3);
    if (remove_extra_whitespaces_) {
        bool in_space = true;
        for (char ch : mapped) {
            if (ch == ' ') {
                if (!in_space) {
                    cleaned.push_back(' ');
                    in_space = true;
                }
            } else {
                cleaned.push_back(ch);
                in_space = false;
            }
        }
        while (!cleaned.empty() && cleaned.back() == ' ')
            cleaned.pop_back();
    } else {
        cleaned = std::move(mapped);
    }

    if (cleaned.empty())
        return {};

    std::string out;
    out.reserve(cleaned.size() + 16);
    if (add_dummy_prefix_ && cleaned.front() != ' ') {
        if (escape_whitespaces_)
            out.append(kMetaspace);
        else
            out.push_back(' ');
    }
    for (char ch : cleaned) {
        if (escape_whitespaces_ && ch == ' ')
            out.append(kMetaspace);
        else
            out.push_back(ch);
    }
    return out;
}

void Tokenizer::encode_bpe_chunk(std::string_view chunk, std::size_t max_tokens,
                                 std::vector<std::int32_t>& out) const {
    const std::string normalized = normalize_chunk(chunk);
    if (normalized.empty())
        return;

    struct Symbol {
        std::size_t pos;
        std::size_t len;
        std::size_t prev;
        std::size_t next;
        bool deleted = false;
    };
    constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

    std::vector<Symbol> symbols;
    for (std::size_t pos = 0; pos < normalized.size();) {
        const auto len = std::min(utf8_char_len(normalized, pos), normalized.size() - pos);
        const std::size_t idx = symbols.size();
        symbols.push_back({pos, len, idx == 0 ? kNone : idx - 1, kNone, false});
        if (idx > 0)
            symbols[idx - 1].next = idx;
        pos += len;
    }

    struct Merge {
        float score;
        std::size_t left;
        std::size_t right;
        std::size_t merged_len;
        bool operator<(const Merge& other) const {
            if (score != other.score)
                return score < other.score;
            return left > other.left;
        }
    };

    std::priority_queue<Merge> queue;
    std::string piece_buf;
    const auto maybe_push = [&](std::size_t left, std::size_t right) {
        if (left == kNone || right == kNone || symbols[left].deleted || symbols[right].deleted)
            return;
        const std::size_t merged_len = symbols[left].len + symbols[right].len;
        piece_buf.assign(normalized.data() + symbols[left].pos, merged_len);
        const auto it = normal_vocab_.find(piece_buf);
        if (it != normal_vocab_.end())
            queue.push({it->second.second, left, right, merged_len});
    };

    for (std::size_t i = 0; i + 1 < symbols.size(); ++i)
        maybe_push(i, i + 1);

    while (!queue.empty()) {
        const auto top = queue.top();
        queue.pop();
        if (symbols[top.left].deleted || symbols[top.right].deleted)
            continue;
        if (symbols[top.left].next != top.right)
            continue;
        if (symbols[top.left].len + symbols[top.right].len != top.merged_len)
            continue;

        symbols[top.left].len = top.merged_len;
        symbols[top.right].deleted = true;
        const std::size_t after = symbols[top.right].next;
        symbols[top.left].next = after;
        if (after != kNone)
            symbols[after].prev = top.left;

        maybe_push(symbols[top.left].prev, top.left);
        maybe_push(top.left, after);
    }

    bool prev_unk = false;
    for (std::size_t idx = 0; idx != kNone; idx = symbols[idx].next) {
        if (symbols[idx].deleted)
            continue;
        piece_buf.assign(normalized.data() + symbols[idx].pos, symbols[idx].len);
        const auto it = normal_vocab_.find(piece_buf);
        if (it != normal_vocab_.end()) {
            if (out.size() >= max_tokens)
                throw std::invalid_argument("PLBART input exceeds encoder sequence capacity");
            out.push_back(it->second.first);
            prev_unk = false;
        } else if (!prev_unk) {
            if (out.size() >= max_tokens)
                throw std::invalid_argument("PLBART input exceeds encoder sequence capacity");
            out.push_back(unk_token_id_);
            prev_unk = true;
        }
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t capacity) const {
    if (capacity < suffix_tokens_.size() || capacity == 0)
        throw std::invalid_argument("PLBART encoder capacity is too small");
    const std::size_t max_content_tokens = capacity - suffix_tokens_.size();
    const std::size_t max_input_bytes = capacity > (std::numeric_limits<std::size_t>::max() / 256)
                                            ? std::numeric_limits<std::size_t>::max()
                                            : capacity * 256;
    if (text.size() > max_input_bytes)
        throw std::invalid_argument("PLBART input text exceeds maximum byte budget");

    std::vector<std::int32_t> ids;
    std::size_t chunk_start = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t node = 0;
        std::size_t best_len = 0;
        std::int32_t best_id = -1;
        for (std::size_t i = pos; i < text.size(); ++i) {
            const auto it = special_trie_[node].children.find(static_cast<unsigned char>(text[i]));
            if (it == special_trie_[node].children.end())
                break;
            node = it->second;
            if (special_trie_[node].token_id >= 0) {
                best_len = i - pos + 1;
                best_id = special_trie_[node].token_id;
            }
        }
        if (best_id >= 0) {
            if (pos > chunk_start)
                encode_bpe_chunk(text.substr(chunk_start, pos - chunk_start), max_content_tokens,
                                 ids);
            if (ids.size() >= max_content_tokens)
                throw std::invalid_argument("PLBART input exceeds encoder sequence capacity");
            ids.push_back(best_id);
            pos += best_len;
            chunk_start = pos;
        } else {
            pos += std::min(utf8_char_len(text, pos), text.size() - pos);
        }
    }
    if (chunk_start < text.size())
        encode_bpe_chunk(text.substr(chunk_start), max_content_tokens, ids);

    for (std::int32_t suffix : suffix_tokens_)
        ids.push_back(suffix);
    return ids;
}

std::string Tokenizer::clean_up_tokenization(std::string text) {
    replace_all(text, " .", ".");
    replace_all(text, " ?", "?");
    replace_all(text, " !", "!");
    replace_all(text, " ,", ",");
    replace_all(text, " ' ", "'");
    replace_all(text, " n't", "n't");
    replace_all(text, " 'm", "'m");
    replace_all(text, " 's", "'s");
    replace_all(text, " 've", "'ve");
    replace_all(text, " 're", "'re");
    return text;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids,
                              bool skip_special_tokens) const {
    std::string raw;
    for (std::int32_t id : ids) {
        if (id < 0 || id >= vocab_size_)
            throw std::invalid_argument("PLBART token ID out of vocabulary range");
        if (special_ids_.count(id) > 0) {
            if (!skip_special_tokens)
                raw.append(special_id_to_token_.at(id));
            continue;
        }
        const auto sp_idx = static_cast<std::size_t>(id - fairseq_offset_);
        if (sp_idx < 3 || sp_idx >= sp_pieces_.size())
            throw std::invalid_argument("PLBART token ID has no piece mapping");
        raw.append(sp_pieces_[sp_idx]);
    }

    replace_all(raw, kMetaspace, " ");
    std::size_t start = 0;
    while (start < raw.size() && is_ascii_space(raw[start]))
        ++start;
    std::size_t end = raw.size();
    while (end > start && is_ascii_space(raw[end - 1]))
        --end;
    std::string text = raw.substr(start, end - start);
    if (clean_up_tokenization_spaces_)
        text = clean_up_tokenization(std::move(text));
    return text;
}

} // namespace trtmc::plbart

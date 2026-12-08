/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zaya/runtime/tokenizer.h"

#include "families/zaya/runtime/unique_json.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::zaya {
namespace {

constexpr std::string_view kSpaceMark{"\xE2\x96\x81"};
constexpr std::size_t kMaxTokenBytes = 2048;
constexpr std::size_t kMaxAddedTokens = 16384;
constexpr std::size_t kMaxTableBytes = 64U << 20;

std::int32_t unsigned_integer(const nlohmann::json& value, std::int32_t inclusive_max) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(inclusive_max))
        throw std::invalid_argument("invalid Zaya tokenizer integer");
    return value.get<std::int32_t>();
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
           static_cast<std::uint32_t>(right);
}

bool valid_utf8_sequence(std::string_view data, std::size_t pos, std::size_t& out_len) {
    if (pos >= data.size())
        return false;
    const auto lead = static_cast<unsigned char>(data[pos]);
    std::size_t len = 0;
    if (lead < 0x80)
        len = 1;
    else if ((lead >> 5) == 0x6 && lead >= 0xC2)
        len = 2;
    else if ((lead >> 4) == 0xE)
        len = 3;
    else if ((lead >> 3) == 0x1E && lead <= 0xF4)
        len = 4;
    if (len == 0 || pos + len > data.size())
        return false;
    std::uint32_t code = len == 1 ? lead : (lead & (0x7FU >> len));
    for (std::size_t k = 1; k < len; ++k) {
        const auto cont = static_cast<unsigned char>(data[pos + k]);
        if ((cont >> 6) != 0x2)
            return false;
        code = (code << 6) | (cont & 0x3FU);
    }
    static constexpr std::uint32_t kMinCode[5] = {0, 0, 0x80, 0x800, 0x10000};
    if (code < kMinCode[len] || (code >= 0xD800 && code <= 0xDFFF) || code > 0x10FFFF)
        return false;
    out_len = len;
    return true;
}

bool is_valid_utf8(std::string_view data) {
    for (std::size_t i = 0; i < data.size();) {
        std::size_t len = 0;
        if (!valid_utf8_sequence(data, i, len))
            return false;
        i += len;
    }
    return true;
}

void push_token(std::vector<std::int32_t>& out, std::size_t limit, std::int32_t id) {
    if (out.size() >= limit)
        throw std::invalid_argument("Zaya prefix exceeds its token budget");
    out.push_back(id);
}

struct Trie {
    struct Node {
        std::vector<std::pair<unsigned char, std::int32_t>> children;
        std::int32_t token_id{-1};
    };

    std::vector<Node> nodes{1};

    void insert(std::string_view key, std::int32_t token_id) {
        std::int32_t cur = 0;
        for (const char ch : key) {
            const auto byte = static_cast<unsigned char>(ch);
            auto& edges = nodes[static_cast<std::size_t>(cur)].children;
            auto it = std::lower_bound(
                edges.begin(), edges.end(), byte,
                [](const auto& entry, unsigned char target) { return entry.first < target; });
            if (it == edges.end() || it->first != byte) {
                const auto next_id = static_cast<std::int32_t>(nodes.size());
                edges.insert(it, {byte, next_id});
                nodes.emplace_back();
                cur = next_id;
            } else {
                cur = it->second;
            }
        }
        nodes[static_cast<std::size_t>(cur)].token_id = token_id;
    }

    bool empty() const noexcept { return nodes[0].children.empty(); }

    bool match_longest(std::string_view text, std::size_t start, std::int32_t& out_id,
                       std::size_t& out_len) const noexcept {
        std::int32_t cur = 0;
        std::int32_t best_id = -1;
        std::size_t best_len = 0;
        for (std::size_t i = start; i < text.size(); ++i) {
            const auto byte = static_cast<unsigned char>(text[i]);
            const auto& edges = nodes[static_cast<std::size_t>(cur)].children;
            const auto it = std::lower_bound(
                edges.begin(), edges.end(), byte,
                [](const auto& entry, unsigned char target) { return entry.first < target; });
            if (it == edges.end() || it->first != byte)
                break;
            cur = it->second;
            const auto tid = nodes[static_cast<std::size_t>(cur)].token_id;
            if (tid >= 0) {
                best_id = tid;
                best_len = i - start + 1;
            }
        }
        if (best_id < 0)
            return false;
        out_id = best_id;
        out_len = best_len;
        return true;
    }
};

struct Symbol {
    std::int32_t id;
    std::int32_t prev;
    std::int32_t next;
    bool removed;
};

struct MergeCandidate {
    std::uint32_t rank;
    std::int32_t pos;
    std::int32_t merged_id;
};

struct LaterMerge {
    bool operator()(const MergeCandidate& a, const MergeCandidate& b) const noexcept {
        return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos;
    }
};

bool parse_byte_token(std::string_view token, char& out_byte) {
    if (token.size() != 6 || token.compare(0, 3, "<0x") != 0 || token[5] != '>')
        return false;
    const auto h1 = static_cast<unsigned char>(token[3]);
    const auto h2 = static_cast<unsigned char>(token[4]);
    if (!std::isxdigit(h1) || !std::isxdigit(h2))
        return false;
    auto hex_val = [](unsigned char c) -> int {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'A' && c <= 'F')
            return 10 + (c - 'A');
        return 10 + (c - 'a');
    };
    out_byte = static_cast<char>((hex_val(h1) << 4) | hex_val(h2));
    return true;
}

} // namespace

struct Tokenizer::Tables {
    std::vector<std::string> tokens;
    std::unordered_map<std::string, std::int32_t> vocab;
    std::array<std::int32_t, 256> byte_tokens{};
    std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::int32_t>> merges;
    std::vector<bool> special;
    Trie raw_trie;
    Trie norm_trie;
    std::size_t longest_token_bytes{1};

    Tables(std::string_view serialized, std::int32_t model_vocab) {
        if (serialized.size() > kMaxTableBytes)
            throw std::invalid_argument("Zaya tokenizer tables exceed 64 MiB");
        const auto data = parse_unique_json(serialized);
        if (!data.is_object() || data.size() != 5)
            throw std::invalid_argument("invalid Zaya tokenizer table object");

        const auto& raw_tokens = data.at("tokens");
        if (!raw_tokens.is_array() || raw_tokens.size() < 256 ||
            raw_tokens.size() > static_cast<std::size_t>(model_vocab))
            throw std::invalid_argument("invalid Zaya tokenizer vocabulary size");

        const auto vocab_count = static_cast<std::int32_t>(raw_tokens.size());
        const auto base_vocab_size = unsigned_integer(data.at("base_vocab_size"), vocab_count);
        if (base_vocab_size < 256)
            throw std::invalid_argument("invalid Zaya base vocabulary size");

        tokens.reserve(raw_tokens.size());
        vocab.reserve(static_cast<std::size_t>(base_vocab_size));
        std::unordered_set<std::string> seen_tokens;
        seen_tokens.reserve(raw_tokens.size());
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            if (!raw_tokens[i].is_string())
                throw std::invalid_argument("Zaya tokenizer token must be a string");
            const auto text = raw_tokens[i].get<std::string>();
            if (text.empty() || text.size() > kMaxTokenBytes || !is_valid_utf8(text))
                throw std::invalid_argument("invalid Zaya tokenizer token string");
            if (!seen_tokens.insert(text).second)
                throw std::invalid_argument("duplicate Zaya tokenizer token string");
            if (static_cast<std::int32_t>(i) < base_vocab_size)
                vocab.emplace(text, static_cast<std::int32_t>(i));
            longest_token_bytes = std::max(longest_token_bytes, text.size());
            tokens.push_back(text);
        }

        const auto& raw_bytes = data.at("bytes");
        if (!raw_bytes.is_array() || raw_bytes.size() != 256)
            throw std::invalid_argument("Zaya tokenizer requires 256 byte-fallback IDs");
        std::unordered_set<std::int32_t> byte_id_set;
        byte_id_set.reserve(256);
        for (std::size_t b = 0; b < 256; ++b) {
            const auto id = unsigned_integer(raw_bytes[b], base_vocab_size - 1);
            char decoded_byte = 0;
            if (!parse_byte_token(tokens[static_cast<std::size_t>(id)], decoded_byte) ||
                static_cast<unsigned char>(decoded_byte) != b)
                throw std::invalid_argument("Zaya byte-fallback token ID mismatch");
            byte_tokens[b] = id;
            byte_id_set.insert(id);
        }

        const auto& raw_merges = data.at("merges");
        if (!raw_merges.is_array())
            throw std::invalid_argument("Zaya tokenizer merges must be an array");
        merges.reserve(raw_merges.size());
        std::uint32_t rank = 0;
        for (const auto& entry : raw_merges) {
            if (!entry.is_array() || entry.size() != 3)
                throw std::invalid_argument("invalid Zaya BPE merge entry");
            const auto left = unsigned_integer(entry[0], base_vocab_size - 1);
            const auto right = unsigned_integer(entry[1], base_vocab_size - 1);
            const auto merged = unsigned_integer(entry[2], base_vocab_size - 1);
            if (tokens[static_cast<std::size_t>(merged)] !=
                tokens[static_cast<std::size_t>(left)] + tokens[static_cast<std::size_t>(right)])
                throw std::invalid_argument("Zaya BPE merge result disagrees with operands");
            if (!merges.emplace(pair_key(left, right), std::make_pair(rank++, merged)).second)
                throw std::invalid_argument("duplicate Zaya BPE merge pair");
        }

        const auto& raw_added = data.at("added");
        if (!raw_added.is_array() || raw_added.size() > kMaxAddedTokens)
            throw std::invalid_argument("invalid Zaya added token table");
        special.assign(tokens.size(), false);
        std::unordered_set<std::string> seen_raw;
        std::unordered_set<std::string> seen_norm;
        std::unordered_set<std::int32_t> seen_added_ids;
        std::int32_t extra_added_count = 0;
        for (const auto& entry : raw_added) {
            if (!entry.is_array() || entry.size() != 4 || !entry[0].is_string() ||
                !entry[2].is_boolean() || !entry[3].is_boolean())
                throw std::invalid_argument("invalid Zaya added token entry");
            const auto text = entry[0].get<std::string>();
            const auto id = unsigned_integer(entry[1], vocab_count - 1);
            const bool is_special = entry[2].get<bool>();
            const bool is_normalized = entry[3].get<bool>();
            if (!seen_added_ids.insert(id).second)
                throw std::invalid_argument("duplicate Zaya added token ID");
            if (byte_id_set.count(id) != 0)
                throw std::invalid_argument("Zaya added token cannot claim a byte-fallback ID");
            if (id >= base_vocab_size)
                ++extra_added_count;
            if (text.empty() || text.size() > kMaxTokenBytes || !is_valid_utf8(text))
                throw std::invalid_argument("invalid Zaya added token string");
            const auto& canonical = tokens[static_cast<std::size_t>(id)];
            std::string normalized_canonical;
            if (is_normalized) {
                normalized_canonical.reserve(canonical.size());
                for (const char ch : canonical) {
                    if (ch == ' ')
                        normalized_canonical.append(kSpaceMark);
                    else
                        normalized_canonical.push_back(ch);
                }
            }
            if (is_normalized ? (text != normalized_canonical) : (text != canonical))
                throw std::invalid_argument("Zaya added token text disagrees with vocabulary ID");
            longest_token_bytes = std::max(longest_token_bytes, text.size());
            special[static_cast<std::size_t>(id)] = is_special;
            if (is_normalized) {
                if (!seen_norm.insert(text).second)
                    throw std::invalid_argument("duplicate normalized Zaya added token");
                norm_trie.insert(text, id);
            } else {
                if (!seen_raw.insert(text).second)
                    throw std::invalid_argument("duplicate raw Zaya added token");
                raw_trie.insert(text, id);
            }
        }
        if (extra_added_count != vocab_count - base_vocab_size)
            throw std::invalid_argument("every extra Zaya token ID must have an added entry");
        for (const auto& [key, val] : merges) {
            const auto left = static_cast<std::size_t>(key >> 32);
            const auto right = static_cast<std::size_t>(key & 0xFFFFFFFFULL);
            const auto merged = static_cast<std::size_t>(val.second);
            if (special[left] || special[right] || special[merged])
                throw std::invalid_argument("Zaya BPE merge cannot reference a special token");
        }
    }

    void bpe_segment(std::string_view segment, std::size_t budget,
                     std::vector<std::int32_t>& out) const {
        if (segment.empty())
            return;
        const std::size_t remaining = budget > out.size() ? budget - out.size() : 0;
        if (remaining == 0)
            throw std::invalid_argument("Zaya prefix exceeds its token budget");
        if ((segment.size() - 1) / longest_token_bytes >= remaining)
            throw std::invalid_argument("Zaya BPE piece exceeds the remaining byte budget");

        std::vector<Symbol> symbols;
        symbols.reserve(segment.size());
        for (std::size_t i = 0; i < segment.size();) {
            std::size_t len = 0;
            if (!valid_utf8_sequence(segment, i, len))
                throw std::invalid_argument("Zaya tokenizer input is not valid UTF-8");
            const auto found = vocab.find(std::string(segment.substr(i, len)));
            if (found != vocab.end()) {
                symbols.push_back({found->second, -1, -1, false});
            } else {
                for (std::size_t b = 0; b < len; ++b) {
                    const auto byte = static_cast<unsigned char>(segment[i + b]);
                    symbols.push_back({byte_tokens[byte], -1, -1, false});
                }
            }
            i += len;
        }

        const auto count = static_cast<std::int32_t>(symbols.size());
        for (std::int32_t i = 0; i < count; ++i) {
            symbols[static_cast<std::size_t>(i)].prev = i - 1;
            symbols[static_cast<std::size_t>(i)].next = (i + 1 < count) ? (i + 1) : -1;
        }

        std::priority_queue<MergeCandidate, std::vector<MergeCandidate>, LaterMerge> pq;
        auto push_pair = [&](std::int32_t pos) {
            const auto next = symbols[static_cast<std::size_t>(pos)].next;
            if (next < 0)
                return;
            const auto it = merges.find(pair_key(symbols[static_cast<std::size_t>(pos)].id,
                                                 symbols[static_cast<std::size_t>(next)].id));
            if (it != merges.end())
                pq.push({it->second.first, pos, it->second.second});
        };

        for (std::int32_t i = 0; i + 1 < count; ++i)
            push_pair(i);

        while (!pq.empty()) {
            const auto top = pq.top();
            pq.pop();
            auto& left = symbols[static_cast<std::size_t>(top.pos)];
            if (left.removed || left.next < 0)
                continue;
            auto& right = symbols[static_cast<std::size_t>(left.next)];
            if (right.removed)
                continue;
            const auto it = merges.find(pair_key(left.id, right.id));
            if (it == merges.end() || it->second.second != top.merged_id)
                continue;
            left.id = top.merged_id;
            right.removed = true;
            left.next = right.next;
            if (right.next >= 0)
                symbols[static_cast<std::size_t>(right.next)].prev = top.pos;
            if (left.prev >= 0)
                push_pair(left.prev);
            push_pair(top.pos);
        }

        for (const auto& sym : symbols) {
            if (!sym.removed)
                push_token(out, budget, sym.id);
        }
    }

    void encode_unmatched_raw(std::string_view raw_seg, std::size_t budget,
                              std::vector<std::int32_t>& out) const {
        if (raw_seg.empty())
            return;
        const std::size_t remaining = budget > out.size() ? budget - out.size() : 0;
        if (remaining == 0)
            throw std::invalid_argument("Zaya prefix exceeds its token budget");
        if ((raw_seg.size() - 1) / longest_token_bytes >= remaining)
            throw std::invalid_argument("Zaya BPE piece exceeds the remaining byte budget");

        std::string normalized;
        normalized.reserve(raw_seg.size() + 16);
        for (const char ch : raw_seg) {
            if (ch == ' ')
                normalized.append(kSpaceMark);
            else
                normalized.push_back(ch);
        }

        if (norm_trie.empty()) {
            bpe_segment(normalized, budget, out);
            return;
        }

        std::size_t seg_start = 0;
        for (std::size_t i = 0; i < normalized.size();) {
            std::int32_t match_id = -1;
            std::size_t match_len = 0;
            if (norm_trie.match_longest(normalized, i, match_id, match_len)) {
                if (seg_start < i)
                    bpe_segment(std::string_view(normalized).substr(seg_start, i - seg_start),
                                budget, out);
                push_token(out, budget, match_id);
                i += match_len;
                seg_start = i;
            } else {
                std::size_t cp_len = 0;
                if (!valid_utf8_sequence(normalized, i, cp_len))
                    throw std::invalid_argument("Zaya tokenizer input is not valid UTF-8");
                i += cp_len;
            }
        }
        if (seg_start < normalized.size())
            bpe_segment(std::string_view(normalized).substr(seg_start), budget, out);
    }
};

Tokenizer::Tokenizer(std::string_view tables, std::int32_t vocab, std::int32_t bos)
    : tables_(std::make_unique<Tables>(tables, vocab)), bos_(bos) {
    if (bos < 0 || bos >= vocabulary_size())
        throw std::invalid_argument("Zaya BOS token ID is outside the tokenizer vocabulary");
}

Tokenizer::~Tokenizer() = default;

std::int32_t Tokenizer::vocabulary_size() const noexcept {
    return static_cast<std::int32_t>(tables_->tokens.size());
}

std::vector<std::int32_t> Tokenizer::encode_raw(std::string_view text, std::size_t budget) const {
    const auto& t = *tables_;
    if (!text.empty() && (budget == 0 || (text.size() - 1) / t.longest_token_bytes >= budget))
        throw std::invalid_argument("Zaya prefix exceeds its token budget");
    if (!is_valid_utf8(text))
        throw std::invalid_argument("Zaya tokenizer input is not valid UTF-8");
    std::vector<std::int32_t> ids;
    std::size_t seg_start = 0;
    for (std::size_t i = 0; i < text.size();) {
        std::int32_t match_id = -1;
        std::size_t match_len = 0;
        if (!t.raw_trie.empty() && t.raw_trie.match_longest(text, i, match_id, match_len)) {
            if (seg_start < i)
                t.encode_unmatched_raw(text.substr(seg_start, i - seg_start), budget, ids);
            push_token(ids, budget, match_id);
            i += match_len;
            seg_start = i;
        } else {
            std::size_t cp_len = 0;
            if (!valid_utf8_sequence(text, i, cp_len))
                throw std::invalid_argument("Zaya tokenizer input is not valid UTF-8");
            i += cp_len;
        }
    }
    if (seg_start < text.size())
        t.encode_unmatched_raw(text.substr(seg_start), budget, ids);
    return ids;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    if (budget == 0)
        throw std::invalid_argument("Zaya prefix exceeds its token budget");
    auto raw = encode_raw(text, budget - 1);
    std::vector<std::int32_t> ids;
    ids.reserve(raw.size() + 1);
    ids.push_back(bos_);
    ids.insert(ids.end(), raw.begin(), raw.end());
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    const auto& t = *tables_;
    std::string text;
    std::string pending_bytes;

    auto flush_bytes = [&] {
        if (pending_bytes.empty())
            return;
        if (is_valid_utf8(pending_bytes)) {
            text.append(pending_bytes);
        } else {
            for (std::size_t i = 0; i < pending_bytes.size(); ++i)
                text.append("\xEF\xBF\xBD");
        }
        pending_bytes.clear();
    };

    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= t.tokens.size())
            throw std::invalid_argument("Zaya token ID is outside the tokenizer vocabulary");
        if (t.special[static_cast<std::size_t>(id)])
            continue;
        const auto& token = t.tokens[static_cast<std::size_t>(id)];
        char byte_val = 0;
        if (parse_byte_token(token, byte_val)) {
            pending_bytes.push_back(byte_val);
            continue;
        }
        flush_bytes();
        for (std::size_t i = 0; i < token.size();) {
            if (token.compare(i, kSpaceMark.size(), kSpaceMark) == 0) {
                text.push_back(' ');
                i += kSpaceMark.size();
            } else {
                text.push_back(token[i++]);
            }
        }
    }
    flush_bytes();
    return text;
}

} // namespace trtmc::zaya

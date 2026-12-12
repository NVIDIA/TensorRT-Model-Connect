/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zamba/runtime/tokenizer.h"

#include "families/zamba/runtime/json.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::zamba {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kMetaspace = "\xE2\x96\x81";
constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";

std::uint64_t pack_pair(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
           static_cast<std::uint32_t>(right);
}

bool parse_byte_token(std::string_view token, std::uint8_t& out) {
    if (token.size() != 6 || token.substr(0, 3) != "<0x" || token[5] != '>')
        return false;
    auto hex_digit = [](char ch) -> int {
        if (ch >= '0' && ch <= '9')
            return ch - '0';
        if (ch >= 'A' && ch <= 'F')
            return 10 + (ch - 'A');
        if (ch >= 'a' && ch <= 'f')
            return 10 + (ch - 'a');
        return -1;
    };
    if (token[3] == '+') {
        const int lo = hex_digit(token[4]);
        if (lo < 0)
            return false;
        out = static_cast<std::uint8_t>(lo);
        return true;
    }
    const int hi = hex_digit(token[3]);
    const int lo = hex_digit(token[4]);
    if (hi < 0 || lo < 0)
        return false;
    out = static_cast<std::uint8_t>((hi << 4) | lo);
    return true;
}

std::size_t utf8_sequence_length(std::string_view s, std::size_t pos) {
    const auto b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80)
        return 1;
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        if (pos + 1 >= s.size())
            return 0;
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        return (b1 & 0xC0) == 0x80 ? 2 : 0;
    }
    if (b0 >= 0xE0 && b0 <= 0xEF) {
        if (pos + 2 >= s.size())
            return 0;
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        const auto b2 = static_cast<unsigned char>(s[pos + 2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80)
            return 0;
        if (b0 == 0xE0 && b1 < 0xA0)
            return 0;
        if (b0 == 0xED && b1 >= 0xA0)
            return 0; // Reject UTF-16 surrogates.
        return 3;
    }
    if (b0 >= 0xF0 && b0 <= 0xF4) {
        if (pos + 3 >= s.size())
            return 0;
        const auto b1 = static_cast<unsigned char>(s[pos + 1]);
        const auto b2 = static_cast<unsigned char>(s[pos + 2]);
        const auto b3 = static_cast<unsigned char>(s[pos + 3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80)
            return 0;
        if (b0 == 0xF0 && b1 < 0x90)
            return 0;
        if (b0 == 0xF4 && b1 > 0x8F)
            return 0;
        return 4;
    }
    return 0;
}

bool is_valid_utf8(std::string_view bytes) {
    std::size_t pos = 0;
    while (pos < bytes.size()) {
        const std::size_t len = utf8_sequence_length(bytes, pos);
        if (len == 0)
            return false;
        pos += len;
    }
    return true;
}

std::int32_t require_nonneg_id(const Json& value, std::int32_t limit, const char* label) {
    if (!value.is_number_unsigned())
        throw std::invalid_argument(std::string("Zamba tokenizer expected unsigned integer for ") +
                                    label);
    const auto raw = value.get<std::uint64_t>();
    if (raw >= static_cast<std::uint64_t>(limit))
        throw std::invalid_argument(std::string("Zamba tokenizer ID out of range for ") + label);
    return static_cast<std::int32_t>(raw);
}

void validate_layout(const Json& root) {
    if (!root.is_object())
        throw std::invalid_argument("Zamba tokenizer.json root must be an object");
    if (!root.contains("version") || !root.at("version").is_string() ||
        root.at("version").get<std::string>() != "1.0")
        throw std::invalid_argument("Zamba tokenizer.json requires version 1.0");
    if (!root.contains("truncation") || !root.at("truncation").is_null() ||
        !root.contains("padding") || !root.at("padding").is_null() ||
        !root.contains("pre_tokenizer") || !root.at("pre_tokenizer").is_null())
        throw std::invalid_argument("Unsupported Zamba tokenizer truncation/padding/pre_tokenizer");

    const Json expected_normalizer = Json::parse(
        R"({"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"\u2581"},{"type":"Replace","pattern":{"String":" "},"content":"\u2581"}]})");
    if (!root.contains("normalizer") || root.at("normalizer") != expected_normalizer)
        throw std::invalid_argument("Unsupported Zamba tokenizer normalizer layout");

    const Json expected_decoder = Json::parse(
        R"({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]})");
    if (!root.contains("decoder") || root.at("decoder") != expected_decoder ||
        !root.at("decoder").at("decoders")[3].at("start").is_number_unsigned() ||
        !root.at("decoder").at("decoders")[3].at("stop").is_number_unsigned())
        throw std::invalid_argument("Unsupported Zamba tokenizer decoder layout");

    if (!root.contains("model") || !root.at("model").is_object())
        throw std::invalid_argument("Zamba tokenizer missing model object");
    const auto& model = root.at("model");
    if (!model.contains("type") || model.at("type") != "BPE")
        throw std::invalid_argument("Zamba tokenizer requires BPE model");
    for (const auto* key :
         {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"}) {
        if (!model.contains(key) || !model.at(key).is_null())
            throw std::invalid_argument(std::string("Unsupported Zamba BPE model field: ") + key);
    }
    if (!model.contains("byte_fallback") || !model.at("byte_fallback").is_boolean() ||
        !model.at("byte_fallback").get<bool>() || !model.contains("fuse_unk") ||
        !model.at("fuse_unk").is_boolean() || !model.at("fuse_unk").get<bool>() ||
        !model.contains("ignore_merges") || !model.at("ignore_merges").is_boolean() ||
        model.at("ignore_merges").get<bool>())
        throw std::invalid_argument("Unsupported Zamba BPE model flags");
}

} // namespace

Tokenizer::Tokenizer(std::string_view json_text, std::int32_t model_vocab_size,
                     std::int32_t expected_bos)
    : bos_id_(expected_bos) {
    if (model_vocab_size <= 0)
        throw std::invalid_argument("Zamba model_vocab_size must be positive");
    const Json root = parse_no_duplicates(json_text);
    validate_layout(root);

    const auto& model = root.at("model");
    if (!model.contains("vocab") || !model.at("vocab").is_object() || model.at("vocab").empty())
        throw std::invalid_argument("Zamba tokenizer missing BPE vocab");
    const auto& vocab_obj = model.at("vocab");
    if (vocab_obj.size() > static_cast<std::size_t>(model_vocab_size))
        throw std::invalid_argument("Zamba tokenizer base vocab exceeds model vocabulary");

    const std::size_t base_count = vocab_obj.size();
    id_to_token_.assign(base_count, "");
    std::vector<bool> seen_id(base_count, false);
    base_vocab_.reserve(base_count);
    for (const auto& [token, val] : vocab_obj.items()) {
        if (token.empty())
            throw std::invalid_argument("Zamba tokenizer contains empty vocab token");
        const auto id = require_nonneg_id(val, static_cast<std::int32_t>(base_count), "vocab");
        if (seen_id[static_cast<std::size_t>(id)])
            throw std::invalid_argument("Zamba tokenizer has duplicate base vocab ID");
        seen_id[static_cast<std::size_t>(id)] = true;
        id_to_token_[static_cast<std::size_t>(id)] = token;
        base_vocab_.emplace(token, id);
        max_token_bytes_ = std::max(max_token_bytes_, token.size());
    }

    byte_token_ids_.fill(-1);
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        const auto it = base_vocab_.find(buf);
        if (it == base_vocab_.end())
            throw std::invalid_argument(std::string("Zamba tokenizer missing byte token ") + buf);
        byte_token_ids_[static_cast<std::size_t>(b)] = it->second;
    }

    if (!model.contains("merges") || !model.at("merges").is_array())
        throw std::invalid_argument("Zamba tokenizer missing BPE merges array");
    const auto& merges_arr = model.at("merges");
    merges_.reserve(merges_arr.size());
    int merge_fmt = 0; // 0=unset, 1=string, 2=pair
    std::int32_t rank = 0;
    for (const auto& entry : merges_arr) {
        std::string left;
        std::string right;
        if (entry.is_string()) {
            const auto& s = entry.get_ref<const std::string&>();
            if (s.rfind("#version", 0) == 0)
                continue;
            if (merge_fmt == 2)
                throw std::invalid_argument("Zamba tokenizer mixes string and pair merges");
            merge_fmt = 1;
            const auto sp = s.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= s.size() ||
                s.find(' ', sp + 1) != std::string::npos)
                throw std::invalid_argument("Malformed Zamba BPE string merge");
            left = s.substr(0, sp);
            right = s.substr(sp + 1);
        } else if (entry.is_array() && entry.size() == 2 && entry[0].is_string() &&
                   entry[1].is_string()) {
            if (merge_fmt == 1)
                throw std::invalid_argument("Zamba tokenizer mixes string and pair merges");
            merge_fmt = 2;
            left = entry[0].get<std::string>();
            right = entry[1].get<std::string>();
        } else {
            throw std::invalid_argument("Invalid Zamba BPE merge entry");
        }
        const auto it_l = base_vocab_.find(left);
        const auto it_r = base_vocab_.find(right);
        const auto it_m = base_vocab_.find(left + right);
        if (it_l == base_vocab_.end() || it_r == base_vocab_.end() || it_m == base_vocab_.end())
            throw std::invalid_argument("Zamba BPE merge references token outside vocab");
        const auto key = pack_pair(it_l->second, it_r->second);
        if (!merges_.emplace(key, std::make_pair(rank++, it_m->second)).second)
            throw std::invalid_argument("Duplicate Zamba BPE merge rule");
    }

    if (!root.contains("added_tokens") || !root.at("added_tokens").is_array())
        throw std::invalid_argument("Zamba tokenizer missing added_tokens");
    is_special_.assign(base_count, false);
    added_token_trie_.emplace_back();
    std::unordered_set<std::string> seen_added;
    std::int32_t next_id = static_cast<std::int32_t>(base_count);
    for (const auto& item : root.at("added_tokens")) {
        if (!item.is_object())
            throw std::invalid_argument("Invalid Zamba added_tokens item");
        for (const auto* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
            if (!item.contains(flag) || !item.at(flag).is_boolean() || item.at(flag).get<bool>())
                throw std::invalid_argument(std::string("Unsupported Zamba added_token flag: ") +
                                            flag);
        }
        if (!item.contains("content") || !item.at("content").is_string() ||
            !item.contains("special") || !item.at("special").is_boolean() || !item.contains("id"))
            throw std::invalid_argument("Incomplete Zamba added_token entry");
        const auto content = item.at("content").get<std::string>();
        if (content.empty() || !seen_added.insert(content).second)
            throw std::invalid_argument("Empty or duplicate Zamba added_token");
        const bool special = item.at("special").get<bool>();
        const auto id = require_nonneg_id(item.at("id"), model_vocab_size, "added_token");
        const auto base_it = base_vocab_.find(content);
        if (base_it != base_vocab_.end()) {
            if (id != base_it->second)
                throw std::invalid_argument("Zamba added_token ID disagrees with base vocab");
            is_special_[static_cast<std::size_t>(id)] = special;
        } else {
            if (id != next_id)
                throw std::invalid_argument("Zamba added_token IDs must be contiguous");
            id_to_token_.push_back(content);
            is_special_.push_back(special);
            max_token_bytes_ = std::max(max_token_bytes_, content.size());
            ++next_id;
        }
        index_added_token(content, id);
    }
    build_added_failure_links();
    if (static_cast<std::int32_t>(id_to_token_.size()) > model_vocab_size)
        throw std::invalid_argument("Zamba total vocabulary exceeds model embedding rows");

    token_byte_value_.assign(id_to_token_.size(), -1);
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
        std::uint8_t byte_val = 0;
        if (parse_byte_token(id_to_token_[i], byte_val))
            token_byte_value_[i] = static_cast<std::int16_t>(byte_val);
    }

    // Validate TemplateProcessing post_processor matches expected_bos.
    if (!root.contains("post_processor") || !root.at("post_processor").is_object())
        throw std::invalid_argument("Zamba tokenizer missing post_processor");
    const auto& post = root.at("post_processor");
    if (!post.contains("type") || post.at("type") != "TemplateProcessing" ||
        !post.contains("single") || !post.at("single").is_array() ||
        post.at("single").size() != 2 || !post.contains("special_tokens") ||
        !post.at("special_tokens").is_object())
        throw std::invalid_argument("Unsupported Zamba TemplateProcessing post_processor");
    const auto& single = post.at("single");
    if (!single[0].is_object() || single[0].size() != 1 || !single[0].contains("SpecialToken") ||
        !single[0].at("SpecialToken").is_object() || !single[0].at("SpecialToken").contains("id") ||
        !single[0].at("SpecialToken").at("id").is_string() ||
        !single[0].at("SpecialToken").contains("type_id") ||
        !single[0].at("SpecialToken").at("type_id").is_number_unsigned() ||
        !single[1].is_object() || single[1].size() != 1 || !single[1].contains("Sequence") ||
        !single[1].at("Sequence").is_object() || !single[1].at("Sequence").contains("id") ||
        !single[1].at("Sequence").at("id").is_string() ||
        single[1].at("Sequence").at("id").get<std::string_view>() != "A" ||
        !single[1].at("Sequence").contains("type_id") ||
        !single[1].at("Sequence").at("type_id").is_number_unsigned())
        throw std::invalid_argument("Unsupported Zamba TemplateProcessing single template");
    const auto bos_key = single[0].at("SpecialToken").at("id").get<std::string>();
    const auto& specials = post.at("special_tokens");
    if (!specials.contains(bos_key) || !specials.at(bos_key).is_object() ||
        !specials.at(bos_key).contains("ids") || !specials.at(bos_key).at("ids").is_array() ||
        specials.at(bos_key).at("ids").size() != 1 || !specials.at(bos_key).contains("tokens") ||
        !specials.at(bos_key).at("tokens").is_array() ||
        specials.at(bos_key).at("tokens").size() != 1 ||
        !specials.at(bos_key).at("tokens")[0].is_string() ||
        specials.at(bos_key).at("tokens")[0].get<std::string_view>() != bos_key)
        throw std::invalid_argument("Invalid Zamba post_processor special_tokens BOS entry");
    const auto post_bos =
        require_nonneg_id(specials.at(bos_key).at("ids")[0], vocab_size(), "post_processor BOS");
    if (post_bos != expected_bos || id_to_token_[static_cast<std::size_t>(post_bos)] != bos_key)
        throw std::invalid_argument("Zamba post_processor BOS does not match runtime BOS ID");
}

void Tokenizer::encode_bpe_segment(std::string_view segment, std::vector<std::int32_t>& out,
                                   std::size_t max_tokens) const {
    if (segment.empty())
        return;
    if (out.size() >= max_tokens)
        throw std::invalid_argument("Zamba prompt exceeds the token budget");
    const std::size_t remaining = max_tokens - out.size();
    constexpr std::size_t kMaxSegmentBytes = 1ULL << 20;
    const std::size_t max_seg_bytes = remaining > kMaxSegmentBytes / max_token_bytes_
                                          ? kMaxSegmentBytes
                                          : remaining * max_token_bytes_;
    if (segment.size() > max_seg_bytes)
        throw std::invalid_argument("Zamba prompt exceeds the token budget");

    // Normalizer: Prepend("▁"), then Replace(" " -> "▁").
    std::size_t spaces = 0;
    for (char ch : segment) {
        if (ch == ' ')
            ++spaces;
    }
    const std::size_t norm_size =
        kMetaspace.size() + segment.size() + spaces * (kMetaspace.size() - 1);
    if (norm_size > kMaxSegmentBytes * kMetaspace.size() ||
        norm_size >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("Zamba prompt exceeds the segment size limit");
    std::string normalized;
    normalized.reserve(norm_size);
    normalized.append(kMetaspace);
    for (char ch : segment) {
        if (ch == ' ')
            normalized.append(kMetaspace);
        else
            normalized.push_back(ch);
    }

    // Initial symbols: valid UTF-8 codepoints in vocab, else byte fallback <0xXX>.
    struct Node {
        std::int32_t id;
        std::int32_t prev;
        std::int32_t next;
        std::uint32_t version;
        bool alive;
    };
    std::vector<Node> nodes;
    nodes.reserve(normalized.size());

    std::size_t pos = 0;
    while (pos < normalized.size()) {
        const std::size_t len = utf8_sequence_length(normalized, pos);
        if (len > 0) {
            const std::string piece(normalized.data() + pos, len);
            const auto it = base_vocab_.find(piece);
            if (it != base_vocab_.end()) {
                const auto idx = static_cast<std::int32_t>(nodes.size());
                nodes.push_back({it->second, idx - 1, idx + 1, 0, true});
            } else {
                for (std::size_t k = 0; k < len; ++k) {
                    const auto b = static_cast<unsigned char>(normalized[pos + k]);
                    const auto idx = static_cast<std::int32_t>(nodes.size());
                    nodes.push_back({byte_token_ids_[b], idx - 1, idx + 1, 0, true});
                }
            }
            pos += len;
        } else {
            const auto b = static_cast<unsigned char>(normalized[pos]);
            const auto idx = static_cast<std::int32_t>(nodes.size());
            nodes.push_back({byte_token_ids_[b], idx - 1, idx + 1, 0, true});
            ++pos;
        }
    }
    if (nodes.empty())
        return;
    nodes.back().next = -1;

    struct Candidate {
        std::int32_t rank;
        std::int32_t left;
        std::int32_t right;
        std::uint32_t left_ver;
        std::uint32_t right_ver;
        std::int32_t merged_id;
        bool operator>(const Candidate& other) const {
            if (rank != other.rank)
                return rank > other.rank;
            return left > other.left;
        }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;

    auto push_pair = [&](std::int32_t l, std::int32_t r) {
        if (l < 0 || r < 0)
            return;
        const auto it = merges_.find(pack_pair(nodes[l].id, nodes[r].id));
        if (it != merges_.end()) {
            pq.push(
                {it->second.first, l, r, nodes[l].version, nodes[r].version, it->second.second});
        }
    };

    for (std::int32_t i = 0; i + 1 < static_cast<std::int32_t>(nodes.size()); ++i)
        push_pair(i, i + 1);

    while (!pq.empty()) {
        const Candidate top = pq.top();
        pq.pop();
        if (!nodes[top.left].alive || !nodes[top.right].alive ||
            nodes[top.left].next != top.right || nodes[top.left].version != top.left_ver ||
            nodes[top.right].version != top.right_ver)
            continue;
        nodes[top.left].id = top.merged_id;
        nodes[top.left].version += 1;
        const std::int32_t after = nodes[top.right].next;
        nodes[top.left].next = after;
        if (after >= 0)
            nodes[after].prev = top.left;
        nodes[top.right].alive = false;
        push_pair(nodes[top.left].prev, top.left);
        push_pair(top.left, after);
    }

    for (std::int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (!nodes[cur].alive)
            continue;
        if (out.size() >= max_tokens)
            throw std::invalid_argument("Zamba prompt exceeds the token budget");
        out.push_back(nodes[cur].id);
    }
}

Tokenizer::AddedTokenIndex Tokenizer::find_added_edge(AddedTokenIndex node,
                                                      unsigned char byte) const {
    for (auto child = added_token_trie_[node].first_child; child != 0;
         child = added_token_trie_[child].next_sibling) {
        if (added_token_trie_[child].byte == byte)
            return child;
    }
    return 0;
}

Tokenizer::AddedTokenIndex Tokenizer::advance_added_match(AddedTokenIndex node,
                                                          unsigned char byte) const {
    auto next = find_added_edge(node, byte);
    while (next == 0 && node != 0) {
        node = added_token_trie_[node].failure;
        next = find_added_edge(node, byte);
    }
    return next;
}

void Tokenizer::index_added_token(std::string_view content, std::int32_t id) {
    // The reversed trie finds the longest match *starting* at each input byte.
    AddedTokenIndex node = 0;
    for (auto byte = content.rbegin(); byte != content.rend(); ++byte) {
        const auto value = static_cast<unsigned char>(*byte);
        auto next = find_added_edge(node, value);
        if (next == 0) {
            if (added_token_trie_.size() >= std::numeric_limits<AddedTokenIndex>::max())
                throw std::invalid_argument("Zamba added-token index is too large");
            next = static_cast<AddedTokenIndex>(added_token_trie_.size());
            AddedTokenNode child;
            child.byte = value;
            child.next_sibling = added_token_trie_[node].first_child;
            added_token_trie_.push_back(child);
            added_token_trie_[node].first_child = next;
        }
        node = next;
    }
    added_token_trie_[node].match_id = id;
    max_added_token_bytes_ = std::max(max_added_token_bytes_, content.size());
}

void Tokenizer::build_added_failure_links() {
    std::queue<AddedTokenIndex> pending;
    for (auto node = added_token_trie_[0].first_child; node != 0;
         node = added_token_trie_[node].next_sibling)
        pending.push(node);
    while (!pending.empty()) {
        const auto parent = pending.front();
        pending.pop();
        for (auto node = added_token_trie_[parent].first_child; node != 0;
             node = added_token_trie_[node].next_sibling) {
            auto& child = added_token_trie_[node];
            child.failure = advance_added_match(added_token_trie_[parent].failure, child.byte);
            if (child.match_id < 0)
                child.match_id = added_token_trie_[child.failure].match_id;
            pending.push(node);
        }
    }
}

void Tokenizer::find_added_matches(std::string_view text,
                                   std::vector<std::int32_t>& matches) const {
    // One longest-token lookahead is enough for matches straddling the right edge.
    const auto lookahead = std::min(text.size() - matches.size(), max_added_token_bytes_ - 1);
    AddedTokenIndex node = 0;
    for (auto offset = matches.size() + lookahead; offset != 0;) {
        --offset;
        node = advance_added_match(node, static_cast<unsigned char>(text[offset]));
        if (offset < matches.size())
            matches[offset] = added_token_trie_[node].match_id;
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens,
                                            bool add_special_tokens) const {
    if (max_tokens == 0)
        throw std::invalid_argument("Zamba token budget must be positive");
    // Bound input size before allocating: each token can cover at most max_token_bytes_ bytes.
    const std::size_t max_bytes =
        max_tokens > std::numeric_limits<std::size_t>::max() / max_token_bytes_
            ? std::numeric_limits<std::size_t>::max()
            : max_tokens * max_token_bytes_;
    if (text.size() > max_bytes)
        throw std::invalid_argument("Zamba prompt exceeds the token budget");

    std::vector<std::int32_t> ids;
    if (add_special_tokens) {
        if (ids.size() >= max_tokens)
            throw std::invalid_argument("Zamba prompt exceeds the token budget");
        ids.push_back(bos_id_);
    }

    // Split text around added_tokens (leftmost, longest-first at each position).
    constexpr std::size_t kMaxSpanBytes = 1ULL << 20;
    constexpr std::size_t kMinMatchWindow = 1ULL << 16;
    std::vector<std::int32_t> matches;
    std::size_t matches_start = 0;
    std::size_t cursor = 0;
    std::size_t seg_start = 0;
    while (cursor < text.size()) {
        const std::size_t remaining = max_tokens > ids.size() ? max_tokens - ids.size() : 0;
        const std::size_t span_cap = remaining > kMaxSpanBytes / max_token_bytes_
                                         ? kMaxSpanBytes
                                         : remaining * max_token_bytes_;
        if (cursor - seg_start > span_cap)
            throw std::invalid_argument("Zamba prompt exceeds the token budget");
        // Windows are at least as long as the lookahead, so total scanning
        // stays linear without a match table covering the entire input.
        if (max_added_token_bytes_ != 0 && cursor - matches_start >= matches.size()) {
            matches_start = cursor;
            matches.resize(
                std::min(text.size() - cursor, std::max(kMinMatchWindow, max_added_token_bytes_)));
            find_added_matches(text.substr(cursor), matches);
        }
        const auto matched_id = matches.empty() ? -1 : matches[cursor - matches_start];
        if (matched_id >= 0) {
            if (cursor > seg_start)
                encode_bpe_segment(text.substr(seg_start, cursor - seg_start), ids, max_tokens);
            if (ids.size() >= max_tokens)
                throw std::invalid_argument("Zamba prompt exceeds the token budget");
            ids.push_back(matched_id);
            cursor += id_to_token_[static_cast<std::size_t>(matched_id)].size();
            seg_start = cursor;
        } else {
            ++cursor;
        }
    }
    if (seg_start < text.size())
        encode_bpe_segment(text.substr(seg_start), ids, max_tokens);
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids,
                              bool skip_special_tokens) const {
    std::string fused;
    std::string byte_run;
    auto flush_bytes = [&] {
        if (byte_run.empty())
            return;
        if (is_valid_utf8(byte_run)) {
            fused.append(byte_run);
        } else {
            for (std::size_t i = 0; i < byte_run.size(); ++i)
                fused.append(kReplacementChar);
        }
        byte_run.clear();
    };

    for (const std::int32_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size())
            throw std::out_of_range("Zamba token ID out of tokenizer vocabulary range");
        const auto uid = static_cast<std::size_t>(id);
        if (skip_special_tokens && is_special_[uid])
            continue;
        if (token_byte_value_[uid] >= 0) {
            byte_run.push_back(static_cast<char>(token_byte_value_[uid]));
            continue;
        }
        flush_bytes();
        // Decoder step 1: Replace("▁" -> " ").
        const auto& piece = id_to_token_[uid];
        std::size_t pos = 0;
        while (pos < piece.size()) {
            const auto found = piece.find(kMetaspace, pos);
            if (found == std::string::npos) {
                fused.append(piece, pos, piece.size() - pos);
                break;
            }
            fused.append(piece, pos, found - pos);
            fused.push_back(' ');
            pos = found + kMetaspace.size();
        }
    }
    flush_bytes();

    // Decoder step 4: Strip(content=" ", start=1, stop=0).
    if (!fused.empty() && fused.front() == ' ')
        fused.erase(fused.begin());
    return fused;
}

} // namespace trtmc::zamba

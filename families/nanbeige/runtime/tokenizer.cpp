/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/nanbeige/runtime/tokenizer.h"

#include "families/nanbeige/runtime/json.h"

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

namespace trtmc::nanbeige {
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
            return 0;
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
        throw std::invalid_argument(
            std::string("Nanbeige tokenizer expected unsigned integer for ") + label);
    const auto raw = value.get<std::uint64_t>();
    if (raw >= static_cast<std::uint64_t>(limit))
        throw std::invalid_argument(std::string("Nanbeige tokenizer ID out of range for ") + label);
    return static_cast<std::int32_t>(raw);
}

void validate_layout(const Json& root) {
    if (!root.is_object())
        throw std::invalid_argument("Nanbeige tokenizer.json root must be an object");
    if (!root.contains("version") || !root.at("version").is_string() ||
        root.at("version").get<std::string>() != "1.0")
        throw std::invalid_argument("Nanbeige tokenizer.json requires version 1.0");
    if (!root.contains("truncation") || !root.at("truncation").is_null() ||
        !root.contains("padding") || !root.at("padding").is_null() ||
        !root.contains("normalizer") || !root.at("normalizer").is_null())
        throw std::invalid_argument("Unsupported Nanbeige tokenizer truncation/padding/normalizer");

    const Json expected_pre_tokenizer = Json::parse(
        R"({"type":"Metaspace","replacement":"\u2581","prepend_scheme":"first","split":false})");
    if (!root.contains("pre_tokenizer") || root.at("pre_tokenizer") != expected_pre_tokenizer ||
        !root.at("pre_tokenizer").at("split").is_boolean())
        throw std::invalid_argument("Unsupported Nanbeige tokenizer pre_tokenizer layout");

    const Json expected_decoder = Json::parse(
        R"({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]})");
    if (!root.contains("decoder") || root.at("decoder") != expected_decoder ||
        !root.at("decoder").at("decoders")[3].at("start").is_number_unsigned() ||
        !root.at("decoder").at("decoders")[3].at("stop").is_number_unsigned())
        throw std::invalid_argument("Unsupported Nanbeige tokenizer decoder layout");

    if (!root.contains("model") || !root.at("model").is_object())
        throw std::invalid_argument("Nanbeige tokenizer missing model object");
    const auto& model = root.at("model");
    if (!model.contains("type") || model.at("type") != "BPE")
        throw std::invalid_argument("Nanbeige tokenizer requires BPE model");
    for (const auto* key : {"dropout", "continuing_subword_prefix", "end_of_word_suffix"}) {
        if (!model.contains(key) || !model.at(key).is_null())
            throw std::invalid_argument(std::string("Unsupported Nanbeige BPE model field: ") +
                                        key);
    }
    if (!model.contains("unk_token") ||
        (!model.at("unk_token").is_null() &&
         (!model.at("unk_token").is_string() || model.at("unk_token").get<std::string>().empty())))
        throw std::invalid_argument("Unsupported Nanbeige BPE unk_token field");
    if (!model.contains("byte_fallback") || !model.at("byte_fallback").is_boolean() ||
        !model.at("byte_fallback").get<bool>() || !model.contains("fuse_unk") ||
        !model.at("fuse_unk").is_boolean() || !model.contains("ignore_merges") ||
        !model.at("ignore_merges").is_boolean() || model.at("ignore_merges").get<bool>())
        throw std::invalid_argument("Unsupported Nanbeige BPE model flags");
}

} // namespace

void Tokenizer::AddedMatcher::add(std::string content, std::int32_t id) {
    if (!content.empty())
        pending.emplace_back(std::move(content), id);
}

std::int32_t Tokenizer::AddedMatcher::step(std::int32_t state, unsigned char byte) const noexcept {
    while (true) {
        if (state == 0)
            return root_next[byte];
        const auto& node = nodes[static_cast<std::size_t>(state)];
        auto begin = edges.begin() + static_cast<std::ptrdiff_t>(node.edge_begin);
        auto end = edges.begin() + static_cast<std::ptrdiff_t>(node.edge_end);
        auto it = std::lower_bound(begin, end, byte,
                                   [](const Edge& e, unsigned char b) { return e.byte < b; });
        if (it != end && it->byte == byte)
            return it->next;
        state = node.fail;
    }
}

void Tokenizer::AddedMatcher::compile() {
    root_next.fill(0);
    nodes.clear();
    edges.clear();
    nodes.emplace_back();
    if (pending.empty())
        return;

    // Build flat CSR trie using a temporary adjacency list bounded by the pre-checked byte budget.
    std::vector<std::vector<Edge>> tmp_edges(1);
    for (const auto& [content, id] : pending) {
        std::int32_t cur = 0;
        for (std::size_t i = 0; i < content.size(); ++i) {
            const auto byte = static_cast<unsigned char>(content[i]);
            if (cur == 0) {
                if (root_next[byte] == 0) {
                    const auto next = static_cast<std::int32_t>(nodes.size());
                    root_next[byte] = next;
                    nodes.emplace_back();
                    nodes.back().depth = 1;
                    tmp_edges.emplace_back();
                }
                cur = root_next[byte];
            } else {
                auto& list = tmp_edges[static_cast<std::size_t>(cur)];
                auto it = std::find_if(list.begin(), list.end(),
                                       [byte](const Edge& e) { return e.byte == byte; });
                if (it == list.end()) {
                    const auto next = static_cast<std::int32_t>(nodes.size());
                    list.push_back({byte, next});
                    nodes.emplace_back();
                    nodes.back().depth = static_cast<std::uint32_t>(i + 1);
                    tmp_edges.emplace_back();
                    cur = next;
                } else {
                    cur = it->next;
                }
            }
        }
        auto& leaf = nodes[static_cast<std::size_t>(cur)];
        leaf.out_id = id;
        leaf.out_len = static_cast<std::uint32_t>(content.size());
    }
    pending.clear();
    pending.shrink_to_fit();

    // Flatten edges into a single contiguous CSR buffer with sorted bytes per node.
    std::size_t total_edges = 0;
    for (const auto& list : tmp_edges)
        total_edges += list.size();
    edges.reserve(total_edges);
    for (std::size_t u = 0; u < nodes.size(); ++u) {
        auto& list = tmp_edges[u];
        std::sort(list.begin(), list.end(),
                  [](const Edge& a, const Edge& b) { return a.byte < b.byte; });
        nodes[u].edge_begin = static_cast<std::uint32_t>(edges.size());
        edges.insert(edges.end(), list.begin(), list.end());
        nodes[u].edge_end = static_cast<std::uint32_t>(edges.size());
    }

    // BFS to compute Aho-Corasick failure links and longest-ending-match output summary.
    std::vector<std::int32_t> queue;
    queue.reserve(nodes.size());
    for (int b = 0; b < 256; ++b) {
        if (root_next[static_cast<std::size_t>(b)] != 0)
            queue.push_back(root_next[static_cast<std::size_t>(b)]);
    }
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::int32_t u = queue[head];
        const auto& unode = nodes[static_cast<std::size_t>(u)];
        for (std::uint32_t ei = unode.edge_begin; ei < unode.edge_end; ++ei) {
            const Edge e = edges[ei];
            const std::int32_t f = step(unode.fail, e.byte);
            auto& child = nodes[static_cast<std::size_t>(e.next)];
            child.fail = f;
            const auto& fnode = nodes[static_cast<std::size_t>(f)];
            if (child.out_len < fnode.out_len) {
                child.out_id = fnode.out_id;
                child.out_len = fnode.out_len;
            }
            queue.push_back(e.next);
        }
    }
}

bool Tokenizer::AddedMatcher::find_leftmost_longest(std::string_view view, std::size_t from,
                                                    std::size_t& match_pos, std::size_t& match_len,
                                                    std::int32_t& match_id) const noexcept {
    if (nodes.size() <= 1 || from >= view.size())
        return false;
    std::int32_t state = 0;
    bool has_match = false;
    std::size_t best_start = 0;
    std::size_t best_len = 0;
    std::int32_t best_id = -1;

    for (std::size_t i = from; i < view.size(); ++i) {
        const std::int32_t next = step(state, static_cast<unsigned char>(view[i]));
        if (has_match && static_cast<std::size_t>(nodes[static_cast<std::size_t>(next)].depth) <
                             (i + 1) - best_start) {
            break;
        }
        state = next;
        const auto& node = nodes[static_cast<std::size_t>(state)];
        if (node.out_id >= 0) {
            const std::size_t len = node.out_len;
            const std::size_t start = (i + 1) - len;
            if (!has_match || start < best_start || (start == best_start && len > best_len)) {
                has_match = true;
                best_start = start;
                best_len = len;
                best_id = node.out_id;
            }
        }
    }
    if (!has_match)
        return false;
    match_pos = best_start;
    match_len = best_len;
    match_id = best_id;
    return true;
}

Tokenizer::Tokenizer(std::string_view json_text, std::int32_t model_vocab_size,
                     std::int32_t expected_bos)
    : model_vocab_size_(model_vocab_size), bos_id_(expected_bos) {
    if (model_vocab_size <= 0)
        throw std::invalid_argument("Nanbeige model_vocab_size must be positive");
    const Json root = parse_no_duplicates(json_text);
    validate_layout(root);

    const auto& model = root.at("model");
    if (!model.contains("vocab") || !model.at("vocab").is_object() || model.at("vocab").empty())
        throw std::invalid_argument("Nanbeige tokenizer missing BPE vocab");
    const auto& vocab_obj = model.at("vocab");
    if (vocab_obj.size() > static_cast<std::size_t>(model_vocab_size))
        throw std::invalid_argument("Nanbeige tokenizer base vocab exceeds model vocabulary");

    const std::size_t base_count = vocab_obj.size();
    id_to_token_.assign(base_count, "");
    std::vector<bool> seen_id(base_count, false);
    base_vocab_.reserve(base_count);
    for (const auto& [token, val] : vocab_obj.items()) {
        if (token.empty())
            throw std::invalid_argument("Nanbeige tokenizer contains empty vocab token");
        const auto id = require_nonneg_id(val, static_cast<std::int32_t>(base_count), "vocab");
        if (seen_id[static_cast<std::size_t>(id)])
            throw std::invalid_argument("Nanbeige tokenizer has duplicate base vocab ID");
        seen_id[static_cast<std::size_t>(id)] = true;
        id_to_token_[static_cast<std::size_t>(id)] = token;
        base_vocab_.emplace(token, id);
        max_token_bytes_ = std::max(max_token_bytes_, token.size());
    }

    if (model.at("unk_token").is_string() &&
        base_vocab_.find(model.at("unk_token").get<std::string>()) == base_vocab_.end())
        throw std::invalid_argument("Nanbeige BPE unk_token is missing from vocab");

    byte_token_ids_.fill(-1);
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        const auto it = base_vocab_.find(buf);
        if (it == base_vocab_.end())
            throw std::invalid_argument(std::string("Nanbeige tokenizer missing byte token ") +
                                        buf);
        byte_token_ids_[static_cast<std::size_t>(b)] = it->second;
    }

    if (!model.contains("merges") || !model.at("merges").is_array())
        throw std::invalid_argument("Nanbeige tokenizer missing BPE merges");
    const auto& merges_arr = model.at("merges");
    merges_.reserve(merges_arr.size());
    int merge_format = 0; // 1 = string, 2 = array
    std::int32_t rank = 0;
    for (const auto& entry : merges_arr) {
        std::string left;
        std::string right;
        if (entry.is_string()) {
            const auto line = entry.get<std::string>();
            if (line.rfind("#version", 0) == 0)
                continue;
            if (merge_format == 2)
                throw std::invalid_argument("Nanbeige BPE merges mix string and pair formats");
            merge_format = 1;
            const auto space = line.find(' ');
            if (space == std::string::npos || line.find(' ', space + 1) != std::string::npos)
                throw std::invalid_argument("Invalid Nanbeige BPE merge entry");
            left = line.substr(0, space);
            right = line.substr(space + 1);
        } else if (entry.is_array() && entry.size() == 2 && entry[0].is_string() &&
                   entry[1].is_string()) {
            if (merge_format == 1)
                throw std::invalid_argument("Nanbeige BPE merges mix string and pair formats");
            merge_format = 2;
            left = entry[0].get<std::string>();
            right = entry[1].get<std::string>();
        } else {
            throw std::invalid_argument("Invalid Nanbeige BPE merge entry");
        }
        const auto left_it = base_vocab_.find(left);
        const auto right_it = base_vocab_.find(right);
        const auto merged_it = base_vocab_.find(left + right);
        if (left_it == base_vocab_.end() || right_it == base_vocab_.end() ||
            merged_it == base_vocab_.end())
            throw std::invalid_argument("Nanbeige BPE merge references unknown token");
        const auto key = pack_pair(left_it->second, right_it->second);
        if (!merges_.emplace(key, std::make_pair(rank, merged_it->second)).second)
            throw std::invalid_argument("Duplicate Nanbeige BPE merge");
        if (rank == std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("Nanbeige BPE merge table exceeds int32 rank range");
        ++rank;
    }

    if (!root.contains("added_tokens") || !root.at("added_tokens").is_array())
        throw std::invalid_argument("Nanbeige tokenizer missing added_tokens");
    is_special_.assign(base_count, false);
    std::unordered_set<std::string> seen_added;
    std::unordered_map<std::string, std::int32_t> all_tokens = base_vocab_;
    constexpr std::size_t kMaxSingleAddedBytes = 256;
    constexpr std::size_t kMaxTotalAddedBytes = 1ULL << 20;
    std::size_t total_added_bytes = 0;
    for (const auto& item : root.at("added_tokens")) {
        if (!item.is_object())
            throw std::invalid_argument("Invalid Nanbeige added_tokens entry");
        for (const auto* flag : {"single_word", "lstrip", "rstrip"}) {
            if (!item.contains(flag) || !item.at(flag).is_boolean() || item.at(flag).get<bool>())
                throw std::invalid_argument("Unsupported Nanbeige added-token matching flag");
        }
        if (!item.contains("normalized") || !item.at("normalized").is_boolean())
            throw std::invalid_argument("Invalid Nanbeige added-token normalized flag");
        if (!item.contains("content") || !item.at("content").is_string() ||
            !item.contains("special") || !item.at("special").is_boolean() || !item.contains("id"))
            throw std::invalid_argument("Invalid Nanbeige added_tokens fields");
        const auto content = item.at("content").get<std::string>();
        const bool normalized = item.at("normalized").get<bool>();
        const bool special = item.at("special").get<bool>();
        if (content.empty() || !seen_added.insert(content).second)
            throw std::invalid_argument("Empty or duplicate Nanbeige added token");
        if (content.size() > kMaxSingleAddedBytes)
            throw std::invalid_argument("Nanbeige added token exceeds maximum byte length");
        total_added_bytes += content.size();
        if (total_added_bytes > kMaxTotalAddedBytes)
            throw std::invalid_argument("Nanbeige added_tokens exceed total byte budget");
        const auto id = require_nonneg_id(item.at("id"), model_vocab_size, "added_token");
        const auto existing = base_vocab_.find(content);
        if (existing != base_vocab_.end()) {
            if (existing->second != id)
                throw std::invalid_argument("Nanbeige added token ID conflicts with base vocab");
            is_special_[static_cast<std::size_t>(id)] = special;
        } else {
            if (static_cast<std::size_t>(id) != id_to_token_.size())
                throw std::invalid_argument("Noncontiguous Nanbeige added token ID");
            id_to_token_.push_back(content);
            is_special_.push_back(special);
            all_tokens.emplace(content, id);
            max_token_bytes_ = std::max(max_token_bytes_, content.size());
        }
        if (normalized)
            normalized_matcher_.add(content, id);
        else
            non_normalized_matcher_.add(content, id);
    }

    non_normalized_matcher_.compile();
    normalized_matcher_.compile();

    if (expected_bos < 0 || static_cast<std::size_t>(expected_bos) >= id_to_token_.size())
        throw std::invalid_argument("Nanbeige expected BOS ID is outside tokenizer vocabulary");

    if (!root.contains("post_processor") || !root.at("post_processor").is_object())
        throw std::invalid_argument("Nanbeige tokenizer missing post_processor");
    const auto& post = root.at("post_processor");
    if (!post.contains("type") || post.at("type") != "TemplateProcessing" ||
        !post.contains("single") || !post.at("single").is_array() ||
        post.at("single").size() != 2 || !post.contains("special_tokens") ||
        !post.at("special_tokens").is_object())
        throw std::invalid_argument("Unsupported Nanbeige post_processor");
    const auto& specials = post.at("special_tokens");
    for (auto it = specials.begin(); it != specials.end(); ++it) {
        const auto& spec = it.value();
        if (!spec.is_object() || !spec.contains("id") || !spec.at("id").is_string() ||
            spec.at("id").get<std::string>() != it.key() || !spec.contains("ids") ||
            !spec.at("ids").is_array() || spec.at("ids").empty() || !spec.contains("tokens") ||
            !spec.at("tokens").is_array() || spec.at("ids").size() != spec.at("tokens").size())
            throw std::invalid_argument("Invalid Nanbeige post_processor special_tokens entry");
        for (const auto& tid : spec.at("ids"))
            (void)require_nonneg_id(tid, model_vocab_size, "post_processor special_token id");
        for (const auto& tstr : spec.at("tokens")) {
            if (!tstr.is_string())
                throw std::invalid_argument("Invalid Nanbeige post_processor special_token string");
        }
    }
    auto check_template_piece = [&](const Json& piece) {
        if (!piece.is_object() || piece.size() != 1)
            throw std::invalid_argument("Unsupported Nanbeige TemplateProcessing entry");
        const auto it = piece.begin();
        const std::string& kind = it.key();
        const auto& entry = it.value();
        if ((kind != "SpecialToken" && kind != "Sequence") || !entry.is_object() ||
            !entry.contains("id") || !entry.at("id").is_string() || !entry.contains("type_id") ||
            !entry.at("type_id").is_number_unsigned() ||
            entry.at("type_id").get<std::uint64_t>() >
                static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
            throw std::invalid_argument("Unsupported Nanbeige TemplateProcessing entry");
        const auto piece_id = entry.at("id").get<std::string>();
        if (kind == "Sequence") {
            if (piece_id != "A" && piece_id != "B")
                throw std::invalid_argument("Unsupported Nanbeige TemplateProcessing Sequence id");
        } else if (!specials.contains(piece_id)) {
            throw std::invalid_argument("Unknown Nanbeige TemplateProcessing SpecialToken id");
        }
    };
    const auto& s0 = post.at("single")[0];
    const auto& s1 = post.at("single")[1];
    check_template_piece(s0);
    check_template_piece(s1);
    if (!s0.contains("SpecialToken") || !s1.contains("Sequence") ||
        s1.at("Sequence").at("id") != "A")
        throw std::invalid_argument("Unsupported Nanbeige TemplateProcessing single template");
    if (post.contains("pair") && !post.at("pair").is_null()) {
        if (!post.at("pair").is_array())
            throw std::invalid_argument("Unsupported Nanbeige TemplateProcessing pair template");
        for (const auto& piece : post.at("pair"))
            check_template_piece(piece);
    }
    const auto bos_key = s0.at("SpecialToken").at("id").get<std::string>();
    const auto& bos_spec = specials.at(bos_key);
    if (bos_spec.at("ids").size() != 1 ||
        bos_spec.at("ids")[0].get<std::uint64_t>() != static_cast<std::uint64_t>(expected_bos) ||
        bos_spec.at("tokens")[0].get<std::string>() != bos_key)
        throw std::invalid_argument("Nanbeige post_processor BOS does not match runtime config");
    const auto bos_tok_it = all_tokens.find(bos_key);
    if (bos_tok_it == all_tokens.end() || bos_tok_it->second != expected_bos)
        throw std::invalid_argument("Nanbeige post_processor BOS token does not match vocab ID");

    token_byte_value_.assign(id_to_token_.size(), -1);
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
        std::uint8_t byte_val = 0;
        if (parse_byte_token(id_to_token_[i], byte_val))
            token_byte_value_[i] = static_cast<std::int16_t>(byte_val);
    }
}

void Tokenizer::encode_bpe_segment(std::string_view segment, std::vector<std::int32_t>& out,
                                   std::size_t max_tokens, bool is_first_segment) const {
    if (segment.empty())
        return;
    constexpr std::size_t kMaxSegmentBytes = 1ULL << 20;
    const std::size_t remaining = max_tokens > out.size() ? max_tokens - out.size() : 0;
    const std::size_t max_seg_bytes = remaining > kMaxSegmentBytes / max_token_bytes_
                                          ? kMaxSegmentBytes
                                          : remaining * max_token_bytes_;
    if (segment.size() > max_seg_bytes)
        throw std::invalid_argument("Nanbeige prompt exceeds the token budget");

    // Pre-tokenizer: Metaspace(replacement="▁", prepend_scheme="first", split=false).
    // Replace every ASCII space with "▁", and prepend "▁" only on the first segment
    // when it does not already begin with " " or "▁".
    std::size_t spaces = 0;
    for (char ch : segment) {
        if (ch == ' ')
            ++spaces;
    }
    const bool already_has_leading_meta =
        segment[0] == ' ' ||
        (segment.size() >= kMetaspace.size() && segment.substr(0, kMetaspace.size()) == kMetaspace);
    const bool prepend = is_first_segment && !already_has_leading_meta;
    const std::size_t norm_size =
        (prepend ? kMetaspace.size() : 0) + segment.size() + spaces * (kMetaspace.size() - 1);
    if (norm_size > kMaxSegmentBytes * kMetaspace.size() ||
        norm_size >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("Nanbeige prompt exceeds the segment size limit");
    std::string normalized;
    normalized.reserve(norm_size);
    if (prepend)
        normalized.append(kMetaspace);
    for (char ch : segment) {
        if (ch == ' ')
            normalized.append(kMetaspace);
        else
            normalized.push_back(ch);
    }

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
            throw std::invalid_argument("Nanbeige prompt exceeds the token budget");
        out.push_back(nodes[cur].id);
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens,
                                            bool add_special_tokens) const {
    if (max_tokens == 0)
        throw std::invalid_argument("Nanbeige token budget must be positive");
    const std::size_t max_bytes =
        max_tokens > std::numeric_limits<std::size_t>::max() / max_token_bytes_
            ? std::numeric_limits<std::size_t>::max()
            : max_tokens * max_token_bytes_;
    if (text.size() > max_bytes)
        throw std::invalid_argument("Nanbeige prompt exceeds the token budget");

    std::vector<std::int32_t> ids;
    if (add_special_tokens) {
        if (ids.size() >= max_tokens)
            throw std::invalid_argument("Nanbeige prompt exceeds the token budget");
        ids.push_back(bos_id_);
    }

    constexpr std::size_t kMaxSpanBytes = 1ULL << 20;
    auto check_span_cap = [&](std::size_t span_len) {
        const std::size_t remaining = max_tokens > ids.size() ? max_tokens - ids.size() : 0;
        const std::size_t span_cap = remaining > kMaxSpanBytes / max_token_bytes_
                                         ? kMaxSpanBytes
                                         : remaining * max_token_bytes_;
        if (span_len > span_cap)
            throw std::invalid_argument("Nanbeige prompt exceeds the token budget");
    };

    // Pass 2 on each unmatched non-normalized span: match normalized added tokens, then BPE.
    auto encode_normalized_span = [&](std::string_view span, bool span_at_start) {
        std::size_t seg_start = 0;
        std::size_t match_pos = 0;
        std::size_t match_len = 0;
        std::int32_t match_id = -1;
        while (normalized_matcher_.find_leftmost_longest(span, seg_start, match_pos, match_len,
                                                         match_id)) {
            check_span_cap(match_pos - seg_start);
            if (match_pos > seg_start)
                encode_bpe_segment(span.substr(seg_start, match_pos - seg_start), ids, max_tokens,
                                   span_at_start && seg_start == 0);
            if (ids.size() >= max_tokens)
                throw std::invalid_argument("Nanbeige prompt exceeds the token budget");
            ids.push_back(match_id);
            seg_start = match_pos + match_len;
        }
        if (seg_start < span.size()) {
            check_span_cap(span.size() - seg_start);
            encode_bpe_segment(span.substr(seg_start), ids, max_tokens,
                               span_at_start && seg_start == 0);
        }
    };

    // Pass 1: extract non-normalized added tokens first (HF AddedVocabulary precedence).
    std::size_t seg_start = 0;
    std::size_t match_pos = 0;
    std::size_t match_len = 0;
    std::int32_t match_id = -1;
    while (non_normalized_matcher_.find_leftmost_longest(text, seg_start, match_pos, match_len,
                                                         match_id)) {
        check_span_cap(match_pos - seg_start);
        if (match_pos > seg_start)
            encode_normalized_span(text.substr(seg_start, match_pos - seg_start), seg_start == 0);
        if (ids.size() >= max_tokens)
            throw std::invalid_argument("Nanbeige prompt exceeds the token budget");
        ids.push_back(match_id);
        seg_start = match_pos + match_len;
    }
    if (seg_start < text.size()) {
        check_span_cap(text.size() - seg_start);
        encode_normalized_span(text.substr(seg_start), seg_start == 0);
    }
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
        if (id < 0 || id >= model_vocab_size_)
            throw std::out_of_range("Nanbeige token ID out of model vocabulary range");
        const auto uid = static_cast<std::size_t>(id);
        if (uid >= id_to_token_.size())
            continue; // Padding rows above tokenizer vocab decode to empty string.
        if (skip_special_tokens && is_special_[uid])
            continue;
        if (token_byte_value_[uid] >= 0) {
            byte_run.push_back(static_cast<char>(token_byte_value_[uid]));
            continue;
        }
        flush_bytes();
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

    if (!fused.empty() && fused.front() == ' ')
        fused.erase(fused.begin());
    return fused;
}

} // namespace trtmc::nanbeige

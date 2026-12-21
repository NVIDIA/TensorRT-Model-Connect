/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Exact SentencePiece-style BPE tokenizer for Aria's tokenizer.json:
// - Added tokens (special and non-special, all normalized=false) matched leftmost-longest on raw
//   text before normalization.
// - Each non-added segment normalized with Prepend("▁") then Replace(" ", "▁"), split into UTF-8
//   characters with <0xXX> byte fallback, and merged via a priority-queue BPE merge (O(N log N)).
// - Decoding applies Replace("▁", " "), ByteFallback, Fuse (UTF-8 lossy), and Strip(" ", 1, 0).

#include "families/aria/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::aria {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kSpace = "\xE2\x96\x81";       // U+2581 LOWER ONE EIGHTH BLOCK
constexpr std::string_view kReplacement = "\xEF\xBF\xBD"; // U+FFFD REPLACEMENT CHARACTER
constexpr std::size_t kMaxVocabSize = 512000;
constexpr std::size_t kMaxMerges = 1000000;

constexpr std::string_view kExpectedNormalizer = R"({
  "type":"Sequence",
  "normalizers":[
    {"type":"Prepend","prepend":"\u2581"},
    {"type":"Replace","pattern":{"String":" "},"content":"\u2581"}
  ]
})";

constexpr std::string_view kExpectedDecoder = R"({
  "type":"Sequence",
  "decoders":[
    {"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
    {"type":"ByteFallback"},
    {"type":"Fuse"},
    {"type":"Strip","content":" ","start":1,"stop":0}
  ]
})";

constexpr std::string_view kExpectedPostSingle = R"([{"Sequence":{"id":"A","type_id":0}}])";

bool matches_json(const Json& actual, const Json& expected) {
    return actual.dump() == expected.dump();
}

int32_t checked_id(const Json& item, std::size_t upper_bound) {
    if (!item.is_number_unsigned())
        throw std::invalid_argument("Aria tokenizer ID must be an unsigned integer");
    const uint64_t val = item.get<uint64_t>();
    if (val >= upper_bound || val > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("Aria tokenizer ID out of range");
    return static_cast<int32_t>(val);
}

std::string byte_token(uint8_t byte) {
    constexpr std::string_view kHex = "0123456789ABCDEF";
    return {'<', '0', 'x', kHex[byte >> 4], kHex[byte & 0x0F], '>'};
}

uint64_t pair_key(int32_t left, int32_t right) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
           static_cast<uint32_t>(right);
}

std::size_t utf8_width(std::string_view bytes) {
    if (bytes.empty())
        return 0;
    const auto first = static_cast<uint8_t>(bytes[0]);
    if (first < 0x80)
        return 1;
    if (first < 0xC2 || first > 0xF4)
        return 0;
    const std::size_t width = first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
    if (bytes.size() < width)
        return 0;
    const auto second = static_cast<uint8_t>(bytes[1]);
    if ((first == 0xE0 && second < 0xA0) || (first == 0xED && second >= 0xA0) ||
        (first == 0xF0 && second < 0x90) || (first == 0xF4 && second >= 0x90))
        return 0;
    for (std::size_t i = 1; i < width; ++i) {
        if ((static_cast<uint8_t>(bytes[i]) & 0xC0) != 0x80)
            return 0;
    }
    return width;
}

void flush_utf8_bytes(std::string& pending, std::string& out) {
    if (pending.empty())
        return;
    // Match Hugging Face tokenizers ByteFallback: validate the entire contiguous byte-token run as
    // UTF-8; if any byte is invalid, emit one U+FFFD per byte token in the run.
    std::string_view view(pending);
    bool valid = true;
    while (!view.empty()) {
        const std::size_t width = utf8_width(view);
        if (width == 0) {
            valid = false;
            break;
        }
        view.remove_prefix(width);
    }
    if (valid) {
        out.append(pending);
    } else {
        for (std::size_t i = 0; i < pending.size(); ++i)
            out.append(kReplacement);
    }
    pending.clear();
}

struct MergeRule {
    std::size_t rank;
    int32_t result;
};

struct TrieNode {
    std::vector<std::pair<uint8_t, int32_t>> children;
    int32_t token_id{-1};
    int32_t fail{0};
    int32_t dict_fail{0};
    std::size_t depth{0};
};

class AriaTokenizer final : public ITokenizer {
  public:
    explicit AriaTokenizer(const Json& config) {
        if (!config.is_object())
            throw std::invalid_argument("Aria tokenizer.json root must be a JSON object");
        if (!config.contains("version") || config.at("version") != "1.0")
            throw std::invalid_argument("Aria tokenizer.json requires version 1.0");
        if (config.contains("truncation") && !config.at("truncation").is_null())
            throw std::invalid_argument("Aria tokenizer.json does not support truncation");
        if (config.contains("padding") && !config.at("padding").is_null())
            throw std::invalid_argument("Aria tokenizer.json does not support padding");
        if (!config.contains("pre_tokenizer") || !config.at("pre_tokenizer").is_null())
            throw std::invalid_argument("Aria tokenizer.json requires pre_tokenizer=null");
        if (!config.contains("normalizer") ||
            !matches_json(config.at("normalizer"), Json::parse(kExpectedNormalizer)))
            throw std::invalid_argument("Aria tokenizer.json normalizer is unsupported");
        if (!config.contains("decoder") ||
            !matches_json(config.at("decoder"), Json::parse(kExpectedDecoder)))
            throw std::invalid_argument("Aria tokenizer.json decoder is unsupported");
        if (!config.contains("post_processor") || !config.at("post_processor").is_object())
            throw std::invalid_argument("Aria tokenizer.json post_processor is missing");
        const auto& post = config.at("post_processor");
        if (post.value("type", Json(nullptr)) != "TemplateProcessing" || !post.contains("single") ||
            !matches_json(post.at("single"), Json::parse(kExpectedPostSingle)))
            throw std::invalid_argument("Aria tokenizer.json post_processor is unsupported");

        if (!config.contains("model") || !config.at("model").is_object())
            throw std::invalid_argument("Aria tokenizer.json model object is missing");
        const auto& model = config.at("model");
        if (model.value("type", Json(nullptr)) != "BPE" ||
            model.value("byte_fallback", Json(false)) != true ||
            model.value("unk_token", Json(nullptr)) != "<unk>" ||
            !model.value("dropout", Json(nullptr)).is_null() ||
            !model.value("continuing_subword_prefix", Json(nullptr)).is_null() ||
            !model.value("end_of_word_suffix", Json(nullptr)).is_null() ||
            model.value("ignore_merges", Json(false)) != false)
            throw std::invalid_argument("Aria tokenizer.json model settings are unsupported");

        load_vocab(model.at("vocab"));
        load_added_tokens(config.at("added_tokens"));

        const int32_t space_id = id_for_token(kSpace);
        if (space_id < 0 || special_ids_[static_cast<std::size_t>(space_id)])
            throw std::invalid_argument("Aria tokenizer.json whitespace symbol U+2581 is invalid");

        for (unsigned int b = 0; b < 256; ++b) {
            const std::string tok = byte_token(static_cast<uint8_t>(b));
            const auto it = base_vocab_.find(tok);
            if (it == base_vocab_.end() || special_ids_[static_cast<std::size_t>(it->second)])
                throw std::invalid_argument("Aria tokenizer.json missing non-special byte token");
            byte_ids_[b] = it->second;
            fallback_bytes_.emplace(it->second, static_cast<char>(b));
        }

        load_merges(model.at("merges"));
    }

    std::vector<int32_t> encode(std::string_view text, std::size_t max_tokens = 0) const override {
        std::vector<int32_t> ids;
        if (text.empty())
            return ids;
        if (max_tokens > 0) {
            const std::size_t max_piece = std::max<std::size_t>(1U, max_token_bytes_);
            if (max_tokens <= std::numeric_limits<std::size_t>::max() / max_piece &&
                text.size() > max_tokens * max_piece)
                throw std::invalid_argument("Aria prompt exceeds maximum token budget");
        }

        // Linear-time leftmost-longest matching using Aho-Corasick failure links with O(N) memory
        // (storing at most the single longest match per start index).
        std::vector<std::size_t> best_len(text.size(), 0);
        std::vector<int32_t> best_id(text.size(), -1);
        int32_t state = 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            const auto byte = static_cast<uint8_t>(text[i]);
            while (state != 0 && trie_child(state, byte) < 0)
                state = trie_[static_cast<std::size_t>(state)].fail;
            const int32_t next = trie_child(state, byte);
            state = (next >= 0) ? next : 0;
            for (int32_t out_s = state; out_s > 0;
                 out_s = trie_[static_cast<std::size_t>(out_s)].dict_fail) {
                const auto& node = trie_[static_cast<std::size_t>(out_s)];
                if (node.token_id >= 0) {
                    const std::size_t len = node.depth;
                    const std::size_t start = i + 1 - len;
                    if (len > best_len[start]) {
                        best_len[start] = len;
                        best_id[start] = node.token_id;
                    }
                }
            }
        }

        std::size_t segment_start = 0;
        std::size_t pos = 0;
        while (pos < text.size()) {
            if (best_id[pos] >= 0) {
                if (pos > segment_start)
                    encode_segment(text.substr(segment_start, pos - segment_start), ids,
                                   max_tokens);
                push_token(ids, best_id[pos], max_tokens);
                pos += best_len[pos];
                segment_start = pos;
            } else {
                ++pos;
            }
        }
        if (segment_start < text.size())
            encode_segment(text.substr(segment_start), ids, max_tokens);
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special_tokens = true) const override {
        std::string output;
        std::string pending_bytes;
        for (const int32_t id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size())
                throw std::invalid_argument("Aria tokenizer cannot decode out-of-range token ID");
            if (skip_special_tokens && special_ids_[static_cast<std::size_t>(id)])
                continue;
            const auto byte_it = fallback_bytes_.find(id);
            if (byte_it != fallback_bytes_.end()) {
                pending_bytes.push_back(byte_it->second);
                continue;
            }
            flush_utf8_bytes(pending_bytes, output);
            const std::string& piece = id_to_token_[static_cast<std::size_t>(id)];
            std::size_t cursor = 0;
            while (cursor < piece.size()) {
                const std::size_t found = piece.find(kSpace, cursor);
                if (found == std::string::npos) {
                    output.append(piece, cursor, piece.size() - cursor);
                    break;
                }
                output.append(piece, cursor, found - cursor);
                output.push_back(' ');
                cursor = found + kSpace.size();
            }
        }
        flush_utf8_bytes(pending_bytes, output);
        if (!output.empty() && output.front() == ' ')
            output.erase(output.begin());
        return output;
    }

    int32_t id_for_token(std::string_view token) const override {
        const auto it = all_tokens_.find(std::string(token));
        return it == all_tokens_.end() ? -1 : it->second;
    }

    bool is_special_id(int32_t id) const override {
        if (id < 0 || static_cast<std::size_t>(id) >= special_ids_.size())
            return false;
        return special_ids_[static_cast<std::size_t>(id)];
    }

    std::size_t vocab_size() const override { return base_vocab_size_; }

    std::size_t total_vocab_size() const override { return id_to_token_.size(); }

    std::size_t max_token_bytes() const override { return max_token_bytes_; }

  private:
    static void push_token(std::vector<int32_t>& ids, int32_t id, std::size_t max_tokens) {
        if (max_tokens > 0 && ids.size() >= max_tokens)
            throw std::invalid_argument("Aria prompt exceeds maximum token budget");
        ids.push_back(id);
    }

    void load_vocab(const Json& vocab) {
        if (!vocab.is_object() || vocab.empty() || vocab.size() > kMaxVocabSize)
            throw std::invalid_argument("Aria tokenizer.json model.vocab has invalid size");
        base_vocab_size_ = vocab.size();
        id_to_token_.assign(base_vocab_size_, {});
        special_ids_.assign(base_vocab_size_, false);
        std::vector<bool> seen(base_vocab_size_, false);
        base_vocab_.reserve(base_vocab_size_);
        all_tokens_.reserve(base_vocab_size_);
        for (const auto& [token, value] : vocab.items()) {
            if (token.empty())
                throw std::invalid_argument("Aria tokenizer.json vocab contains empty token");
            const int32_t id = checked_id(value, base_vocab_size_);
            if (seen[static_cast<std::size_t>(id)])
                throw std::invalid_argument("Aria tokenizer.json vocab contains duplicate ID");
            seen[static_cast<std::size_t>(id)] = true;
            id_to_token_[static_cast<std::size_t>(id)] = token;
            max_token_bytes_ = std::max(max_token_bytes_, token.size());
            base_vocab_.emplace(token, id);
            all_tokens_.emplace(token, id);
        }
    }

    void load_added_tokens(const Json& added) {
        if (!added.is_array())
            throw std::invalid_argument("Aria tokenizer.json added_tokens must be an array");
        trie_.clear();
        trie_.emplace_back();

        std::unordered_map<std::string, int32_t> seen_added;
        std::vector<std::pair<int32_t, std::pair<std::string, bool>>> extras;
        for (const auto& entry : added) {
            if (!entry.is_object() || !entry.contains("content") || !entry.contains("id") ||
                !entry.contains("special") || !entry.at("content").is_string() ||
                !entry.at("special").is_boolean())
                throw std::invalid_argument("Aria tokenizer.json has malformed added token");
            for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
                if (!entry.contains(flag) || !entry.at(flag).is_boolean() ||
                    entry.at(flag).get<bool>())
                    throw std::invalid_argument(
                        "Aria tokenizer.json has unsupported added_token flag");
            }
            const std::string content = entry.at("content").get<std::string>();
            if (content.empty())
                throw std::invalid_argument("Aria tokenizer.json has empty added token");
            if (seen_added.count(content))
                throw std::invalid_argument("Aria tokenizer.json duplicates added token");
            const int32_t id = checked_id(entry.at("id"), kMaxVocabSize);
            const bool special = entry.at("special").get<bool>();
            seen_added.emplace(content, id);
            max_token_bytes_ = std::max(max_token_bytes_, content.size());

            if (static_cast<std::size_t>(id) < base_vocab_size_) {
                if (id_to_token_[static_cast<std::size_t>(id)] != content)
                    throw std::invalid_argument(
                        "Aria tokenizer.json added token conflicts with vocab");
                special_ids_[static_cast<std::size_t>(id)] = special;
            } else {
                extras.push_back({id, {content, special}});
            }
            insert_trie(content, id);
        }

        std::sort(extras.begin(), extras.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::size_t expected_next = base_vocab_size_;
        for (const auto& [id, pair] : extras) {
            if (static_cast<std::size_t>(id) != expected_next)
                throw std::invalid_argument(
                    "Aria tokenizer.json extra added token IDs must be contiguous");
            if (all_tokens_.count(pair.first))
                throw std::invalid_argument("Aria tokenizer.json extra added token duplicates key");
            id_to_token_.push_back(pair.first);
            special_ids_.push_back(pair.second);
            all_tokens_.emplace(pair.first, id);
            ++expected_next;
        }
        build_failure_links();
    }

    int32_t trie_child(int32_t node, uint8_t byte) const {
        for (const auto& [edge, target] : trie_[static_cast<std::size_t>(node)].children) {
            if (edge == byte)
                return target;
        }
        return -1;
    }

    void insert_trie(std::string_view token, int32_t id) {
        int32_t node = 0;
        std::size_t depth = 0;
        for (const char ch : token) {
            const auto byte = static_cast<uint8_t>(ch);
            ++depth;
            int32_t next = trie_child(node, byte);
            if (next < 0) {
                next = static_cast<int32_t>(trie_.size());
                trie_[static_cast<std::size_t>(node)].children.emplace_back(byte, next);
                TrieNode fresh;
                fresh.depth = depth;
                trie_.push_back(std::move(fresh));
            }
            node = next;
        }
        trie_[static_cast<std::size_t>(node)].token_id = id;
    }

    void build_failure_links() {
        std::queue<int32_t> q;
        for (const auto& [byte, child] : trie_[0].children) {
            (void)byte;
            trie_[static_cast<std::size_t>(child)].fail = 0;
            trie_[static_cast<std::size_t>(child)].dict_fail = 0;
            q.push(child);
        }
        while (!q.empty()) {
            const int32_t cur = q.front();
            q.pop();
            for (const auto& [byte, child] : trie_[static_cast<std::size_t>(cur)].children) {
                int32_t f = trie_[static_cast<std::size_t>(cur)].fail;
                while (f != 0 && trie_child(f, byte) < 0)
                    f = trie_[static_cast<std::size_t>(f)].fail;
                const int32_t target = trie_child(f, byte);
                const int32_t fail_state = (target >= 0) ? target : 0;
                trie_[static_cast<std::size_t>(child)].fail = fail_state;
                trie_[static_cast<std::size_t>(child)].dict_fail =
                    trie_[static_cast<std::size_t>(fail_state)].token_id >= 0
                        ? fail_state
                        : trie_[static_cast<std::size_t>(fail_state)].dict_fail;
                q.push(child);
            }
        }
    }

    void load_merges(const Json& merges) {
        if (!merges.is_array() || merges.size() > kMaxMerges)
            throw std::invalid_argument("Aria tokenizer.json merges array is invalid");
        merges_.reserve(merges.size());
        int format_kind = 0; // 1 = pair array, 2 = space-delimited string
        std::size_t rank = 0;
        for (std::size_t i = 0; i < merges.size(); ++i) {
            const auto& entry = merges[i];
            std::string left;
            std::string right;
            if (entry.is_string()) {
                const std::string line = entry.get<std::string>();
                if (i == 0 && line.rfind("#version", 0) == 0)
                    continue;
                if (format_kind == 1)
                    throw std::invalid_argument("Aria tokenizer.json mixes merge formats");
                format_kind = 2;
                const std::size_t sp = line.find(' ');
                if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size() ||
                    line.find(' ', sp + 1) != std::string::npos)
                    throw std::invalid_argument("Aria tokenizer.json has malformed string merge");
                left = line.substr(0, sp);
                right = line.substr(sp + 1);
            } else if (entry.is_array()) {
                if (format_kind == 2)
                    throw std::invalid_argument("Aria tokenizer.json mixes merge formats");
                format_kind = 1;
                if (entry.size() != 2 || !entry[0].is_string() || !entry[1].is_string())
                    throw std::invalid_argument("Aria tokenizer.json has malformed pair merge");
                left = entry[0].get<std::string>();
                right = entry[1].get<std::string>();
                if (left.empty() || right.empty())
                    throw std::invalid_argument("Aria tokenizer.json has empty merge symbol");
            } else {
                throw std::invalid_argument("Aria tokenizer.json has unsupported merge entry");
            }
            const auto l_it = base_vocab_.find(left);
            const auto r_it = base_vocab_.find(right);
            const auto m_it = base_vocab_.find(left + right);
            if (l_it == base_vocab_.end() || r_it == base_vocab_.end() || m_it == base_vocab_.end())
                throw std::invalid_argument("Aria tokenizer.json merge references unknown symbol");
            const uint64_t key = pair_key(l_it->second, r_it->second);
            if (!merges_.emplace(key, MergeRule{rank++, m_it->second}).second)
                throw std::invalid_argument("Aria tokenizer.json contains duplicate merge pair");
        }
    }

    void encode_segment(std::string_view raw, std::vector<int32_t>& out,
                        std::size_t max_tokens) const {
        if (max_tokens > 0) {
            if (out.size() >= max_tokens)
                throw std::invalid_argument("Aria prompt exceeds maximum token budget");
            const std::size_t remaining = max_tokens - out.size();
            const std::size_t max_piece = std::max<std::size_t>(1U, max_token_bytes_);
            // Each normalized byte (at least 1 byte per raw byte) can compress to at most
            // max_token_bytes_ bytes per BPE token; reject impossible segments before allocation.
            if (remaining <= std::numeric_limits<std::size_t>::max() / max_piece &&
                raw.size() > remaining * max_piece)
                throw std::invalid_argument("Aria prompt segment exceeds maximum token budget");
        }
        // Normalizer: Prepend("▁"), then Replace(" ", "▁").
        std::string normalized;
        normalized.reserve(raw.size() + 8);
        normalized.append(kSpace);
        for (const char ch : raw) {
            if (ch == ' ')
                normalized.append(kSpace);
            else
                normalized.push_back(ch);
        }

        // Initial symbols: UTF-8 codepoints in base vocab, else <0xXX> byte fallback.
        std::vector<int32_t> sym;
        sym.reserve(normalized.size());
        std::string_view view(normalized);
        while (!view.empty()) {
            const std::size_t width = utf8_width(view);
            if (width > 0) {
                const auto it = base_vocab_.find(std::string(view.substr(0, width)));
                if (it != base_vocab_.end()) {
                    sym.push_back(it->second);
                } else {
                    for (std::size_t b = 0; b < width; ++b)
                        sym.push_back(byte_ids_[static_cast<uint8_t>(view[b])]);
                }
                view.remove_prefix(width);
            } else {
                sym.push_back(byte_ids_[static_cast<uint8_t>(view[0])]);
                view.remove_prefix(1);
            }
        }

        const std::size_t n = sym.size();
        if (n == 0)
            return;
        if (n == 1) {
            push_token(out, sym[0], max_tokens);
            return;
        }

        // Priority-queue BPE merge over doubly-linked symbol list: O(N log N).
        std::vector<int32_t> prev(n);
        std::vector<int32_t> next(n);
        std::vector<bool> alive(n, true);
        for (std::size_t i = 0; i < n; ++i) {
            prev[i] = static_cast<int32_t>(i) - 1;
            next[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
        }

        struct Candidate {
            std::size_t rank;
            std::size_t pos;
            int32_t left_sym;
            int32_t right_sym;
            int32_t result;
            bool operator>(const Candidate& o) const {
                return rank > o.rank || (rank == o.rank && pos > o.pos);
            }
        };
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> pq;

        auto consider = [&](std::size_t left_idx) {
            const int32_t r = next[left_idx];
            if (r < 0)
                return;
            const auto right_idx = static_cast<std::size_t>(r);
            const auto it = merges_.find(pair_key(sym[left_idx], sym[right_idx]));
            if (it != merges_.end()) {
                pq.push(Candidate{it->second.rank, left_idx, sym[left_idx], sym[right_idx],
                                  it->second.result});
            }
        };

        for (std::size_t i = 0; i + 1 < n; ++i)
            consider(i);

        while (!pq.empty()) {
            const Candidate c = pq.top();
            pq.pop();
            if (!alive[c.pos] || sym[c.pos] != c.left_sym)
                continue;
            const int32_t r = next[c.pos];
            if (r < 0)
                continue;
            const auto right_idx = static_cast<std::size_t>(r);
            if (!alive[right_idx] || sym[right_idx] != c.right_sym)
                continue;

            sym[c.pos] = c.result;
            alive[right_idx] = false;
            const int32_t after = next[right_idx];
            next[c.pos] = after;
            if (after >= 0)
                prev[static_cast<std::size_t>(after)] = static_cast<int32_t>(c.pos);

            if (prev[c.pos] >= 0)
                consider(static_cast<std::size_t>(prev[c.pos]));
            if (after >= 0)
                consider(c.pos);
        }

        for (int32_t idx = 0; idx >= 0; idx = next[static_cast<std::size_t>(idx)])
            push_token(out, sym[static_cast<std::size_t>(idx)], max_tokens);
    }

    std::size_t base_vocab_size_{0};
    std::size_t max_token_bytes_{1};
    std::vector<std::string> id_to_token_;
    std::vector<bool> special_ids_;
    std::unordered_map<std::string, int32_t> base_vocab_;
    std::unordered_map<std::string, int32_t> all_tokens_;
    std::unordered_map<uint64_t, MergeRule> merges_;
    std::array<int32_t, 256> byte_ids_{};
    std::unordered_map<int32_t, char> fallback_bytes_;
    std::vector<TrieNode> trie_;
};

} // namespace

std::unique_ptr<ITokenizer> CreateTokenizer(const char* json_data, std::size_t json_size) {
    if (json_data == nullptr || json_size == 0)
        throw std::invalid_argument("Aria tokenizer.json buffer is empty");
    const auto parsed = Json::parse(json_data, json_data + json_size);
    return std::make_unique<AriaTokenizer>(parsed);
}

} // namespace trtmc::aria

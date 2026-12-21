/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/tokenizer.h"

#include "families/irodori_tts/runtime/geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

namespace trtmc::irodori_tts {
namespace {

std::size_t utf8_char_len(std::string_view s, std::size_t pos) {
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    std::size_t len = 1;
    if ((c & 0x80U) == 0)
        len = 1;
    else if ((c & 0xE0U) == 0xC0U)
        len = 2;
    else if ((c & 0xF0U) == 0xE0U)
        len = 3;
    else if ((c & 0xF8U) == 0xF0U)
        len = 4;
    if (pos + len > s.size())
        return 1;
    for (std::size_t i = 1; i < len; ++i) {
        if ((static_cast<unsigned char>(s[pos + i]) & 0xC0U) != 0x80U)
            return 1;
    }
    return len;
}

int parse_byte_token(std::string_view piece) {
    if (piece.size() != 6 || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
        piece[5] != '>')
        return -1;
    auto hex = [](char ch) -> int {
        if (ch >= '0' && ch <= '9')
            return ch - '0';
        if (ch >= 'A' && ch <= 'F')
            return ch - 'A' + 10;
        return -1;
    };
    const int hi = hex(piece[3]);
    const int lo = hex(piece[4]);
    return (hi >= 0 && lo >= 0) ? ((hi << 4) | lo) : -1;
}

} // namespace

UnigramTokenizer::UnigramTokenizer(std::string_view tokenizer_json) {
    if (tokenizer_json.find('\0') != std::string_view::npos)
        throw std::runtime_error("Irodori-TTS tokenizer.json contains an embedded NUL byte");
    byte_tokens_.fill(-1);
    trie_.emplace_back();

    const auto root = parse_strict_json_object(tokenizer_json, "Irodori-TTS tokenizer.json");
    if (root.contains("version") &&
        (!root.at("version").is_string() || root.at("version").get<std::string>() != "1.0")) {
        throw std::runtime_error("Irodori-TTS tokenizer.json only supports version 1.0");
    }
    if (!root.contains("model") || !root.at("model").is_object())
        throw std::runtime_error("Irodori-TTS tokenizer.json missing model object");

    const auto& model = root.at("model");
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "Unigram")
        throw std::runtime_error("Irodori-TTS tokenizer.json requires model.type == Unigram");

    if (model.contains("unk_id")) {
        if (!model.at("unk_id").is_number_integer())
            throw std::runtime_error("Irodori-TTS tokenizer.json unk_id must be an integer");
        const auto raw_unk = model.at("unk_id").get<std::int64_t>();
        if (raw_unk < 0 || raw_unk > std::numeric_limits<std::int32_t>::max())
            throw std::runtime_error("Irodori-TTS tokenizer.json unk_id out of range");
        unk_id_ = static_cast<std::int32_t>(raw_unk);
    }

    bool declare_byte_fallback = false;
    if (model.contains("byte_fallback")) {
        if (!model.at("byte_fallback").is_boolean())
            throw std::runtime_error("Irodori-TTS tokenizer.json byte_fallback must be a boolean");
        declare_byte_fallback = model.at("byte_fallback").get<bool>();
    }

    for (const char* unsupported_key : {"normalizer", "padding", "truncation"}) {
        if (root.contains(unsupported_key) && !root.at(unsupported_key).is_null()) {
            throw std::runtime_error(std::string("Irodori-TTS tokenizer.json does not support ") +
                                     unsupported_key);
        }
    }

    if (root.contains("pre_tokenizer") && !root.at("pre_tokenizer").is_null()) {
        if (!root.at("pre_tokenizer").is_object())
            throw std::runtime_error(
                "Irodori-TTS tokenizer.json pre_tokenizer must be null or object");
        const auto& pre = root.at("pre_tokenizer");
        if (!pre.contains("type") || !pre.at("type").is_string() ||
            pre.at("type").get<std::string>() != "Metaspace") {
            throw std::runtime_error(
                "Irodori-TTS tokenizer.json only supports null or Metaspace pre_tokenizer");
        }
        for (const auto& [key, _] : pre.items()) {
            if (key != "type" && key != "replacement" && key != "prepend_scheme" &&
                key != "split") {
                throw std::runtime_error(
                    "Irodori-TTS tokenizer.json Metaspace has unsupported key: " + key);
            }
        }
        use_metaspace_ = true;
        if (pre.contains("replacement")) {
            if (!pre.at("replacement").is_string())
                throw std::runtime_error("Irodori-TTS Metaspace replacement must be a string");
            metaspace_replacement_ = pre.at("replacement").get<std::string>();
        } else {
            metaspace_replacement_ = "\xE2\x96\x81";
        }
        if (metaspace_replacement_.empty() ||
            utf8_char_len(metaspace_replacement_, 0) != metaspace_replacement_.size()) {
            throw std::runtime_error(
                "Irodori-TTS Metaspace replacement must be a single UTF-8 codepoint");
        }
        if (pre.contains("prepend_scheme")) {
            if (!pre.at("prepend_scheme").is_string())
                throw std::runtime_error("Irodori-TTS Metaspace prepend_scheme must be a string");
            prepend_scheme_ = pre.at("prepend_scheme").get<std::string>();
        } else {
            prepend_scheme_ = "always";
        }
        if (prepend_scheme_ != "always" && prepend_scheme_ != "first" &&
            prepend_scheme_ != "never") {
            throw std::runtime_error("Irodori-TTS unsupported Metaspace prepend_scheme: " +
                                     prepend_scheme_);
        }
        if (pre.contains("split")) {
            if (!pre.at("split").is_boolean())
                throw std::runtime_error("Irodori-TTS Metaspace split must be a boolean");
            metaspace_split_ = pre.at("split").get<bool>();
        } else {
            metaspace_split_ = true;
        }
    }

    if (root.contains("added_tokens")) {
        if (!root.at("added_tokens").is_array())
            throw std::runtime_error("Irodori-TTS tokenizer.json added_tokens must be an array");
        std::set<std::int32_t> seen_ids;
        std::set<std::string> seen_contents;
        for (const auto& entry : root.at("added_tokens")) {
            if (!entry.is_object() || !entry.contains("content") ||
                !entry.at("content").is_string() || !entry.contains("id") ||
                !entry.at("id").is_number_integer()) {
                throw std::runtime_error("Irodori-TTS malformed added_tokens entry");
            }
            for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
                if (entry.contains(flag)) {
                    if (!entry.at(flag).is_boolean() || entry.at(flag).get<bool>()) {
                        throw std::runtime_error(
                            std::string("Irodori-TTS unsupported added_tokens flag ") + flag);
                    }
                }
            }
            if (entry.contains("special") && !entry.at("special").is_boolean())
                throw std::runtime_error("Irodori-TTS added_tokens special must be a boolean");
            const auto content = entry.at("content").get<std::string>();
            const auto raw_id = entry.at("id").get<std::int64_t>();
            if (content.empty() || raw_id < 0 || raw_id > std::numeric_limits<std::int32_t>::max())
                throw std::runtime_error("Irodori-TTS invalid added_tokens id or content");
            const auto id = static_cast<std::int32_t>(raw_id);
            if (!seen_ids.insert(id).second || !seen_contents.insert(content).second)
                throw std::runtime_error("Irodori-TTS duplicate added_tokens id or content");
            added_tokens_.push_back(AddedToken{content, id});
            vocab_size_ = std::max(vocab_size_, static_cast<std::size_t>(id) + 1);
        }
        // Longest-first order breaks ties at the same starting byte in favor of the longer tag.
        std::sort(added_tokens_.begin(), added_tokens_.end(),
                  [](const AddedToken& a, const AddedToken& b) {
                      if (a.content.size() != b.content.size())
                          return a.content.size() > b.content.size();
                      return a.id < b.id;
                  });
    }

    if (!model.contains("vocab") || !model.at("vocab").is_array() || model.at("vocab").empty())
        throw std::runtime_error("Irodori-TTS tokenizer.json missing non-empty model.vocab array");
    const auto& vocab = model.at("vocab");
    base_vocab_size_ = vocab.size();
    vocab_size_ = std::max(vocab_size_, base_vocab_size_);
    if (static_cast<std::size_t>(unk_id_) >= base_vocab_size_)
        throw std::runtime_error("Irodori-TTS tokenizer.json unk_id exceeds base vocabulary size");
    std::set<std::int32_t> added_ids_seen;
    std::size_t added_above_base = 0;
    for (const auto& entry : added_tokens_) {
        if (!added_ids_seen.insert(entry.id).second)
            throw std::runtime_error(
                "Irodori-TTS tokenizer.json contains duplicate added_tokens id");
        if (static_cast<std::size_t>(entry.id) >= base_vocab_size_)
            ++added_above_base;
    }
    if (added_above_base != vocab_size_ - base_vocab_size_) {
        throw std::runtime_error(
            "Irodori-TTS tokenizer.json added_tokens above base vocabulary must be contiguous");
    }

    double min_score = std::numeric_limits<double>::infinity();
    int unique_bytes = 0;
    std::vector<std::string> base_pieces;
    base_pieces.reserve(vocab.size());
    for (std::size_t idx = 0; idx < vocab.size(); ++idx) {
        const auto& item = vocab[idx];
        if (!item.is_array() || item.size() != 2 || !item[0].is_string() || !item[1].is_number())
            throw std::runtime_error("Irodori-TTS invalid vocab entry in tokenizer.json");
        const auto piece = item[0].get<std::string>();
        const double score = item[1].get<double>();
        if (!std::isfinite(score))
            throw std::runtime_error("Irodori-TTS non-finite Unigram score in tokenizer.json");
        base_pieces.push_back(piece);

        const auto id = static_cast<std::int32_t>(idx);
        const int byte_val = parse_byte_token(piece);
        if (byte_val >= 0 && declare_byte_fallback) {
            if (byte_tokens_[static_cast<std::size_t>(byte_val)] >= 0)
                throw std::runtime_error("Irodori-TTS duplicate byte fallback token");
            byte_tokens_[static_cast<std::size_t>(byte_val)] = id;
            ++unique_bytes;
        }
        if (id != unk_id_ && !piece.empty()) {
            if (score < min_score)
                min_score = score;
            insert_piece(piece, id, score);
        }
    }
    for (const auto& entry : added_tokens_) {
        if (static_cast<std::size_t>(entry.id) < base_vocab_size_ &&
            base_pieces[static_cast<std::size_t>(entry.id)] != entry.content) {
            throw std::runtime_error(
                "Irodori-TTS added_tokens content conflicts with base vocabulary piece");
        }
    }
    if (declare_byte_fallback && unique_bytes != 256)
        throw std::runtime_error("Irodori-TTS byte_fallback=true requires all 256 byte tokens");
    has_byte_fallback_ = declare_byte_fallback;
    unk_score_ = std::isfinite(min_score) ? (min_score - 10.0) : -10.0;
}

bool UnigramTokenizer::has_added_token(std::int32_t id) const noexcept {
    return !added_token_content(id).empty();
}

std::string_view UnigramTokenizer::added_token_content(std::int32_t id) const noexcept {
    const auto it = std::find_if(added_tokens_.begin(), added_tokens_.end(),
                                 [id](const AddedToken& tok) { return tok.id == id; });
    return it != added_tokens_.end() ? std::string_view(it->content) : std::string_view{};
}

void UnigramTokenizer::insert_piece(std::string_view piece, std::int32_t id, double score) {
    std::uint32_t node = 0;
    for (char ch : piece) {
        const unsigned char b = static_cast<unsigned char>(ch);
        auto& children = trie_[node].children;
        std::uint32_t next = 0;
        for (const auto& [edge, target] : children) {
            if (edge == b) {
                next = target;
                break;
            }
        }
        if (next == 0) {
            next = static_cast<std::uint32_t>(trie_.size());
            children.emplace_back(b, next);
            trie_.emplace_back();
        }
        node = next;
    }
    trie_[node].token_id = id;
    trie_[node].score = score;
}

void UnigramTokenizer::viterbi_encode(std::string_view text, std::vector<std::int32_t>& out,
                                      std::size_t max_tokens) const {
    if (text.empty())
        return;

    const std::size_t n = text.size();
    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> best_score(n + 1, neg_inf);
    std::vector<std::size_t> best_prev(n + 1, 0);
    std::vector<std::int32_t> best_id(n + 1, unk_id_);
    best_score[0] = 0.0;

    std::size_t pos = 0;
    while (pos < n) {
        const std::size_t char_len = utf8_char_len(text, pos);
        if (best_score[pos] > neg_inf) {
            bool has_single_node = false;
            std::uint32_t node = 0;
            for (std::size_t j = pos; j < n; ++j) {
                const unsigned char b = static_cast<unsigned char>(text[j]);
                std::uint32_t next = 0;
                for (const auto& [edge, target] : trie_[node].children) {
                    if (edge == b) {
                        next = target;
                        break;
                    }
                }
                if (next == 0)
                    break;
                node = next;
                if (trie_[node].token_id >= 0) {
                    const std::size_t end = j + 1;
                    if (end == pos + char_len)
                        has_single_node = true;
                    const double cand = best_score[pos] + trie_[node].score;
                    if (cand > best_score[end]) {
                        best_score[end] = cand;
                        best_prev[end] = pos;
                        best_id[end] = trie_[node].token_id;
                    }
                }
            }
            if (!has_single_node) {
                const std::size_t end = pos + char_len;
                const double cand = best_score[pos] + unk_score_;
                if (cand > best_score[end]) {
                    best_score[end] = cand;
                    best_prev[end] = pos;
                    best_id[end] = unk_id_;
                }
            }
        }
        pos += char_len;
    }

    struct PieceSpan {
        std::size_t start;
        std::size_t end;
        std::int32_t id;
    };
    std::vector<PieceSpan> rev;
    std::size_t cur = n;
    while (cur > 0) {
        const std::size_t prev = best_prev[cur];
        rev.push_back(PieceSpan{prev, cur, best_id[cur]});
        cur = prev;
    }
    std::reverse(rev.begin(), rev.end());

    auto push_checked = [&](std::int32_t id) {
        if (max_tokens > 0 && out.size() >= max_tokens)
            throw std::invalid_argument("Irodori-TTS tokenized sequence exceeds token budget");
        out.push_back(id);
    };

    bool prev_was_unk = false;
    for (const auto& span : rev) {
        if (span.id == unk_id_) {
            if (has_byte_fallback_) {
                for (std::size_t k = span.start; k < span.end; ++k) {
                    const auto b = static_cast<unsigned char>(text[k]);
                    push_checked(byte_tokens_[b]);
                }
                prev_was_unk = false;
            } else if (!prev_was_unk) {
                push_checked(unk_id_);
                prev_was_unk = true;
            }
        } else {
            push_checked(span.id);
            prev_was_unk = false;
        }
    }
}

void UnigramTokenizer::encode_segment(std::string_view segment, bool is_first,
                                      std::vector<std::int32_t>& out,
                                      std::size_t max_tokens) const {
    if (segment.empty())
        return;
    if (!use_metaspace_) {
        viterbi_encode(segment, out, max_tokens);
        return;
    }
    std::string transformed;
    transformed.reserve(segment.size() + metaspace_replacement_.size() * 4);
    const bool should_prepend =
        (prepend_scheme_ == "always") || (prepend_scheme_ == "first" && is_first);
    if (should_prepend &&
        segment.compare(0, metaspace_replacement_.size(), metaspace_replacement_) != 0 &&
        segment[0] != ' ') {
        transformed += metaspace_replacement_;
    }
    for (char ch : segment) {
        if (ch == ' ')
            transformed += metaspace_replacement_;
        else
            transformed.push_back(ch);
    }
    if (!metaspace_split_) {
        viterbi_encode(transformed, out, max_tokens);
        return;
    }
    // Match HuggingFace tokenizers Metaspace split=true (SplitDelimiterBehavior::MergedWithNext):
    // every occurrence of metaspace_replacement_ starts a new piece.
    const std::size_t rep_len = metaspace_replacement_.size();
    std::size_t piece_start = 0;
    std::size_t pos = 0;
    while (pos < transformed.size()) {
        if (pos + rep_len <= transformed.size() &&
            transformed.compare(pos, rep_len, metaspace_replacement_) == 0) {
            if (pos > piece_start)
                viterbi_encode(std::string_view(transformed).substr(piece_start, pos - piece_start),
                               out, max_tokens);
            piece_start = pos;
            pos += rep_len;
        } else {
            pos += utf8_char_len(transformed, pos);
        }
    }
    if (piece_start < transformed.size())
        viterbi_encode(std::string_view(transformed).substr(piece_start), out, max_tokens);
}

std::vector<std::int32_t> UnigramTokenizer::encode(std::string_view text, bool add_bos,
                                                   std::int32_t bos_id,
                                                   std::size_t max_tokens) const {
    std::vector<std::int32_t> ids;
    if (add_bos) {
        if (max_tokens > 0 && ids.size() >= max_tokens)
            throw std::invalid_argument("Irodori-TTS tokenized sequence exceeds token budget");
        ids.push_back(bos_id);
    }
    if (text.empty())
        return ids;

    std::size_t pos = 0;
    std::size_t seg_start = 0;
    bool first_seg = true;
    while (pos < text.size()) {
        std::int32_t matched_id = -1;
        std::size_t matched_len = 0;
        for (const auto& tok : added_tokens_) {
            if (tok.content.size() <= text.size() - pos &&
                text.compare(pos, tok.content.size(), tok.content) == 0) {
                matched_id = tok.id;
                matched_len = tok.content.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                encode_segment(text.substr(seg_start, pos - seg_start), first_seg, ids, max_tokens);
                first_seg = false;
            }
            if (max_tokens > 0 && ids.size() >= max_tokens)
                throw std::invalid_argument("Irodori-TTS tokenized sequence exceeds token budget");
            ids.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
            first_seg = false;
        } else {
            pos += utf8_char_len(text, pos);
        }
    }
    if (seg_start < text.size())
        encode_segment(text.substr(seg_start), first_seg, ids, max_tokens);
    return ids;
}

} // namespace trtmc::irodori_tts

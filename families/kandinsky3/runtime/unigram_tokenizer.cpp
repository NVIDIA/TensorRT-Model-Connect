/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky3/runtime/contracts.h"
#include "families/kandinsky3/runtime/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::kandinsky3 {
namespace {

constexpr std::string_view kMetaspace = "\xe2\x96\x81";

std::pair<char32_t, std::size_t> utf8(std::string_view text, std::size_t offset) {
    const auto first = static_cast<unsigned char>(text[offset]);
    if (first < 0x80)
        return {first, 1};
    if (first < 0xC2 || first > 0xF4)
        throw std::invalid_argument("Kandinsky 3 prompt contains invalid UTF-8");
    const std::size_t length = first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
    if (length > text.size() - offset)
        throw std::invalid_argument("Kandinsky 3 prompt contains truncated UTF-8");
    char32_t value = first & (0x7F >> length);
    for (std::size_t i = 1; i < length; ++i) {
        const auto byte = static_cast<unsigned char>(text[offset + i]);
        if ((byte & 0xC0) != 0x80)
            throw std::invalid_argument("Kandinsky 3 prompt contains invalid UTF-8");
        value = (value << 6) | (byte & 0x3F);
    }
    if ((length == 3 && value < 0x800) || (length == 4 && value < 0x10000) || value > 0x10FFFF ||
        (value >= 0xD800 && value <= 0xDFFF))
        throw std::invalid_argument("Kandinsky 3 prompt contains invalid UTF-8");
    return {value, length};
}

bool whitespace(char32_t value) {
    return (value >= 0x09 && value <= 0x0D) || value == 0x20 || value == 0x85 || value == 0xA0 ||
           value == 0x1680 || (value >= 0x2000 && value <= 0x200A) || value == 0x2028 ||
           value == 0x2029 || value == 0x202F || value == 0x205F || value == 0x3000;
}

struct TrieNode {
    std::unordered_map<char, int> children;
    int token_id = -1; // -1 = not a token end
    double score = 0.0;
};

class Trie {
  public:
    Trie() { mNodes.emplace_back(); } // root node

    void insert(const std::string& token, int id, double score) {
        int node = 0;
        for (char c : token) {
            auto it = mNodes[node].children.find(c);
            if (it == mNodes[node].children.end()) {
                int next = static_cast<int>(mNodes.size());
                mNodes.emplace_back();
                mNodes[node].children[c] = next;
                node = next;
            } else {
                node = it->second;
            }
        }
        mNodes[node].token_id = id;
        mNodes[node].score = score;
    }

    // Find all tokens that match a prefix of text starting at offset.
    // Returns vector of (token_id, byte_length, score).
    struct Match {
        int token_id;
        size_t length;
        double score;
    };

    void find_prefixes(const std::string& text, size_t offset, std::vector<Match>& out) const {
        out.clear();
        int node = 0;
        for (size_t i = offset; i < text.size(); ++i) {
            char c = text[i];
            auto it = mNodes[node].children.find(c);
            if (it == mNodes[node].children.end())
                break;
            node = it->second;
            if (mNodes[node].token_id >= 0) {
                out.push_back({mNodes[node].token_id, i - offset + 1, mNodes[node].score});
            }
        }
    }

  private:
    std::vector<TrieNode> mNodes;
};

// ─── Viterbi algorithm for Unigram tokenization ───

struct ViterbiNode {
    double score;
    int token_id;
    size_t prev_pos; // byte position of previous node
    bool unknown{false};
};

std::vector<int32_t> viterbi_encode(const std::string& text, const Trie& trie, int32_t unk_id,
                                    double unk_score) {
    if (text.empty())
        return {};

    size_t n = text.size();
    // best[i] = best path score to reach byte position i
    std::vector<ViterbiNode> best(n + 1, {-std::numeric_limits<double>::infinity(), -1, 0});
    best[0].score = 0.0;

    std::vector<Trie::Match> matches;

    for (size_t i = 0; i < n; ++i) {
        if (best[i].score == -std::numeric_limits<double>::infinity())
            continue;

        trie.find_prefixes(text, i, matches);

        for (const auto& m : matches) {
            size_t end = i + m.length;
            double new_score = best[i].score + m.score;
            if (new_score > best[end].score) {
                best[end].score = new_score;
                best[end].token_id = m.token_id;
                best[end].unknown = false;
                best[end].prev_pos = i;
            }
        }

        // Advance by one UTF-8 codepoint after emitting UNK.
        size_t char_len = utf8(text, i).second;
        size_t end = i + char_len;
        if (end <= n && std::none_of(matches.begin(), matches.end(), [char_len](const auto& match) {
                return match.length == char_len;
            })) {
            double new_score = best[i].score + unk_score;
            if (new_score > best[end].score) {
                best[end].score = new_score;
                best[end].token_id = unk_id;
                best[end].unknown = true;
                best[end].prev_pos = i;
            }
        }
    }

    // Backtrack to find the best path
    std::vector<int32_t> ids;
    size_t pos = n;
    bool previous_unknown = false;
    while (pos > 0) {
        if (best[pos].token_id < 0) {
            // Unreachable after emitting UNK.
            ids.push_back(unk_id);
            break;
        }
        // Hugging Face Unigram fuses adjacent unknown nodes before the final reversal.
        if (!best[pos].unknown || !previous_unknown)
            ids.push_back(best[pos].token_id);
        previous_unknown = best[pos].unknown;
        pos = best[pos].prev_pos;
    }

    std::reverse(ids.begin(), ids.end());
    return ids;
}

class UnigramTokenizer final : public ITokenizer {
  public:
    explicit UnigramTokenizer(const nlohmann::json& json, std::size_t vocabulary_limit) {
        const auto& pre = json.at("pre_tokenizer");
        const auto& stages = pre.at("pretokenizers");
        const auto& model = json.at("model");
        if (!json.at("normalizer").is_null() || pre.at("type") != "Sequence" ||
            stages.size() != 2 || stages[0].at("type") != "WhitespaceSplit" ||
            stages[1].at("type") != "Metaspace" || stages[1].at("replacement") != kMetaspace ||
            stages[1].at("prepend_scheme") != "always" || stages[1].at("split") != true ||
            model.at("type") != "Unigram" || model.value("byte_fallback", false))
            throw std::invalid_argument("Unsupported Kandinsky 3 tokenizer operations");
        const auto& vocabulary = model.at("vocab");
        if (!vocabulary.is_array() || vocabulary.empty() || vocabulary.size() > vocabulary_limit)
            throw std::invalid_argument("Invalid Kandinsky 3 tokenizer vocabulary");
        unknown_ = static_cast<int32_t>(bounded_integer(
            model.at("unk_id"), static_cast<uint32_t>(vocabulary.size()), "unk_id"));
        double minimum = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < vocabulary.size(); ++i) {
            const auto& entry = vocabulary[i];
            if (!entry.is_array() || entry.size() != 2)
                throw std::invalid_argument("Invalid Kandinsky 3 Unigram vocabulary row");
            const auto token = entry.at(0).get<std::string>();
            if (!entry.at(1).is_number())
                throw std::invalid_argument("Invalid Kandinsky 3 Unigram score");
            const auto score = entry.at(1).get<double>();
            if (token.empty() || !std::isfinite(score) || ids_.count(token))
                throw std::invalid_argument("Invalid Kandinsky 3 tokenizer token or score");
            ids_.emplace(token, static_cast<int32_t>(i));
            trie_.insert(token, static_cast<int32_t>(i), score);
            minimum = std::min(minimum, score);
        }
        unknown_score_ = minimum - 10.0;
        for (const auto& range : json.at("word_ranges")) {
            const auto low = bounded_integer(range.at(0), 0x110000, "word range start");
            const auto high = bounded_integer(range.at(1), 0x110000, "word range end");
            if (low > high || (!word_ranges_.empty() && word_ranges_.back().second >= low))
                throw std::invalid_argument("Invalid Kandinsky 3 tokenizer word range");
            word_ranges_.emplace_back(low, high);
        }
        std::unordered_set<int32_t> added_ids;
        std::unordered_set<std::string> added_text;
        std::size_t new_ids = 0;
        std::size_t id_limit = vocabulary.size();
        for (const auto& entry : json.at("added_tokens")) {
            const auto token = entry.at("content").get<std::string>();
            const auto id = static_cast<int32_t>(bounded_integer(
                entry.at("id"), static_cast<uint32_t>(vocabulary_limit), "added token id"));
            if (token.empty() || (token.front() != '<' && token.front() != '[') ||
                !added_ids.insert(id).second || !added_text.insert(token).second)
                throw std::invalid_argument("Invalid or duplicate Kandinsky 3 added token");
            const auto index = static_cast<std::size_t>(id);
            if (index < vocabulary.size()) {
                if (vocabulary.at(index).at(0) != token)
                    throw std::invalid_argument(
                        "Kandinsky 3 added token aliases a base vocabulary ID");
            } else {
                ++new_ids;
                id_limit = std::max(id_limit, index + 1);
            }
            if (const auto found = ids_.find(token); found != ids_.end() && found->second != id)
                throw std::invalid_argument("Conflicting Kandinsky 3 token ID");
            ids_.emplace(token, id);
            added_.push_back({token, id, entry.at("single_word").get<bool>()});
        }
        if (id_limit - vocabulary.size() != new_ids)
            throw std::invalid_argument("Kandinsky 3 added token IDs must be contiguous");
        std::stable_sort(added_.begin(), added_.end(), [](const auto& a, const auto& b) {
            return a.text.size() > b.text.size();
        });
    }

    std::vector<int32_t> encode(std::string_view text) const override {
        if (text.size() > 1024 * 1024)
            throw std::invalid_argument("Kandinsky 3 prompt exceeds one MiB");
        std::vector<int32_t> ids;
        std::string word;
        const auto flush = [&] {
            if (word.empty())
                return;
            if (word.compare(0, kMetaspace.size(), kMetaspace) != 0)
                word.insert(0, kMetaspace);
            const auto pieces = viterbi_encode(word, trie_, unknown_, unknown_score_);
            ids.insert(ids.end(), pieces.begin(), pieces.end());
            word.clear();
        };
        std::size_t next_added_offset = 0;
        for (std::size_t offset = 0; offset < text.size();) {
            auto added = offset >= next_added_offset && (text[offset] == '<' || text[offset] == '[')
                             ? std::find_if(added_.begin(), added_.end(),
                                            [&](const auto& token) {
                                                return text.compare(offset, token.text.size(),
                                                                    token.text) == 0;
                                            })
                             : added_.end();
            if (added != added_.end() && has_word_boundaries(text, offset, *added)) {
                flush();
                ids.push_back(added->id);
                offset += added->text.size();
                continue;
            }
            if (added != added_.end())
                next_added_offset = offset + added->text.size();
            const auto [codepoint, length] = utf8(text, offset);
            if (whitespace(codepoint)) {
                flush();
            } else {
                if (codepoint == 0x2581)
                    flush();
                word.append(text.substr(offset, length));
            }
            offset += length;
        }
        flush();
        return ids;
    }

    int32_t id_for_token(std::string_view token) const override {
        const auto found = ids_.find(std::string(token));
        return found == ids_.end() ? -1 : found->second;
    }

  private:
    struct AddedToken {
        std::string text;
        int32_t id;
        bool single_word;
    };

    bool is_word(char32_t value) const {
        const auto range = std::lower_bound(word_ranges_.begin(), word_ranges_.end(), value,
                                            [](const auto& r, char32_t v) { return r.second < v; });
        return range != word_ranges_.end() && range->first <= value;
    }

    bool has_word_boundaries(std::string_view text, std::size_t offset,
                             const AddedToken& token) const {
        if (!token.single_word)
            return true;
        std::size_t previous = offset;
        if (previous > 0) {
            --previous;
            while (previous > 0 && (static_cast<unsigned char>(text[previous]) & 0xC0) == 0x80)
                --previous;
            if (is_word(utf8(text, previous).first))
                return false;
        }
        const auto next = offset + token.text.size();
        return next == text.size() || !is_word(utf8(text, next).first);
    }

    Trie trie_;
    std::unordered_map<std::string, int32_t> ids_;
    std::vector<AddedToken> added_;
    std::vector<std::pair<char32_t, char32_t>> word_ranges_;
    int32_t unknown_{0};
    double unknown_score_{0.0};
};

} // namespace

PromptTokens tokenize_prompt(const ITokenizer& tokenizer, std::string_view prompt) {
    const auto tokens = tokenizer.encode(prompt);
    const auto count = std::min<std::size_t>(tokens.size(), kTokenLimit - 1);
    PromptTokens result{
        std::vector<int32_t>(kTokenLimit, 0),
        std::vector<int32_t>(kTokenLimit, 0),
    };
    std::copy_n(tokens.begin(), count, result.ids.begin());
    result.ids[count] = 1;
    std::fill_n(result.mask.begin(), count + 1, 1);
    return result;
}

std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* data, std::size_t size,
                                                   std::size_t vocabulary_limit) {
    return std::make_unique<UnigramTokenizer>(parse_json({data, size}), vocabulary_limit);
}

} // namespace trtmc::kandinsky3

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nystromformer/runtime/tokenizer.h"

#include "families/nystromformer/runtime/bundle_integer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace trtmc::nystromformer {
namespace {

struct Character {
    char32_t codepoint;
    std::size_t size;
};

Character read_character(std::string_view text, std::size_t pos) {
    const auto first = static_cast<unsigned char>(text[pos]);
    if (first < 0x80)
        return {first, 1};
    std::size_t size;
    char32_t value;
    char32_t minimum;
    if ((first & 0xe0) == 0xc0) {
        size = 2;
        value = first & 0x1f;
        minimum = 0x80;
    } else if ((first & 0xf0) == 0xe0) {
        size = 3;
        value = first & 0x0f;
        minimum = 0x800;
    } else if ((first & 0xf8) == 0xf0) {
        size = 4;
        value = first & 0x07;
        minimum = 0x10000;
    } else {
        throw std::invalid_argument("nystromformer input is not valid UTF-8");
    }
    if (size > text.size() - pos)
        throw std::invalid_argument("nystromformer input has a truncated UTF-8 character");
    for (std::size_t i = 1; i < size; ++i) {
        const auto byte = static_cast<unsigned char>(text[pos + i]);
        if ((byte & 0xc0) != 0x80)
            throw std::invalid_argument("nystromformer input is not valid UTF-8");
        value = (value << 6) | (byte & 0x3f);
    }
    if (value < minimum || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff))
        throw std::invalid_argument("nystromformer input is not valid UTF-8");
    return {value, size};
}

bool is_space(char32_t value) {
    return (value >= 9 && value <= 13) || value == 0x20 || value == 0x85 || value == 0xa0 ||
           value == 0x1680 || (value >= 0x2000 && value <= 0x200a) || value == 0x2028 ||
           value == 0x2029 || value == 0x202f || value == 0x205f || value == 0x3000;
}

std::size_t strip_end(std::string_view text) {
    std::size_t end = 0;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto character = read_character(text, pos);
        pos += character.size;
        if (!is_space(character.codepoint))
            end = pos;
    }
    return end;
}

constexpr std::string_view kMetaspace = "\xe2\x96\x81";
constexpr std::array<std::string_view, 5> kSpecials{"[CLS]", "[SEP]", "[MASK]", "<unk>", "<pad>"};

struct TrieNode {
    std::unordered_map<unsigned char, std::size_t> edges;
    int id = -1;
    double score = 0.0;
};

struct PathStep {
    double score = -std::numeric_limits<double>::infinity();
    std::size_t previous = 0;
    int id = -1;
};

class Unigram final : public Tokenizer {
  public:
    explicit Unigram(const nlohmann::json& data)
        : replacements_(data.at("unicode_replacements").get<decltype(replacements_)>()) {
        const auto& vocab = data.at("vocab");
        if (!vocab.is_array() || vocab.empty() || vocab.size() > std::numeric_limits<int>::max())
            throw std::runtime_error("invalid nystromformer vocabulary size");
        vocabulary_size_ = static_cast<int>(vocab.size());
        const auto& specials = data.at("specials");
        for (std::size_t i = 0; i < kSpecials.size(); ++i) {
            special_ids_[i] = bundle_integer(specials.at(std::string(kSpecials[i])),
                                             "special token", 0, vocabulary_size_ - 1);
            const int id = special_ids_[i];
            if (vocab.at(id).at(0) != kSpecials[i])
                throw std::runtime_error("invalid nystromformer special token");
        }
        double minimum = std::numeric_limits<double>::infinity();
        for (int id = 0; id < vocabulary_size_; ++id) {
            const auto& entry = vocab.at(id);
            const auto piece = entry.at(0).get<std::string>();
            const double score = entry.at(1).get<double>();
            if (piece.empty() || !std::isfinite(score))
                throw std::runtime_error("invalid nystromformer vocabulary entry");
            minimum = std::min(minimum, score);
            add_piece(piece, id, score);
        }
        unknown_score_ = minimum - 10.0;
    }

    int vocabulary_size() const override { return vocabulary_size_; }
    int mask_id() const override { return special_ids_[2]; }

    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const override {
        constexpr std::size_t kMaxTextBytes = 1 << 20;
        if (text.size() > kMaxTextBytes)
            throw std::invalid_argument("nystromformer text exceeds the input byte limit");
        if (max_tokens < 2)
            throw std::invalid_argument("nystromformer token limit needs room for [CLS] and [SEP]");
        const auto body_limit = max_tokens - 1;
        std::vector<std::int32_t> ids{special_ids_[0]};
        std::array<std::size_t, kSpecials.size()> next_special{};
        for (std::size_t start = 0; start < text.size();) {
            std::size_t next = text.size();
            std::size_t special = 0;
            for (std::size_t i = 0; i < kSpecials.size(); ++i) {
                if (start == 0 || next_special[i] < start)
                    next_special[i] = text.find(kSpecials[i], start);
                const auto found = next_special[i];
                if (found < next) {
                    next = found;
                    special = i;
                }
            }
            auto chunk = text.substr(start, next - start);
            if (next < text.size() && special == 2)
                chunk = chunk.substr(0, strip_end(chunk));
            encode_chunk(chunk, ids, body_limit);
            if (next == text.size())
                break;
            ids.push_back(special_ids_[special]);
            if (ids.size() > body_limit)
                throw std::invalid_argument(
                    "nystromformer tokenized text exceeds the engine profile");
            start = next + kSpecials[special].size();
        }
        ids.push_back(special_ids_[1]);
        return ids;
    }

  private:
    void add_piece(const std::string& piece, int id, double score) {
        std::size_t node = 0;
        for (const unsigned char byte : piece) {
            const auto [edge, inserted] = trie_[node].edges.try_emplace(byte, trie_.size());
            const auto child = edge->second;
            if (inserted)
                trie_.emplace_back();
            node = child;
        }
        if (trie_[node].id >= 0)
            throw std::runtime_error("duplicate nystromformer vocabulary entry");
        trie_[node].id = id;
        trie_[node].score = score;
    }

    std::string normalize(std::string_view text) const {
        std::string unicode;
        for (std::size_t i = 0; i < text.size();) {
            const auto pair = text.substr(i, 2);
            if (pair == "''" || pair == "``") {
                unicode += '"';
                i += 2;
                continue;
            }
            const auto length = read_character(text, i).size;
            const auto scalar = std::string(text.substr(i, length));
            const auto replacement = replacements_.find(scalar);
            unicode += replacement == replacements_.end() ? scalar : replacement->second;
            i += length;
        }
        return unicode;
    }

    void encode_chunk(std::string_view text, std::vector<std::int32_t>& ids,
                      std::size_t body_limit) const {
        const auto normalized = normalize(text);
        std::string_view remaining(normalized);
        for (std::size_t begin = 0, end = 0; end <= remaining.size();) {
            if (end == remaining.size() || is_space(read_character(remaining, end).codepoint)) {
                if (end > begin) {
                    encode_word(remaining.substr(begin, end - begin), ids);
                    if (ids.size() > body_limit)
                        throw std::invalid_argument(
                            "nystromformer tokenized text exceeds the engine profile");
                }
                if (end == remaining.size())
                    break;
                end += read_character(remaining, end).size;
                begin = end;
            } else {
                end += read_character(remaining, end).size;
            }
        }
    }

    void encode_word(std::string_view word, std::vector<std::int32_t>& ids) const {
        std::string metaspaced;
        if (word.substr(0, kMetaspace.size()) != kMetaspace)
            metaspaced += kMetaspace;
        metaspaced += word;
        const std::string_view segments(metaspaced);
        for (std::size_t start = 0; start < segments.size();) {
            const auto end = segments.find(kMetaspace, start + kMetaspace.size());
            const auto size = end == std::string_view::npos ? segments.size() - start : end - start;
            encode_segment(segments.substr(start, size), ids);
            start += size;
        }
    }

    void encode_segment(std::string_view text, std::vector<std::int32_t>& ids) const {
        std::vector<PathStep> path(text.size() + 1);
        path.front().score = 0.0;
        for (std::size_t start = 0; start < text.size();) {
            const auto character_size = read_character(text, start).size;
            if (!std::isfinite(path[start].score)) {
                start += character_size;
                continue;
            }
            bool has_scalar = false;
            std::size_t node = 0;
            auto relax = [&](std::size_t end, int id, double score) {
                const double total = path[start].score + score;
                if (total > path[end].score)
                    path[end] = {total, start, id};
            };
            for (std::size_t i = start; i < text.size(); ++i) {
                const auto edge = trie_[node].edges.find(static_cast<unsigned char>(text[i]));
                if (edge == trie_[node].edges.end())
                    break;
                node = edge->second;
                if (trie_[node].id >= 0) {
                    relax(i + 1, trie_[node].id, trie_[node].score);
                    has_scalar |= i + 1 == start + character_size;
                }
            }
            if (!has_scalar)
                relax(start + character_size, special_ids_[3], unknown_score_);
            start += character_size;
        }
        std::vector<int> reversed;
        for (std::size_t end = text.size(); end > 0; end = path[end].previous) {
            const auto id = path[end].id;
            if (id < 0)
                throw std::runtime_error("nystromformer found no Unigram tokenization path");
            if (id != special_ids_[3] || reversed.empty() || reversed.back() != id)
                reversed.push_back(id);
        }
        ids.insert(ids.end(), reversed.rbegin(), reversed.rend());
    }

    std::unordered_map<std::string, std::string> replacements_;
    std::vector<TrieNode> trie_{1};
    std::array<int, kSpecials.size()> special_ids_{};
    int vocabulary_size_ = 0;
    double unknown_score_ = 0;
};

} // namespace

std::unique_ptr<Tokenizer> make_tokenizer(std::string_view serialized) {
    return std::make_unique<Unigram>(nlohmann::json::parse(serialized));
}

} // namespace trtmc::nystromformer

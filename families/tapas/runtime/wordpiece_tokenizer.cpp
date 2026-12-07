/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/tapas/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace trtmc::tapas {
namespace {

// ─── UTF-8 helpers ───

char32_t utf8_to_char32(const std::string& text, std::size_t& pos) {
    const auto lead = static_cast<unsigned char>(text[pos++]);
    if (lead < 0x80)
        return lead;
    const auto invalid = [] { throw std::invalid_argument("TAPAS WordPiece input must be UTF-8"); };
    const auto width = lead < 0xE0 ? 2U : (lead < 0xF0 ? 3U : 4U);
    if (lead < 0xC2 || lead > 0xF4 || text.size() - pos < width - 1)
        invalid();
    char32_t codepoint = lead & (0x7F >> width);
    for (unsigned index = 1; index < width; ++index) {
        const auto continuation = static_cast<unsigned char>(text[pos++]);
        if ((continuation & 0xC0) != 0x80)
            invalid();
        codepoint = (codepoint << 6) | (continuation & 0x3F);
    }
    constexpr std::array<char32_t, 5> min{{0, 0, 0x80, 0x800, 0x10000}};
    if (codepoint < min[width] || codepoint > 0x10FFFF ||
        (codepoint >= 0xD800 && codepoint <= 0xDFFF))
        invalid();
    return codepoint;
}

inline std::string char32_to_utf8(char32_t cp) {
    std::string r;
    if (cp <= 0x7F) {
        r.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        r.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        r.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        r.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return r;
}

// The builder supplies Unicode properties and lowercase/NFD mappings.
enum Property { kSpace = 1, kControl = 2, kPunct = 4, kCased = 8, kIgnorable = 16 };

constexpr std::array<std::string_view, 6> kSpecialTokens{"[PAD]", "[UNK]",  "[CLS]",
                                                         "[SEP]", "[MASK]", "[EMPTY]"};

bool is_cjk(char32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) ||
           (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F) ||
           (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

unsigned unsigned_field(const nlohmann::json& value, unsigned maximum) {
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() > maximum)
        throw std::runtime_error("Invalid TAPAS tokenizer table integer");
    return value.get<unsigned>();
}

class UnicodeData {
  public:
    explicit UnicodeData(std::string_view source) {
        if (source.size() > 2 * 1024 * 1024)
            throw std::runtime_error("TAPAS Unicode data exceeds its size bound");
        const auto data = nlohmann::json::parse(source);
        const auto& ranges = data.at("ranges");
        const auto& mappings = data.at("mappings");
        if (!ranges.is_array() || !mappings.is_array() || ranges.size() > 10000 ||
            mappings.size() > 30000)
            throw std::runtime_error("Invalid TAPAS Unicode table shape");
        for (const auto& r : ranges) {
            if (!r.is_array() || r.size() != 3)
                throw std::runtime_error("Invalid TAPAS Unicode range");
            const auto first = unsigned_field(r[0], 0x10FFFF);
            const auto last = unsigned_field(r[1], 0x10FFFF);
            const auto property = unsigned_field(r[2], kPunct | kCased | kIgnorable);
            if (first > last || (!ranges_.empty() && first <= ranges_.back().last) ||
                (!property ||
                 ((property & (kSpace | kControl)) && property != kSpace && property != kControl)))
                throw std::runtime_error("Invalid TAPAS Unicode range");
            ranges_.push_back({first, last, property});
        }
        for (const auto& item : mappings) {
            if (!item.is_array() || item.size() != 2 || !item[1].is_string())
                throw std::runtime_error("Invalid TAPAS Unicode mapping");
            const auto c = unsigned_field(item[0], 0x10FFFF);
            const auto replacement = item[1].get<std::string>();
            if (replacement.size() > 64 || !mappings_.emplace(c, replacement).second)
                throw std::runtime_error("Invalid TAPAS Unicode mapping");
        }
    }

    unsigned property(char32_t character) const {
        const auto upper =
            std::upper_bound(ranges_.begin(), ranges_.end(), character,
                             [](auto value, const auto& range) { return value < range.first; });
        if (upper == ranges_.begin())
            return 0;
        const auto& range = *std::prev(upper);
        return character <= range.last ? range.property : 0;
    }

    std::string normalize_word(const std::u32string& word) const {
        std::vector<bool> followed_by_cased(word.size());
        bool next_cased = false;
        for (auto i = word.size(); i > 0;) {
            --i;
            followed_by_cased[i] = next_cased;
            const auto kind = property(word[i]);
            if (!(kind & kIgnorable))
                next_cased = (kind & kCased) != 0;
        }
        std::string result;
        bool previous_cased = false;
        for (std::size_t i = 0; i < word.size(); ++i) {
            const auto c = word[i];
            const auto mapping = mappings_.find(c);
            if (c == 0x3A3 && previous_cased && !followed_by_cased[i])
                result += char32_to_utf8(0x3C2);
            else if (mapping != mappings_.end())
                result += mapping->second;
            else
                result += char32_to_utf8(c);
            const auto kind = property(c);
            if (!(kind & kIgnorable))
                previous_cased = (kind & kCased) != 0;
        }
        return result;
    }

  private:
    struct Range {
        unsigned first, last, property;
    };
    std::vector<Range> ranges_;
    std::unordered_map<char32_t, std::string> mappings_;
};

class WordPieceTokenizer final : public ITokenizer {
  public:
    WordPieceTokenizer(std::string_view source, std::size_t vocab_size,
                       std::string_view unicode_data)
        : unicode_(unicode_data) {
        if (source.size() > 2 * 1024 * 1024)
            throw std::runtime_error("TAPAS tokenizer JSON exceeds its size bound");
        const auto json = nlohmann::json::parse(source);
        const auto& model = json.at("model");
        const auto& norm = json.at("normalizer");
        if (model.at("type") != "WordPiece" || model.at("unk_token") != "[UNK]" ||
            model.at("continuing_subword_prefix") != "##" ||
            model.at("max_input_chars_per_word") != 100 || norm.at("type") != "BertNormalizer" ||
            norm.at("clean_text") != true || norm.at("handle_chinese_chars") != true ||
            norm.at("lowercase") != true || !norm.at("strip_accents").is_null() ||
            json.at("pre_tokenizer").at("type") != "BertPreTokenizer" ||
            !json.at("post_processor").is_null())
            throw std::runtime_error("Unsupported TAPAS tokenizer configuration");
        read_vocab(model.at("vocab"), vocab_size);
        validate_specials(json.at("added_tokens"));
        unknown_id_ = id_for_token("[UNK]");
    }

    std::vector<std::int32_t> encode(const std::string& text) const override {
        std::vector<std::int32_t> tokens;
        std::size_t begin = 0;
        for (auto position = text.find('['); position != std::string::npos;
             position = text.find('[', position + 1)) {
            for (const auto special : kSpecialTokens) {
                if (text.compare(position, special.size(), special) != 0)
                    continue;
                encode_plain(text.substr(begin, position - begin), tokens);
                tokens.push_back(id_for_token(special));
                begin = position + special.size();
                break;
            }
        }
        encode_plain(text.substr(begin), tokens);
        return tokens;
    }

    std::int32_t id_for_token(std::string_view token) const override {
        const auto it = vocabulary_.find(std::string(token));
        return it == vocabulary_.end() ? -1 : it->second;
    }

  private:
    void read_vocab(const nlohmann::json& vocab, std::size_t size) {
        if (!vocab.is_object() || vocab.size() != size || size < kSpecialTokens.size() ||
            size > 30522)
            throw std::runtime_error("Invalid TAPAS WordPiece vocabulary size");
        std::vector<bool> used(size);
        for (const auto& [token, id] : vocab.items()) {
            const auto token_id = unsigned_field(id, static_cast<unsigned>(size - 1));
            if (token.empty() || used[token_id])
                throw std::runtime_error("Invalid or duplicate TAPAS WordPiece entry");
            used[token_id] = true;
            vocabulary_.emplace(token, static_cast<std::int32_t>(token_id));
        }
    }

    void validate_specials(const nlohmann::json& tokens) const {
        if (!tokens.is_array() || tokens.size() != kSpecialTokens.size())
            throw std::runtime_error("Invalid TAPAS WordPiece special token list");
        std::array<bool, kSpecialTokens.size()> seen{};
        for (const auto& token : tokens) {
            const auto content = token.at("content").get<std::string>();
            const auto position = std::find(kSpecialTokens.begin(), kSpecialTokens.end(), content);
            const auto id = id_for_token(content);
            if (position == kSpecialTokens.end() || id < 0 ||
                unsigned_field(token.at("id"), 30521) != static_cast<unsigned>(id) ||
                token.at("normalized") != false || token.at("special") != true ||
                token.at("single_word") != false || token.at("lstrip") != false ||
                token.at("rstrip") != false)
                throw std::runtime_error("Invalid TAPAS WordPiece special token");
            const auto index = static_cast<std::size_t>(position - kSpecialTokens.begin());
            if (seen[index])
                throw std::runtime_error("Duplicate TAPAS WordPiece special token");
            seen[index] = true;
        }
    }

    void encode_plain(const std::string& text, std::vector<std::int32_t>& tokens) const {
        std::u32string word;
        auto flush = [&] {
            if (!word.empty()) {
                encode_normalized_word(unicode_.normalize_word(word), tokens);
                word.clear();
            }
        };
        std::size_t pos = 0;
        while (pos < text.size()) {
            const auto codepoint = utf8_to_char32(text, pos);
            const auto property = unicode_.property(codepoint);
            if (property == kControl)
                continue;
            if (property == kSpace) {
                flush();
                continue;
            }
            const bool separator = is_cjk(codepoint);
            if (separator)
                flush();
            word.push_back(codepoint);
            if (separator)
                flush();
        }
        flush();
    }

    void encode_normalized_word(const std::string& word, std::vector<std::int32_t>& tokens) const {
        std::size_t begin = 0;
        for (std::size_t pos = 0; pos < word.size();) {
            const auto start = pos;
            if (unicode_.property(utf8_to_char32(word, pos)) & kPunct) {
                tokenize_word(word.substr(begin, start - begin), tokens);
                tokenize_word(word.substr(start, pos - start), tokens);
                begin = pos;
            }
        }
        tokenize_word(word.substr(begin), tokens);
    }

    void tokenize_word(const std::string& word, std::vector<std::int32_t>& output) const {
        std::vector<std::size_t> boundaries{0};
        for (std::size_t position = 0; position < word.size();) {
            (void)utf8_to_char32(word, position);
            boundaries.push_back(position);
            if (boundaries.size() > 101) {
                output.push_back(unknown_id_);
                return;
            }
        }
        std::vector<std::int32_t> pieces;
        for (std::size_t first = 0; first + 1 < boundaries.size();) {
            auto last = boundaries.size() - 1;
            for (; last > first; --last) {
                auto key = word.substr(boundaries[first], boundaries[last] - boundaries[first]);
                if (first != 0)
                    key.insert(0, "##");
                const auto id = id_for_token(key);
                if (id >= 0) {
                    pieces.push_back(id);
                    break;
                }
            }
            if (last == first) {
                output.push_back(unknown_id_);
                return;
            }
            first = last;
        }
        output.insert(output.end(), pieces.begin(), pieces.end());
    }

    UnicodeData unicode_;
    std::unordered_map<std::string, std::int32_t> vocabulary_;
    std::int32_t unknown_id_ = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateWordPieceTokenizer(std::string_view tokenizer_data,
                                                     std::size_t vocab_size,
                                                     std::string_view unicode_data) {
    return std::make_unique<WordPieceTokenizer>(tokenizer_data, vocab_size, unicode_data);
}

} // namespace trtmc::tapas

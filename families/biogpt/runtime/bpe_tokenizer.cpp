/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/biogpt/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::biogpt {
namespace {
using Json = nlohmann::json;
using Text = icu::UnicodeString;

Text unicode(const std::string& value) {
    return Text::fromUTF8(value);
}
std::string utf8(const Text& value) {
    std::string out;
    value.toUTF8String(out);
    return out;
}

bool space(UChar32 c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f ||
           c == 0x205f || c == 0x3000;
}

std::vector<std::string> split(const std::string& value) {
    const auto text = unicode(value);
    std::vector<std::string> words;
    int32_t first = 0;
    for (int32_t i = 0; i < text.length();) {
        const auto c = text.char32At(i);
        if (space(c)) {
            if (i > first)
                words.push_back(utf8(text.tempSubStringBetween(first, i)));
            first = i + U16_LENGTH(c);
        }
        i += U16_LENGTH(c);
    }
    if (first < text.length())
        words.push_back(utf8(text.tempSubString(first)));
    return words;
}

std::string join(const std::vector<std::string>& values) {
    std::string result;
    for (const auto& value : values) {
        if (!result.empty())
            result += ' ';
        result += value;
    }
    return result;
}

std::unordered_set<UChar32> characters(const std::string& value) {
    const auto text = unicode(value);
    std::unordered_set<UChar32> result;
    for (int32_t i = 0; i < text.length();) {
        const auto c = text.char32At(i);
        result.insert(c);
        i += U16_LENGTH(c);
    }
    return result;
}

void replace_literal(std::string& value, const std::string& from, const std::string& to) {
    std::size_t position = 0;
    while ((position = value.find(from, position)) != std::string::npos) {
        value.replace(position, from.size(), to);
        position += to.size();
    }
}

constexpr std::string_view kDot = "DOT";
constexpr std::string_view kDotMulti = "DOTMULTI";

std::string replace_multidots(const std::string& text) {
    std::string result;
    // The first Moses substitution consumes the character immediately after a final dot.
    auto consumed = std::string::npos;
    for (std::size_t i = 0; i < text.size();) {
        // A literal DOTMULTI followed by one dot is also interpreted by Moses.
        const auto after_marker = i + kDotMulti.size();
        if (after_marker < text.size() && text[after_marker] == '.' &&
            (after_marker + 1 == text.size() || text[after_marker + 1] != '.') &&
            text.compare(i, kDotMulti.size(), kDotMulti) == 0) {
            result += "DOTDOTMULTI";
            const auto start = i;
            i = after_marker + 1;
            if (start != consumed && i < text.size()) {
                result += ' ';
                consumed = i;
            }
            continue;
        }
        if (text[i] != '.' || i + 1 == text.size() || text[i + 1] != '.') {
            result += text[i++];
            continue;
        }
        result += ' ';
        const auto start = i++;
        do {
            result += kDot;
            ++i;
        } while (i < text.size() && text[i] == '.');
        result += kDotMulti;
        if (i < text.size()) {
            result += ' ';
            if (i - start == 2)
                consumed = i;
        }
    }
    return result;
}

std::string restore_multidots(const std::string& text) {
    constexpr std::string_view suffix = "MULTI";
    std::string result;
    for (std::size_t i = 0; i < text.size();) {
        const auto begin = i;
        while (text.compare(i, kDot.size(), kDot) == 0)
            i += kDot.size();
        if (i == begin) {
            result += text[i++];
        } else if (text.compare(i, suffix.size(), suffix) == 0) {
            result.append((i - begin) / kDot.size(), '.');
            i += suffix.size();
        } else {
            result.append(text, begin, i - begin);
        }
    }
    return result;
}

class Rule {
  public:
    Rule(const std::string& expression, const std::string& replacement) {
        std::string pattern;
        bool inside_class = false;
        const std::string spaces = "\\u0009-\\u000d\\u001c-\\u0020\\u0085\\u00a0\\u1680\\u2000-"
                                   "\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
        for (std::size_t i = 0; i < expression.size(); ++i) {
            const char c = expression[i];
            if (c == '\\' && i + 1 < expression.size()) {
                const char next = expression[++i];
                if (next == 's')
                    pattern += inside_class ? spaces : "[" + spaces + "]";
                else {
                    pattern += '\\';
                    pattern += next;
                }
            } else {
                if (c == '[')
                    inside_class = true;
                if (c == ']')
                    inside_class = false;
                pattern += c;
            }
        }
        UErrorCode status = U_ZERO_ERROR;
        pattern_.reset(icu::RegexPattern::compile(unicode(pattern), 0, status));
        if (U_FAILURE(status) || !pattern_)
            throw std::invalid_argument("biogpt invalid Moses expression");
        std::string converted;
        for (std::size_t i = 0; i < replacement.size(); ++i) {
            if (replacement[i] == '\\' && i + 1 < replacement.size() && replacement[i + 1] >= '1' &&
                replacement[i + 1] <= '9') {
                converted += '$';
                converted += replacement[++i];
            } else {
                if (replacement[i] == '$' || replacement[i] == '\\')
                    converted += '\\';
                converted += replacement[i];
            }
        }
        replacement_ = unicode(converted);
    }
    explicit Rule(const Json& pair)
        : Rule(pair.at(0).get<std::string>(), pair.at(1).get<std::string>()) {}
    std::string apply(const std::string& input) const {
        UErrorCode status = U_ZERO_ERROR;
        const auto text = unicode(input);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(text, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("biogpt Moses replacement failed");
        const auto result = matcher->replaceAll(replacement_, status);
        if (U_FAILURE(status))
            throw std::runtime_error("biogpt Moses replacement failed");
        return utf8(result);
    }
    bool matches(const std::string& input) const {
        UErrorCode status = U_ZERO_ERROR;
        const auto text = unicode(input);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(text, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("biogpt Moses match failed");
        const bool result = matcher->find(status);
        if (U_FAILURE(status))
            throw std::runtime_error("biogpt Moses match failed");
        return result;
    }

  private:
    std::unique_ptr<icu::RegexPattern> pattern_;
    Text replacement_;
};

class Tokenizer final : public ITokenizer {
  public:
    Tokenizer(const Json& spec, bool add_special)
        : add_special_(add_special), alpha_(characters(spec.at("alpha"))),
          lower_(characters(spec.at("lower"))),
          detok_alpha_(characters(spec.at("detokenizer_alpha"))),
          currency_("^[" + spec.at("currency").get<std::string>() + "\\(\\[\\{¿¡]+$", ""),
          punct_(R"(^[,.?!:;\\%}\]\)]+$)", ""), quote_("^[\\'\\\"„“`]+$", "") {
        if (spec.at("schema_version") != 1)
            throw std::invalid_argument("biogpt invalid tokenizer schema");
        vocab_ = spec.at("vocab").get<decltype(vocab_)>();
        decoded_.resize(vocab_.size());
        for (const auto& [piece, id] : vocab_) {
            if (id < 0 || id >= static_cast<int32_t>(decoded_.size()))
                throw std::invalid_argument("biogpt invalid vocabulary ID");
            decoded_[id] = piece;
        }
        for (const auto& merge : spec.at("merges"))
            ranks_[merge.at(0).get<std::string>() + '\x1f' + merge.at(1).get<std::string>()] =
                merge.at(2);
        for (auto it = spec.at("rules").begin(); it != spec.at("rules").end(); ++it)
            rules_.emplace(it.key(), Rule(it.value()));
        for (const auto& rule : spec.at("apostrophes"))
            apostrophes_.emplace_back(rule);
        for (const auto& rule : spec.at("escape"))
            escape_.emplace_back(rule);
        for (const auto& rule : spec.at("unescape"))
            unescape_.emplace_back(rule);
        for (const auto& prefix : spec.at("prefixes"))
            prefixes_.insert(prefix.get<std::string>());
        for (const auto& prefix : spec.at("numeric_prefixes"))
            numeric_.insert(prefix.get<std::string>());
        const auto& ranges = spec.at("cjk_ranges");
        if (!ranges.is_array())
            throw std::invalid_argument("biogpt invalid CJK ranges");
        for (const auto& range : ranges) {
            if (!range.is_array() || range.size() != 2 || !range[0].is_number_integer() ||
                !range[1].is_number_integer())
                throw std::invalid_argument("biogpt CJK range requires two integer endpoints");
            const auto first = range[0].get<std::uint64_t>();
            const auto last = range[1].get<std::uint64_t>();
            if (first >= last || last > 0x10ffff ||
                (!cjk_.empty() && first < static_cast<std::uint64_t>(cjk_.back()[1])))
                throw std::invalid_argument("biogpt CJK ranges must be ordered Unicode intervals");
            cjk_.push_back({static_cast<UChar32>(first), static_cast<UChar32>(last)});
        }
    }

    std::vector<int32_t> encode(const std::string& text) const override {
        std::vector<int32_t> ids;
        if (add_special_)
            ids.push_back(vocab_.at("</s>"));
        auto encode_span = [&](std::size_t start, std::size_t end) {
            if (start == end)
                return;
            for (const auto& word : moses(text.substr(start, end - start)))
                for (const auto& piece : bpe(word))
                    ids.push_back(id_for_token(piece));
        };
        std::size_t start = 0;
        for (auto pos = text.find('<'); pos != std::string::npos; pos = text.find('<', pos)) {
            const std::string_view tail(text.data() + pos, text.size() - pos);
            const auto special = std::find_if(kSpecialTokens.begin(), kSpecialTokens.end(),
                                              [&](const std::string_view token) {
                                                  return tail.substr(0, token.size()) == token;
                                              });
            if (special == kSpecialTokens.end()) {
                ++pos;
                continue;
            }
            encode_span(start, pos);
            ids.push_back(vocab_.at(std::string(*special)));
            pos += special->size();
            start = pos;
        }
        encode_span(start, text.size());
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string text;
        for (auto id : ids) {
            if (id >= 0 && id <= 3)
                continue;
            auto piece = token_for_id(id);
            replace_literal(piece, " ", "");
            replace_literal(piece, "</w>", " ");
            text += piece;
        }
        text = " " + join(split(text)) + " ";
        replace_literal(text, " @-@ ", "-");
        for (const auto& rule : unescape_)
            text = rule.apply(text);
        const auto words = split(text);
        std::unordered_map<std::string, int> quote_counts;
        std::string output, prepend = " ";
        for (std::size_t i = 0; i < words.size(); ++i) {
            const auto& word = words[i];
            const auto u = unicode(word);
            const auto first = u.char32At(0);
            if (is_cjk(first)) {
                const auto previous = i ? unicode(words[i - 1]) : Text();
                const bool consecutive =
                    i && is_cjk(previous.char32At(previous.moveIndex32(previous.length(), -1)));
                output += (consecutive ? "" : prepend) + word;
                prepend = " ";
            } else if (currency_.matches(word)) {
                output += prepend + word;
                prepend = "";
            } else if (punct_.matches(word)) {
                output += word;
                prepend = " ";
            } else if (i > 0 && first == '\'' && u.countChar32() > 1 &&
                       detok_alpha_.count(u.char32At(1))) {
                output += word;
                prepend = " ";
            } else if (quote_.matches(word)) {
                const auto chars = characters(word);
                const bool curly = std::all_of(chars.begin(), chars.end(), [](auto c) {
                    return c == 0x201e || c == 0x201c || c == 0x201d;
                });
                auto& count = quote_counts[curly ? "\"" : word];
                if (count % 2 == 0) {
                    if (word == "'" && i > 0 && !words[i - 1].empty() &&
                        words[i - 1].back() == 's') {
                        output += word;
                        prepend = " ";
                    } else {
                        output += prepend + word;
                        prepend = "";
                        ++count;
                    }
                } else {
                    output += word;
                    prepend = " ";
                    ++count;
                }
            } else {
                output += prepend + word;
                prepend = " ";
            }
        }
        return join(split(output));
    }

    int32_t id_for_token(std::string_view token) const override {
        const auto it = vocab_.find(std::string(token));
        return it == vocab_.end() ? vocab_.at("<unk>") : it->second;
    }
    std::string token_for_id(int32_t id) const override {
        return id >= 0 && id < static_cast<int32_t>(decoded_.size()) ? decoded_[id] : "<unk>";
    }

  private:
    static constexpr std::array<std::string_view, 4> kSpecialTokens{"<s>", "<pad>", "</s>",
                                                                    "<unk>"};

    bool is_cjk(UChar32 c) const {
        for (const auto& [start, end] : cjk_) {
            if (c < end)
                return c > start;
        }
        return false;
    }
    std::vector<std::string> moses(std::string text) const {
        auto apply = [&](const char* name) { text = rules_.at(name).apply(text); };
        apply("DEDUPLICATE_SPACE");
        apply("ASCII_JUNK");
        text = join(split(text));
        apply("PAD_NOT_ISALNUM");
        apply("AGGRESSIVE_HYPHEN_SPLIT");
        text = replace_multidots(text);
        apply("COMMA_SEPARATE_1");
        apply("COMMA_SEPARATE_2");
        apply("COMMA_SEPARATE_3");
        for (const auto& rule : apostrophes_)
            text = rule.apply(text);
        auto words = split(text);
        for (std::size_t i = 0; i < words.size(); ++i) {
            auto& word = words[i];
            if (word.size() <= 1 || word.back() != '.')
                continue;
            const auto prefix = word.substr(0, word.size() - 1);
            const auto chars = characters(prefix);
            const bool alpha =
                std::any_of(chars.begin(), chars.end(), [&](auto c) { return alpha_.count(c); });
            const bool next_lower =
                i + 1 < words.size() && lower_.count(unicode(words[i + 1]).char32At(0));
            const bool next_number =
                i + 1 < words.size() && words[i + 1][0] >= '0' && words[i + 1][0] <= '9';
            if (!((prefix.find('.') != std::string::npos && alpha) ||
                  (prefixes_.count(prefix) && !numeric_.count(prefix)) || next_lower ||
                  (numeric_.count(prefix) && next_number)))
                word = prefix + " .";
        }
        text = join(split(join(words)));
        apply("TRAILING_DOT_APOSTROPHE");
        text = restore_multidots(text);
        for (const auto& rule : escape_)
            text = rule.apply(text);
        return split(text);
    }
    std::vector<std::string> bpe(const std::string& value) const {
        const auto text = unicode(value);
        std::vector<std::string> pieces;
        for (int32_t i = 0; i < text.length();) {
            const auto count = U16_LENGTH(text.char32At(i));
            pieces.push_back(utf8(text.tempSubString(i, count)));
            i += count;
        }
        if (pieces.empty())
            return pieces;
        pieces.back() += "</w>";
        while (pieces.size() > 1) {
            int rank = std::numeric_limits<int>::max();
            std::string first, second;
            for (std::size_t i = 1; i < pieces.size(); ++i) {
                const auto found = ranks_.find(pieces[i - 1] + '\x1f' + pieces[i]);
                if (found != ranks_.end() && found->second < rank) {
                    rank = found->second;
                    first = pieces[i - 1];
                    second = pieces[i];
                }
            }
            if (rank == std::numeric_limits<int>::max())
                break;
            std::vector<std::string> merged;
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                if (i + 1 < pieces.size() && pieces[i] == first && pieces[i + 1] == second) {
                    merged.push_back(first + second);
                    ++i;
                } else
                    merged.push_back(pieces[i]);
            }
            pieces = std::move(merged);
        }
        return pieces;
    }
    bool add_special_;
    std::unordered_map<std::string, int32_t> vocab_, ranks_;
    std::vector<std::string> decoded_;
    std::unordered_map<std::string, Rule> rules_;
    std::vector<Rule> apostrophes_, escape_, unescape_;
    std::unordered_set<UChar32> alpha_, lower_, detok_alpha_;
    std::unordered_set<std::string> prefixes_, numeric_;
    std::vector<std::array<UChar32, 2>> cjk_;
    Rule currency_, punct_, quote_;
};
} // namespace

std::unique_ptr<ITokenizer> CreateBpeTokenizer(const char* data, std::size_t size,
                                               bool add_special) {
    return std::make_unique<Tokenizer>(Json::parse(data, data + size), add_special);
}
} // namespace trtmc::biogpt

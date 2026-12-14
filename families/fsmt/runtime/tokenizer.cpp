/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fsmt/runtime/tokenizer.h"

#include "families/fsmt/runtime/bundle_json.h"

#include <algorithm>
#include <array>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/ustring.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::fsmt {
namespace {

using Json = nlohmann::json;
using Unicode = icu::UnicodeString;
using Pattern = std::unique_ptr<const icu::RegexPattern>;

constexpr std::array<std::string_view, 4> kSpecial = {"<s>", "<pad>", "</s>", "<unk>"};
constexpr std::size_t kMaxTokenBytes = 4096;
constexpr std::size_t kMaxPromptBytes = 16384;

Unicode unicode(std::string_view text) {
    if (text.size() > 20 * 1024 * 1024)
        throw std::invalid_argument("FSMT tokenizer string is too large");
    std::vector<UChar> buffer(text.size() + 1);
    UErrorCode status = U_ZERO_ERROR;
    std::int32_t written{};
    u_strFromUTF8(buffer.data(), static_cast<std::int32_t>(buffer.size()), &written, text.data(),
                  static_cast<std::int32_t>(text.size()), &status);
    if (U_FAILURE(status))
        throw std::invalid_argument("FSMT tokenizer received invalid UTF-8");
    return {buffer.data(), written};
}

std::string utf8(const Unicode& value) {
    std::string text;
    return value.toUTF8String(text);
}

Pattern compile(const Json& value) {
    const auto& text = value.get_ref<const std::string&>();
    if (text.empty() || text.size() > 131072)
        throw std::invalid_argument("Invalid FSMT Moses pattern size");
    UErrorCode status = U_ZERO_ERROR;
    Pattern result(icu::RegexPattern::compile(unicode(text), 0, status));
    if (U_FAILURE(status) || !result)
        throw std::invalid_argument(std::string("Invalid FSMT Moses pattern: ") +
                                    u_errorName(status));
    return result;
}

struct Rule {
    Pattern pattern;
    Unicode replacement;
};

std::vector<Rule> rules(const Json& data, const char* name) {
    const auto& entries = data.at(name);
    if (!entries.is_array() || entries.size() > 128)
        throw std::invalid_argument("Invalid FSMT Moses rule list");
    std::vector<Rule> result;
    for (const auto& entry : entries) {
        if (!entry.is_array() || entry.size() != 2)
            throw std::invalid_argument("Invalid FSMT Moses rule");
        const auto& replacement = entry.at(1).get_ref<const std::string&>();
        if (replacement.size() > 128)
            throw std::invalid_argument("FSMT Moses replacement is too long");
        result.push_back({compile(entry.at(0)), unicode(replacement)});
    }
    return result;
}

std::unique_ptr<icu::RegexMatcher> matcher(const Pattern& pattern, const Unicode& text,
                                           UErrorCode& status) {
    std::unique_ptr<icu::RegexMatcher> result(pattern->matcher(text, status));
    if (U_FAILURE(status) || !result)
        throw std::runtime_error("Failed to initialize FSMT Moses matcher");
    result->setTimeLimit(100, status);
    result->setStackLimit(1 << 20, status);
    return result;
}

Unicode replace(const Unicode& text, const Rule& rule) {
    UErrorCode status = U_ZERO_ERROR;
    auto regex = matcher(rule.pattern, text, status);
    auto result = regex->replaceAll(rule.replacement, status);
    if (U_FAILURE(status) || result.length() > 1024 * 1024)
        throw std::runtime_error("FSMT Moses substitution failed or exceeded its bounds");
    return result;
}

Unicode apply(Unicode text, const std::vector<Rule>& replacements) {
    for (const auto& rule : replacements)
        text = replace(text, rule);
    return text;
}

bool matches(const Pattern& pattern, const Unicode& text) {
    UErrorCode status = U_ZERO_ERROR;
    const bool result = matcher(pattern, text, status)->matches(status);
    if (U_FAILURE(status))
        throw std::runtime_error("FSMT Moses match failed");
    return result;
}

std::vector<std::string> words(const Unicode& text) {
    std::vector<std::string> output;
    std::int32_t start = 0;
    for (std::int32_t index = 0; index < text.length();) {
        const auto cp = text.char32At(index);
        if (u_isWhitespace(cp) || u_isUWhiteSpace(cp)) {
            if (index > start)
                output.push_back(utf8(text.tempSubStringBetween(start, index)));
            start = index + U16_LENGTH(cp);
        }
        index += U16_LENGTH(cp);
    }
    if (start < text.length())
        output.push_back(utf8(text.tempSubString(start)));
    return output;
}

bool nonprinting(UChar32 cp) {
    switch (u_charType(cp)) {
    case U_CONTROL_CHAR:
    case U_FORMAT_CHAR:
    case U_UNASSIGNED:
    case U_PRIVATE_USE_CHAR:
    case U_SURROGATE:
        return true;
    default:
        return false;
    }
}

std::string pair_key(std::string_view left, std::string_view right) {
    std::string result(left);
    result.push_back('\0');
    result.append(right);
    return result;
}

std::vector<std::string> vocabulary(const Json& data, std::size_t size) {
    if (!data.is_array() || data.size() != size)
        throw std::invalid_argument("Unexpected FSMT vocabulary size");
    auto tokens = data.get<std::vector<std::string>>();
    std::unordered_set<std::string_view> seen;
    for (const auto& token : tokens) {
        if (token.empty() || token.size() > kMaxTokenBytes || token.find('\0') != token.npos ||
            !seen.insert(token).second)
            throw std::invalid_argument("Invalid FSMT vocabulary token");
    }
    if (!std::equal(kSpecial.begin(), kSpecial.end(), tokens.begin()))
        throw std::invalid_argument("Invalid FSMT special tokens");
    return tokens;
}

} // namespace

struct Tokenizer::Impl {
    explicit Impl(const Json& payload, std::size_t size) {
        const auto source = vocabulary(payload.at("source"), size);
        for (std::size_t i = 0; i < source.size(); ++i)
            ids.emplace(source[i], static_cast<std::int32_t>(i));
        target = vocabulary(payload.at("target"), size);
        const auto& merges = payload.at("merges");
        if (!merges.is_array() || merges.size() > 100000)
            throw std::invalid_argument("Invalid FSMT merge table size");
        for (const auto& pair : merges) {
            if (!pair.is_array() || pair.size() != 2)
                throw std::invalid_argument("Invalid FSMT merge pair");
            const auto& a = pair.at(0).get_ref<const std::string&>();
            const auto& b = pair.at(1).get_ref<const std::string&>();
            if (a.empty() || b.empty() || a.size() > kMaxTokenBytes || b.size() > kMaxTokenBytes ||
                a.find('\0') != a.npos || b.find('\0') != b.npos ||
                !ranks.emplace(pair_key(a, b), ranks.size()).second)
                throw std::invalid_argument("Invalid or duplicate FSMT merge pair");
        }

        const auto& moses = payload.at("moses");
        normalization = rules(moses, "normalize");
        splitting = rules(moses, "split");
        apostrophe = rules(moses, "apostrophe");
        escape = rules(moses, "escape");
        unescape = rules(moses, "unescape");
        dots = rules(moses, "dots");
        if (dots.size() != 3 || escape.empty())
            throw std::invalid_argument("Invalid FSMT dot rules");
        alpha = unicode(moses.at("alpha").get_ref<const std::string&>());
        lower = unicode(moses.at("lower").get_ref<const std::string&>());
        prefixes = moses.at("prefixes").get<std::unordered_set<std::string>>();
        numeric = moses.at("numeric_prefixes").get<std::unordered_set<std::string>>();
        cjk = moses.at("cjk").get<std::vector<std::array<UChar32, 2>>>();
        currency = compile(moses.at("currency"));
        punctuation = compile(moses.at("punctuation"));
        quotes = compile(moses.at("quotes"));
    }

    Unicode split_periods(const Unicode& text) const {
        const auto tokens = words(text);
        std::string output;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const auto& token = tokens[i];
            if (!output.empty())
                output.push_back(' ');
            if (token.size() < 2 || token.back() != '.') {
                output.append(token);
                continue;
            }
            const auto prefix = token.substr(0, token.size() - 1);
            const auto first = i + 1 < tokens.size() ? unicode(tokens[i + 1]).char32At(0) : 0;
            const auto value = unicode(prefix);
            bool has_alpha = false;
            for (std::int32_t j = 0; j < value.length() && !has_alpha; j = value.moveIndex32(j, 1))
                has_alpha = alpha.indexOf(value.char32At(j)) >= 0;
            const bool keep = (prefix.find('.') != prefix.npos && has_alpha) ||
                              (prefixes.count(prefix) && !numeric.count(prefix)) ||
                              lower.indexOf(first) >= 0 ||
                              (first >= '0' && first <= '9' && numeric.count(prefix));
            output.append(prefix).append(keep ? "." : " .");
        }
        return unicode(output);
    }

    std::vector<std::string> tokenize(std::string_view input) const {
        auto text = apply(unicode(input), normalization);
        text.trim();
        Unicode clean;
        for (std::int32_t i = 0; i < text.length();) {
            const auto cp = text.char32At(i);
            if (!nonprinting(cp))
                clean.append(cp);
            i += U16_LENGTH(cp);
        }
        text = apply(std::move(clean), splitting);
        text.trim();
        const Unicode dot_marker("DOTMULTI.");
        text = replace(text, dots[0]);
        for (std::size_t i = 0; text.indexOf(dot_marker) >= 0; ++i) {
            if (i >= kMaxTokenBytes)
                throw std::invalid_argument("FSMT source contains an oversized punctuation run");
            text = replace(replace(text, dots[1]), dots[2]);
        }
        text = split_periods(apply(std::move(text), apostrophe));
        text = replace(text, escape.front());
        while (text.indexOf(Unicode("DOTDOTMULTI")) >= 0)
            text.findAndReplace(Unicode("DOTDOTMULTI"), dot_marker);
        text.findAndReplace(Unicode("DOTMULTI"), Unicode("."));
        for (std::size_t i = 1; i < escape.size(); ++i)
            text = replace(text, escape[i]);
        return words(text);
    }

    void append_word(const std::string& word, std::vector<std::int32_t>& output,
                     std::size_t capacity) const {
        const auto text = unicode(word);
        if (text.countChar32() > 1024)
            throw std::invalid_argument("FSMT source word exceeds 1024 Unicode characters");
        std::vector<std::string> symbols;
        for (std::int32_t i = 0; i < text.length();) {
            const auto next = text.moveIndex32(i, 1);
            symbols.push_back(utf8(text.tempSubStringBetween(i, next)));
            i = next;
        }
        symbols.back().append("</w>");
        while (symbols.size() > 1) {
            std::size_t best = symbols.size();
            std::size_t priority = ranks.size();
            for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto rank = ranks.find(pair_key(symbols[i], symbols[i + 1]));
                if (rank != ranks.end() && rank->second < priority) {
                    best = i;
                    priority = rank->second;
                }
            }
            if (best == symbols.size())
                break;
            const auto first = symbols[best];
            const auto second = symbols[best + 1];
            std::vector<std::string> merged;
            for (std::size_t i = 0; i < symbols.size(); ++i) {
                if (i + 1 < symbols.size() && symbols[i] == first && symbols[i + 1] == second) {
                    merged.push_back(first + second);
                    ++i;
                } else {
                    merged.push_back(std::move(symbols[i]));
                }
            }
            symbols = std::move(merged);
        }
        if (symbols.size() > capacity - output.size())
            throw std::invalid_argument("FSMT source exceeds token capacity");
        for (const auto& symbol : symbols) {
            const auto found = ids.find(symbol);
            output.push_back(found == ids.end() ? 3 : found->second);
        }
    }

    bool is_cjk(UChar32 value) const {
        return std::any_of(cjk.begin(), cjk.end(), [value](const auto& range) {
            return range[0] <= value && value <= range[1];
        });
    }

    std::unordered_map<std::string, std::int32_t> ids;
    std::vector<std::string> target;
    std::unordered_map<std::string, std::size_t> ranks;
    std::vector<Rule> normalization, splitting, apostrophe, escape, unescape, dots;
    Unicode alpha, lower;
    std::unordered_set<std::string> prefixes, numeric;
    std::vector<std::array<UChar32, 2>> cjk;
    Pattern currency, punctuation, quotes;
};

Tokenizer::Tokenizer(std::string_view bundle, std::size_t vocab) {
    if (bundle.empty() || bundle.size() > 20 * 1024 * 1024 || vocab < kSpecial.size() ||
        vocab > 42024)
        throw std::invalid_argument("Invalid FSMT tokenizer limits");
    impl_ = std::make_unique<Impl>(parse_bundle_json(bundle), vocab);
}

Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t capacity) const {
    if (text.size() > kMaxPromptBytes || capacity == 0)
        throw std::invalid_argument("FSMT source text exceeds input limits");
    std::vector<std::int32_t> output;
    while (!text.empty()) {
        auto offset = text.size();
        std::size_t special = 0;
        for (std::size_t i = 0; i < kSpecial.size(); ++i) {
            const auto pos = text.find(kSpecial[i]);
            if (pos < offset) {
                offset = pos;
                special = i;
            }
        }
        for (const auto& token : impl_->tokenize(text.substr(0, offset)))
            impl_->append_word(token, output, capacity - 1);
        if (offset == text.size())
            break;
        if (output.size() == capacity - 1)
            throw std::invalid_argument("FSMT source exceeds token capacity");
        output.push_back(static_cast<std::int32_t>(special));
        text.remove_prefix(offset + kSpecial[special].size());
    }
    output.push_back(2);
    return output;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& tokens) const {
    Unicode text;
    for (const auto id : tokens) {
        if (id < 0 || static_cast<std::size_t>(id) >= impl_->target.size())
            throw std::runtime_error("FSMT decoder returned an invalid token ID");
        if (id >= static_cast<std::int32_t>(kSpecial.size())) {
            auto token = unicode(impl_->target[id]);
            token.findAndReplace(Unicode(" "), Unicode());
            text.append(token);
        }
    }
    text.findAndReplace(Unicode("</w>"), Unicode(" "));
    Unicode padded(" ");
    padded.append(text).append(Unicode(" "));
    const auto parts = words(apply(std::move(padded), impl_->unescape));
    std::map<std::string, bool> active_quotes;
    std::string output;
    bool space = false;
    bool prior_cjk = false;
    for (const auto& part : parts) {
        const auto value = unicode(part);
        const bool cjk = impl_->is_cjk(value.char32At(0));
        bool left = matches(impl_->punctuation, value) || (prior_cjk && cjk);
        bool right = matches(impl_->currency, value);
        if (matches(impl_->quotes, value)) {
            bool german = true;
            for (std::int32_t i = 0; i < value.length() && german; i = value.moveIndex32(i, 1)) {
                const auto cp = value.char32At(i);
                german = cp == 0x201E || cp == 0x201C || cp == 0x201D;
            }
            const auto key = german ? "\"" : part;
            auto& active = active_quotes[key];
            left = active;
            right = !active;
            active = !active;
        }
        if (space && !left)
            output.push_back(' ');
        output.append(part);
        space = !right;
        prior_cjk = impl_->is_cjk(value.char32At(value.moveIndex32(value.length(), -1)));
    }
    return output;
}

} // namespace trtmc::fsmt

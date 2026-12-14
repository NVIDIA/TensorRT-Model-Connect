/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <functional>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <utility>

namespace trtmc::cosmos2_5 {
namespace {

using Json = nlohmann::json;
using Id = std::int32_t;
constexpr std::size_t kTokens = 512;
constexpr Id kPad = 151643;
constexpr std::int64_t kVocabularySize = 152064;
constexpr auto kRegex =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kPromptPrefix = "<|im_start|>system\nYou are a helpful assistant who "
                                           "will provide prompts to an image generator."
                                           "<|im_end|>\n<|im_start|>user\n";
constexpr std::string_view kPromptSuffix = "<|im_end|>\n";

void check_icu(UErrorCode status) {
    if (U_FAILURE(status)) {
        throw std::runtime_error(std::string("Cosmos Transfer2.5 tokenization: ") +
                                 u_errorName(status));
    }
}

Id read_id(const Json& value) {
    if (!value.is_number_integer() || value < 0 || value >= kVocabularySize) {
        throw std::invalid_argument("Cosmos Transfer2.5 tokenizer ID out of range");
    }
    return value.get<Id>();
}

std::uint64_t pair_id(Id left, Id right) {
    return (static_cast<std::uint64_t>(left) << 32U) | static_cast<std::uint32_t>(right);
}

bool byte_is_literal(int byte) {
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
           (byte >= 174 && byte <= 255);
}

} // namespace

class Tokenizer::Impl {
  public:
    explicit Impl(std::string_view text) {
        const auto json = Json::parse(text.begin(), text.end());
        const auto& model = json.at("model");
        const auto& pre = json.at("pre_tokenizer").at("pretokenizers");
        if (model.at("type") != "BPE" || json.at("normalizer").at("type") != "NFC" ||
            pre.size() != 2 || pre.at(0).at("pattern").at("Regex") != kRegex ||
            pre.at(0).at("behavior") != "Isolated" || pre.at(0).at("invert") != false ||
            pre.at(1).at("type") != "ByteLevel" || pre.at(1).at("add_prefix_space") != false ||
            pre.at(1).at("use_regex") != false || model.at("ignore_merges") != false ||
            model.at("dropout") != nullptr || model.at("byte_fallback") != false ||
            model.at("continuing_subword_prefix") != "" || model.at("end_of_word_suffix") != "") {
            throw std::invalid_argument("Unsupported Cosmos Transfer2.5 tokenizer configuration");
        }

        const auto& vocabulary = model.at("vocab");
        if (!vocabulary.is_object()) {
            throw std::invalid_argument("Cosmos Transfer2.5 requires a BPE vocabulary object");
        }
        std::unordered_map<std::string, Id> ids;
        ids.reserve(vocabulary.size());
        std::array<bool, static_cast<std::size_t>(kVocabularySize)> used{};
        vocabulary_.resize(kVocabularySize);
        for (auto it = vocabulary.begin(); it != vocabulary.end(); ++it) {
            auto id = read_id(it.value());
            if (used[id]) {
                throw std::invalid_argument("Duplicate Cosmos Transfer2.5 tokenizer ID");
            }
            used[id] = true;
            ids.emplace(it.key(), id);
            vocabulary_.at(id) = it.key();
        }
        const auto& merges = model.at("merges");
        if (!merges.is_array() || merges.size() > static_cast<std::size_t>(kVocabularySize)) {
            throw std::invalid_argument("Invalid Cosmos Transfer2.5 BPE merges");
        }
        pairs_.reserve(merges.size());
        for (std::size_t rank = 0; rank < merges.size(); ++rank) {
            const auto& merge = merges.at(rank);
            if (!merge.is_array() || merge.size() != 2) {
                throw std::invalid_argument("Invalid Cosmos Transfer2.5 BPE merge");
            }
            const auto left = merge.at(0).get<std::string>();
            const auto right = merge.at(1).get<std::string>();
            if (!pairs_
                     .emplace(pair_id(ids.at(left), ids.at(right)),
                              Rule{rank, ids.at(left + right)})
                     .second) {
                throw std::invalid_argument("Duplicate Cosmos Transfer2.5 BPE merge");
            }
        }

        bytes_.fill(-1);
        int missing = 0;
        for (int byte = 0; byte <= 255; ++byte) {
            const auto codepoint = byte_is_literal(byte) ? byte : 256 + missing++;
            std::string value;
            icu::UnicodeString(codepoint).toUTF8String(value);
            byte_ids_[byte] = ids.at(value);
            bytes_.at(codepoint) = byte;
        }
        for (auto& token : vocabulary_) {
            const auto points = icu::UnicodeString::fromUTF8(token);
            token.clear();
            for (std::int32_t offset = 0; offset < points.length();) {
                const auto point = points.char32At(offset);
                if (point < 0 || static_cast<std::size_t>(point) >= bytes_.size() ||
                    bytes_.at(point) < 0) {
                    throw std::invalid_argument("BPE vocabulary contains a non-ByteLevel symbol");
                }
                token.push_back(static_cast<char>(bytes_.at(point)));
                offset += U16_LENGTH(point);
            }
        }
        const auto& specials = json.at("added_tokens");
        if (!specials.is_array()) {
            throw std::invalid_argument("Invalid Cosmos Transfer2.5 added tokens");
        }
        for (const auto& token : specials) {
            const auto value = token.at("content").get<std::string>();
            const auto id = read_id(token.at("id"));
            if (!value.starts_with('<') || token.at("lstrip") != false ||
                token.at("rstrip") != false || token.at("single_word") != false || used[id] ||
                !special_.emplace(value, id).second) {
                throw std::invalid_argument("Invalid or duplicate Cosmos Transfer2.5 added token");
            }
            used[id] = true;
            vocabulary_.at(id) = value;
        }
        if (special_.at("<|endoftext|>") != kPad) {
            throw std::invalid_argument("Unexpected Cosmos Transfer2.5 padding token");
        }

        UErrorCode status = U_ZERO_ERROR;
        normalizer_ = icu::Normalizer2::getNFCInstance(status);
        check_icu(status);
        pattern_.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kRegex), 0, status));
        check_icu(status);
    }

    std::vector<Id> encode(std::string_view prompt) const {
        if (prompt.size() > 65536) {
            throw std::invalid_argument("Cosmos Transfer2.5 prompt exceeds 65536 UTF-8 bytes");
        }
        std::string framed(kPromptPrefix);
        framed.append(prompt);
        framed.append(kPromptSuffix);
        auto result = tokenize(framed, kTokens);
        result.resize(kTokens, kPad);
        return result;
    }

    std::vector<Id> tokenize(std::string_view framed, std::size_t limit) const {
        if (framed.size() > 131072) {
            throw std::invalid_argument("Cosmos text exceeds tokenizer byte limit");
        }
        std::vector<Id> result;
        result.reserve(std::min(framed.size(), limit));
        std::size_t left = 0;
        for (std::size_t offset = 0; offset < framed.size() && result.size() < limit; ++offset) {
            if (framed[offset] != '<') {
                continue;
            }
            const auto suffix = std::string_view(framed).substr(offset);
            std::string_view longest;
            Id matched = -1;
            for (const auto& [special, id] : special_) {
                if (special.size() > longest.size() && suffix.starts_with(special)) {
                    longest = special;
                    matched = id;
                }
            }
            if (matched >= 0) {
                ordinary(std::string_view(framed).substr(left, offset - left), result, limit);
                if (result.size() < limit) {
                    result.push_back(matched);
                }
                left = offset + longest.size();
                offset = left - 1;
            }
        }
        ordinary(std::string_view(framed).substr(left), result, limit);
        return result;
    }

    const std::string& decode_token(Id id) const {
        if (id < 0 || id >= kVocabularySize || vocabulary_.at(id).empty()) {
            throw std::invalid_argument("Cosmos tokenizer received an unmapped token");
        }
        return vocabulary_.at(id);
    }

  private:
    struct Rule {
        std::size_t rank;
        Id result;
    };

    void merge_piece(const icu::UnicodeString& piece, std::vector<Id>& result,
                     std::size_t limit) const {
        std::string bytes;
        piece.toUTF8String(bytes);
        std::vector<Id> symbols;
        symbols.reserve(bytes.size());
        for (const auto byte : bytes) {
            symbols.push_back(byte_ids_[static_cast<unsigned char>(byte)]);
        }
        const auto end = symbols.size();
        std::vector<std::size_t> left(end);
        std::vector<std::size_t> right(end);
        for (std::size_t index = 0; index < end; ++index) {
            left[index] = index == 0 ? end : index - 1;
            right[index] = index + 1;
        }

        using Candidate = std::tuple<std::size_t, std::size_t, std::size_t, Id>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        const auto add_pair = [&](std::size_t index) {
            if (index == end || right[index] == end) {
                return;
            }
            const auto adjacent = right[index];
            const auto rule = pairs_.find(pair_id(symbols[index], symbols[adjacent]));
            if (rule != pairs_.end()) {
                queue.emplace(rule->second.rank, index, adjacent, rule->second.result);
            }
        };
        for (std::size_t index = 0; index < end; ++index) {
            add_pair(index);
        }
        while (!queue.empty()) {
            const auto [rank, index, adjacent, merged] = queue.top();
            queue.pop();
            if (right[index] != adjacent) {
                continue;
            }
            const auto rule = pairs_.find(pair_id(symbols[index], symbols[adjacent]));
            if (rule == pairs_.end() || rule->second.rank != rank) {
                continue;
            }
            symbols[index] = merged;
            right[index] = right[adjacent];
            if (right[index] != end) {
                left[right[index]] = index;
            }
            right[adjacent] = end;
            add_pair(left[index]);
            add_pair(index);
        }
        for (std::size_t index = 0; index < end && result.size() < limit; index = right[index]) {
            result.push_back(symbols[index]);
        }
    }

    void ordinary(std::string_view bytes, std::vector<Id>& result, std::size_t limit) const {
        if (bytes.empty() || result.size() == limit) {
            return;
        }
        const auto raw = icu::UnicodeString::fromUTF8(icu::StringPiece(bytes.data(), bytes.size()));
        std::string verified;
        raw.toUTF8String(verified);
        if (verified != bytes) {
            throw std::invalid_argument("Cosmos Transfer2.5 prompt must be valid UTF-8");
        }
        UErrorCode status = U_ZERO_ERROR;
        const auto normalized = normalizer_->normalize(raw, status);
        check_icu(status);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(normalized, status));
        check_icu(status);
        std::int32_t offset = 0;
        while (result.size() < limit && matcher->find(status)) {
            const auto start = matcher->start(status);
            const auto end = matcher->end(status);
            check_icu(status);
            if (start > offset) {
                merge_piece(normalized.tempSubStringBetween(offset, start), result, limit);
            }
            if (result.size() < limit) {
                merge_piece(normalized.tempSubStringBetween(start, end), result, limit);
            }
            offset = end;
        }
        check_icu(status);
        if (result.size() < limit && offset < normalized.length()) {
            merge_piece(normalized.tempSubString(offset), result, limit);
        }
    }

    const icu::Normalizer2* normalizer_{nullptr};
    std::unique_ptr<icu::RegexPattern> pattern_;
    std::array<Id, 256> byte_ids_{};
    std::array<int, 512> bytes_{};
    std::vector<std::string> vocabulary_;
    std::unordered_map<std::uint64_t, Rule> pairs_;
    std::unordered_map<std::string, Id> special_;
};

Tokenizer::Tokenizer(std::string_view tokenizer_json)
    : impl_(std::make_unique<Impl>(tokenizer_json)) {}
Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode_prompt(std::string_view prompt) const {
    return impl_->encode(prompt);
}

std::vector<std::int32_t> Tokenizer::encode_text(std::string_view text,
                                                 std::size_t max_tokens) const {
    return impl_->tokenize(text, max_tokens);
}

std::string Tokenizer::decode_token(std::int32_t id) const {
    return impl_->decode_token(id);
}

} // namespace trtmc::cosmos2_5

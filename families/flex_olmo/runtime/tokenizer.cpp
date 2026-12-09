/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/flex_olmo/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <map>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>

namespace trtmc::flex_olmo {
namespace {

using Json = nlohmann::json;
using Id = std::int32_t;
constexpr char kSplit[] =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

void check(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}

void check_icu(UErrorCode status) {
    if (U_FAILURE(status))
        throw std::runtime_error(std::string("FlexOlmo Unicode tokenizer: ") + u_errorName(status));
}

// ByteLevel maps otherwise nonprintable input bytes to code points >= 256.
struct ByteAlphabet {
    std::array<std::string, 256> encoded;
    std::array<int, 512> decoded;

    ByteAlphabet() {
        decoded.fill(-1);
        int next = 256;
        for (int byte = 0; byte < 256; ++byte) {
            const bool literal = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                                 (byte >= 174 && byte <= 255);
            const int codepoint = literal ? byte : next++;
            icu::UnicodeString(static_cast<UChar32>(codepoint)).toUTF8String(encoded[byte]);
            decoded[codepoint] = byte;
        }
    }

    std::string decode(const std::string& encoded_text) const {
        const auto unicode = icu::UnicodeString::fromUTF8(encoded_text);
        std::string result;
        for (int i = 0; i < unicode.length(); ++i) {
            const auto codepoint = unicode.charAt(i);
            check(codepoint < decoded.size() && decoded[codepoint] >= 0,
                  "FlexOlmo vocabulary contains a non-ByteLevel symbol");
            result.push_back(static_cast<char>(decoded[codepoint]));
        }
        return result;
    }
};

std::uint64_t pair_key(Id first, Id second) {
    return (static_cast<std::uint64_t>(first) << 32) | static_cast<std::uint32_t>(second);
}

} // namespace

struct Tokenizer::Data {
    struct Merge {
        int rank;
        Id result;
    };
    struct Token {
        std::string bytes;
        bool known{false};
        bool special{false};
    };

    Data(std::string_view document, Id vocab_size) : tokens(static_cast<std::size_t>(vocab_size)) {
        check(document.find('\0') == std::string_view::npos, "FlexOlmo tokenizer contains NUL");
        const auto json = Json::parse(document);
        check(!json.contains("version") || json.at("version") == "1.0",
              "unsupported FlexOlmo tokenizer version");
        check(json.at("normalizer").is_null() && json.at("post_processor").is_null() &&
                  json.at("truncation").is_null() && json.at("padding").is_null() &&
                  json.at("decoder").at("type") == "ByteLevel",
              "unsupported FlexOlmo tokenizer processing");
        const auto& pre = json.at("pre_tokenizer");
        const auto& parts = pre.at("pretokenizers");
        check(pre.at("type") == "Sequence" && parts.is_array() && parts.size() == 2 &&
                  parts[0].at("type") == "Split" && parts[0].at("pattern").at("Regex") == kSplit &&
                  parts[0].at("behavior") == "Removed" && parts[0].at("invert") == true &&
                  parts[1].at("type") == "ByteLevel" && parts[1].at("add_prefix_space") == false &&
                  parts[1].at("use_regex") == false,
              "unsupported FlexOlmo tokenizer pre-tokenizer");
        const auto& model = json.at("model");
        check(model.at("type") == "BPE" && model.at("dropout").is_null() &&
                  model.at("unk_token").is_null() && model.at("continuing_subword_prefix") == "" &&
                  model.at("end_of_word_suffix") == "" && model.at("byte_fallback") == false &&
                  model.at("ignore_merges") == false && model.at("fuse_unk") == false,
              "unsupported FlexOlmo BPE settings");
        ByteAlphabet alphabet;
        std::unordered_map<std::string, Id> vocab;
        const auto& entries = model.at("vocab");
        check(entries.is_object() && entries.size() <= tokens.size(),
              "invalid FlexOlmo vocabulary");
        for (const auto& item : entries.items()) {
            const auto id = token_id(item.value());
            auto& token = tokens[id];
            check(!token.known && !item.key().empty(),
                  "duplicate or empty FlexOlmo vocabulary token");
            token = {alphabet.decode(item.key()), true, false};
            vocab.emplace(item.key(), id);
        }
        for (std::size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = vocab.at(alphabet.encoded[i]);

        int rank = 0;
        const auto& rules = model.at("merges");
        check(rules.is_array() && rules.size() <= tokens.size(), "invalid FlexOlmo merge count");
        for (const auto& rule : rules) {
            check(rule.is_array() && rule.size() == 2, "invalid FlexOlmo BPE merge");
            const auto left = rule[0].get<std::string>();
            const auto right = rule[1].get<std::string>();
            const auto key = pair_key(vocab.at(left), vocab.at(right));
            check(merges.emplace(key, Merge{rank++, vocab.at(left + right)}).second,
                  "duplicate FlexOlmo BPE merge");
        }
        const auto& added_tokens = json.at("added_tokens");
        check(added_tokens.is_array() && added_tokens.size() <= 256,
              "invalid FlexOlmo added tokens");
        for (const auto& entry : added_tokens) {
            const auto content = entry.at("content").get<std::string>();
            const auto id = token_id(entry.at("id"));
            check(
                !content.empty() && content.size() <= 128 && entry.at("single_word") == false &&
                    entry.at("lstrip") == false && entry.at("rstrip") == false &&
                    entry.at("normalized") == false && tokens[id].known &&
                    tokens[id].bytes == content &&
                    added[static_cast<unsigned char>(content.front())].emplace(content, id).second,
                "invalid FlexOlmo added token");
            tokens[id].special = entry.at("special").get<bool>();
        }
        // Spell out Oniguruma's Unicode whitespace for the ICU engine.
        std::string regex = kSplit;
        for (std::size_t pos = 0; (pos = regex.find('\\', pos)) != std::string::npos;) {
            if (regex[pos + 1] == 's') {
                constexpr std::string_view whitespace = R"(\p{White_Space})";
                regex.replace(pos, 2, whitespace);
                pos += whitespace.size();
            } else if (regex[pos + 1] == 'S') {
                constexpr std::string_view non_whitespace = R"(\P{White_Space})";
                regex.replace(pos, 2, non_whitespace);
                pos += non_whitespace.size();
            } else {
                pos += 2;
            }
        }
        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(regex), 0, status));
        check_icu(status);
    }

    Id token_id(const Json& field) const {
        check(field.is_number_unsigned() && field.get<std::uint64_t>() < tokens.size(),
              "FlexOlmo token ID outside model vocabulary");
        return field.get<Id>();
    }

    void bpe(const std::string& text, std::vector<Id>& result) const {
        struct Node {
            Id id;
            int prev;
            int next;
        };
        using Candidate = std::tuple<int, int, int>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        std::vector<Node> nodes;
        const auto size = static_cast<int>(text.size());
        for (int i = 0; i < size; ++i)
            nodes.push_back({bytes[static_cast<unsigned char>(text[i])], i - 1, i + 1});
        auto schedule = [&](int left) {
            const int right = nodes[left].next;
            if (right == size)
                return;
            const auto found = merges.find(pair_key(nodes[left].id, nodes[right].id));
            if (found != merges.end())
                queue.emplace(found->second.rank, left, right);
        };
        for (int i = 0; i < size; ++i)
            schedule(i);
        while (!queue.empty()) {
            const auto [rank, left, right] = queue.top();
            queue.pop();
            if (nodes[left].next != right || nodes[right].id < 0 || nodes[left].id < 0)
                continue;
            const auto rule = merges.find(pair_key(nodes[left].id, nodes[right].id));
            if (rule == merges.end() || rule->second.rank != rank)
                continue;
            nodes[left].id = rule->second.result;
            nodes[right].id = -1;
            nodes[left].next = nodes[right].next;
            if (nodes[left].next != size)
                nodes[nodes[left].next].prev = left;
            if (nodes[left].prev >= 0)
                schedule(nodes[left].prev);
            schedule(left);
        }
        for (int i = 0; i < size; i = nodes[i].next)
            result.push_back(nodes[i].id);
    }

    void encode_segment(std::string_view part, std::vector<Id>& result) const {
        if (part.empty())
            return;
        const auto unicode =
            icu::UnicodeString::fromUTF8(icu::StringPiece(part.data(), part.size()));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(unicode, status));
        check_icu(status);
        while (matcher->find(status)) {
            std::string match;
            matcher->group(status).toUTF8String(match);
            check_icu(status);
            bpe(match, result);
        }
        check_icu(status);
    }

    std::array<Id, 256> bytes{};
    std::vector<Token> tokens;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::array<std::map<std::string, Id>, 256> added;
    std::unique_ptr<icu::RegexPattern> pattern;
};

Tokenizer::Tokenizer(std::string_view document, Id vocab_size) {
    check(vocab_size > 0 && vocab_size <= 100352, "invalid FlexOlmo vocabulary size");
    data_ = std::make_unique<Data>(document, vocab_size);
}

Tokenizer::~Tokenizer() = default;

std::vector<Id> Tokenizer::encode(const std::string& text) const {
    check(text.size() <= 16384, "FlexOlmo prompt exceeds tokenizer byte budget");
    const auto length = static_cast<std::int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t offset = 0; offset < length;) {
        UChar32 codepoint;
        U8_NEXT(bytes, offset, length, codepoint);
        check(codepoint >= 0, "FlexOlmo prompt contains malformed UTF-8");
    }

    std::vector<Id> result;
    std::size_t start = 0;
    for (std::size_t position = 0; position < text.size();) {
        std::size_t matched = 0;
        Id id = -1;
        for (const auto& [token, added_id] :
             data_->added[static_cast<unsigned char>(text[position])]) {
            if (token.size() > matched && text.compare(position, token.size(), token) == 0) {
                matched = token.size();
                id = added_id;
            }
        }
        if (matched == 0) {
            ++position;
            continue;
        }
        data_->encode_segment(std::string_view(text).substr(start, position - start), result);
        result.push_back(id);
        position += matched;
        start = position;
    }
    data_->encode_segment(std::string_view(text).substr(start), result);
    return result;
}

bool Tokenizer::contains(Id id) const {
    return id >= 0 && static_cast<std::size_t>(id) < data_->tokens.size() &&
           data_->tokens[id].known;
}

std::string Tokenizer::decode(const std::vector<Id>& ids) const {
    std::string raw;
    for (auto id : ids) {
        if (contains(id) && !data_->tokens[id].special)
            raw += data_->tokens[id].bytes;
    }
    std::string decoded;
    return icu::UnicodeString::fromUTF8(raw).toUTF8String(decoded);
}

} // namespace trtmc::flex_olmo

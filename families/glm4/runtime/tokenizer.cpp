/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4/runtime/tokenizer.h"

#include <array>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::glm4 {
namespace {

std::string utf8(const icu::UnicodeString& text) {
    std::string result;
    text.toUTF8String(result);
    return result;
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

void append(std::vector<std::int32_t>& ids, std::int32_t id, std::size_t budget) {
    if (ids.size() >= budget)
        throw std::invalid_argument("GLM4 text prefix exceeds the token budget");
    ids.push_back(id);
}

std::int32_t token_id(const nlohmann::json& value, std::size_t limit) {
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() < 0))
        throw std::invalid_argument("GLM4 tokenizer ID must be a non-negative integer");
    const auto id = value.get<std::uint64_t>();
    if (id >= limit || id >= INT32_MAX)
        throw std::invalid_argument("GLM4 tokenizer ID is outside the vocabulary");
    return static_cast<std::int32_t>(id);
}

bool is_null_or_absent(const nlohmann::json& object, const char* name) {
    return !object.contains(name) || object.at(name).is_null();
}

void require_contract(const nlohmann::json& tokenizer) {
    const auto& model = tokenizer.at("model");
    const auto processor = tokenizer.value("post_processor", nlohmann::json(nullptr));
    if (tokenizer.at("version") != "1.0" || !is_null_or_absent(tokenizer, "padding") ||
        !is_null_or_absent(tokenizer, "truncation") ||
        (!processor.is_null() && processor.at("type") != "ByteLevel" &&
         (processor.at("type") != "Sequence" || !processor.at("processors").is_array() ||
          processor.at("processors").size() != 1 ||
          processor.at("processors")[0].at("type") != "ByteLevel")))
        throw std::invalid_argument("unsupported GLM4 tokenizer post-processor");
    if (model.at("type") != "BPE" || !is_null_or_absent(tokenizer, "normalizer") ||
        !is_null_or_absent(model, "dropout") || model.at("byte_fallback") != false ||
        model.at("fuse_unk") != false || !is_null_or_absent(model, "unk_token") ||
        !is_null_or_absent(model, "continuing_subword_prefix") ||
        !is_null_or_absent(model, "end_of_word_suffix")) {
        throw std::invalid_argument("unsupported GLM4 tokenizer model");
    }
    const auto& pre = tokenizer.at("pre_tokenizer");
    if (pre.at("type") != "Sequence")
        throw std::invalid_argument("unsupported GLM4 pre-tokenizer");
    const auto& parts = pre.at("pretokenizers");
    if (!parts.is_array() || parts.size() != 2 || parts[0].at("type") != "Split" ||
        parts[0].at("behavior") != "Isolated" || parts[0].at("invert") != false ||
        !parts[0].at("pattern").contains("Regex") || parts[1].at("type") != "ByteLevel" ||
        parts[1].at("add_prefix_space") != false || parts[1].at("use_regex") != false ||
        tokenizer.at("decoder").at("type") != "ByteLevel") {
        throw std::invalid_argument("unsupported GLM4 pre-tokenizer");
    }
}

} // namespace

struct Tokenizer::Impl {
    std::unique_ptr<icu::RegexPattern> pattern;
    std::unordered_map<std::string, std::int32_t> vocab;
    struct Merge {
        std::size_t rank;
        std::int32_t result;
    };
    std::unordered_map<std::uint64_t, Merge> merges;
    std::unordered_map<std::int32_t, std::string> inverse;
    std::unordered_set<std::int32_t> special_ids;
    std::vector<std::pair<std::string, std::int32_t>> added;
    std::array<std::string, 256> byte_encoder;
    std::array<std::int32_t, 256> byte_ids{};
    std::unordered_map<UChar32, unsigned char> byte_decoder;
    bool ignore_merges{false};
    std::int32_t id_count{0};

    explicit Impl(std::string_view serialized) {
        const auto tokenizer = nlohmann::json::parse(serialized);
        require_contract(tokenizer);
        const auto& model = tokenizer.at("model");
        const auto expression = tokenizer.at("pre_tokenizer")
                                    .at("pretokenizers")[0]
                                    .at("pattern")
                                    .at("Regex")
                                    .get<std::string>();
        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(expression), 0, status));
        if (U_FAILURE(status) || !pattern)
            throw std::invalid_argument("invalid GLM4 tokenizer split expression");
        const auto& vocabulary = model.at("vocab");
        const auto& merge_list = model.at("merges");
        const auto& added_tokens = tokenizer.at("added_tokens");
        if (!vocabulary.is_object() || !merge_list.is_array() || !added_tokens.is_array())
            throw std::invalid_argument("invalid GLM4 tokenizer vocabulary or merge list");
        for (const auto& [token, value] : vocabulary.items()) {
            const auto id = token_id(value, vocabulary.size());
            if (token.empty() || !inverse.emplace(id, token).second)
                throw std::invalid_argument("invalid or duplicate GLM4 base token");
            vocab.emplace(token, id);
        }
        const bool array_merges = !merge_list.empty() && merge_list.front().is_array();
        for (const auto& merge : merge_list) {
            std::string left, right;
            if (array_merges && merge.is_array() && merge.size() == 2) {
                left = merge[0].get<std::string>();
                right = merge[1].get<std::string>();
            } else if (!array_merges && merge.is_string()) {
                const auto entry = merge.get<std::string>();
                if (entry.compare(0, 8, "#version") == 0)
                    continue;
                const auto space = entry.find(' ');
                if (space == std::string::npos || entry.find(' ', space + 1) != std::string::npos)
                    throw std::invalid_argument("malformed GLM4 BPE merge");
                left = entry.substr(0, space);
                right = entry.substr(space + 1);
            } else {
                throw std::invalid_argument("mixed or malformed GLM4 BPE merges");
            }
            const auto l = vocab.find(left), r = vocab.find(right), out = vocab.find(left + right);
            if (l == vocab.end() || r == vocab.end() || out == vocab.end() ||
                !merges.emplace(pair_key(l->second, r->second), Merge{merges.size(), out->second})
                     .second) {
                throw std::invalid_argument("invalid or duplicate GLM4 BPE merge");
            }
        }
        if (model.contains("ignore_merges") && !model.at("ignore_merges").is_boolean())
            throw std::invalid_argument("invalid GLM4 ignore_merges flag");
        ignore_merges = model.value("ignore_merges", false);
        std::unordered_set<std::string> added_strings;
        for (const auto& item : added_tokens) {
            if (item.at("single_word") != false || item.at("lstrip") != false ||
                item.at("rstrip") != false || item.at("normalized") != false ||
                item.at("special") != true)
                throw std::invalid_argument("unsupported GLM4 added-token matching flags");
            auto text = item.at("content").get<std::string>();
            const auto id = token_id(item.at("id"), vocab.size() + added_tokens.size());
            if (text.empty() || vocab.find(text) != vocab.end() ||
                !added_strings.insert(text).second || !inverse.emplace(id, text).second)
                throw std::invalid_argument("invalid or duplicate GLM4 added token");
            special_ids.insert(id);
            added.emplace_back(std::move(text), id);
        }
        if (inverse.size() != vocab.size() + added_tokens.size() || inverse.size() > INT32_MAX)
            throw std::invalid_argument("GLM4 tokenizer vocabulary is too large");
        id_count = static_cast<std::int32_t>(inverse.size());
        // GPT-2 byte-to-unicode table: printable bytes map to themselves.
        int extra = 256;
        for (int value = 0; value < 256; ++value) {
            const bool printable =
                (value >= 33 && value <= 126) || (value >= 161 && value <= 172) || value >= 174;
            const UChar32 cp = printable ? value : extra++;
            byte_encoder[static_cast<std::size_t>(value)] = utf8(icu::UnicodeString(cp));
            byte_decoder.emplace(cp, static_cast<unsigned char>(value));
            const auto symbol = vocab.find(byte_encoder[static_cast<std::size_t>(value)]);
            if (symbol == vocab.end())
                throw std::invalid_argument("GLM4 vocabulary lacks a byte-level symbol");
            byte_ids[static_cast<std::size_t>(value)] = symbol->second;
        }
    }

    void piece(const std::string& bytes, std::vector<std::int32_t>& result,
               std::size_t budget) const {
        if (ignore_merges) {
            std::string encoded;
            for (const unsigned char value : bytes)
                encoded += byte_encoder[value];
            if (const auto found = vocab.find(encoded); found != vocab.end()) {
                append(result, found->second, budget);
                return;
            }
        }
        struct Symbol {
            std::int32_t id;
            std::size_t previous;
            std::size_t next;
            std::size_t generation = 0;
        };
        struct Candidate {
            std::size_t rank;
            std::size_t left;
            std::size_t right;
            std::size_t left_generation;
            std::size_t right_generation;
            std::int32_t merged;
            bool operator>(const Candidate& other) const {
                return std::tie(rank, left) > std::tie(other.rank, other.left);
            }
        };
        const auto end = bytes.size();
        std::vector<Symbol> symbols;
        symbols.reserve(end);
        for (std::size_t i = 0; i < end; ++i)
            symbols.push_back(
                {byte_ids[static_cast<unsigned char>(bytes[i])], i == 0 ? end : i - 1, i + 1});
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pending;
        const auto offer = [&](std::size_t left) {
            const auto right = symbols[left].next;
            if (right == end)
                return;
            const auto it = merges.find(pair_key(symbols[left].id, symbols[right].id));
            if (it != merges.end()) {
                pending.push({it->second.rank, left, right, symbols[left].generation,
                              symbols[right].generation, it->second.result});
            }
        };
        for (std::size_t i = 0; i < end; ++i)
            offer(i);
        while (!pending.empty()) {
            const auto candidate = pending.top();
            pending.pop();
            auto& left = symbols[candidate.left];
            auto& right = symbols[candidate.right];
            if (left.generation != candidate.left_generation ||
                right.generation != candidate.right_generation || left.next != candidate.right)
                continue;
            left.id = candidate.merged;
            left.next = right.next;
            ++left.generation;
            ++right.generation;
            if (left.next != end)
                symbols[left.next].previous = candidate.left;
            if (left.previous != end)
                offer(left.previous);
            offer(candidate.left);
        }
        for (std::size_t i = 0; i != end; i = symbols[i].next)
            append(result, symbols[i].id, budget);
    }

    void ordinary(std::string_view bytes, std::vector<std::int32_t>& result,
                  std::size_t budget) const {
        if (bytes.empty())
            return;
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(bytes.data(), static_cast<std::int32_t>(bytes.size())));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(input, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("GLM4 tokenizer regex allocation failed");
        std::int32_t end = 0;
        while (matcher->find(status)) {
            const std::int32_t start = matcher->start(status);
            if (start > end)
                piece(utf8(input.tempSubStringBetween(end, start)), result, budget);
            end = matcher->end(status);
            piece(utf8(input.tempSubStringBetween(start, end)), result, budget);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("GLM4 tokenizer split failed");
        if (end < input.length())
            piece(utf8(input.tempSubString(end)), result, budget);
    }
};

Tokenizer::Tokenizer(std::string_view serialized) : impl_(std::make_unique<Impl>(serialized)) {}
Tokenizer::~Tokenizer() = default;

std::int32_t Tokenizer::vocab_size() const {
    return impl_->id_count;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
    if (text.size() > static_cast<std::size_t>(INT32_MAX))
        throw std::invalid_argument("GLM4 tokenizer input is too large");
    const auto length = static_cast<std::int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t i = 0; i < length;) {
        UChar32 codepoint;
        U8_NEXT(bytes, i, length, codepoint);
        if (codepoint < 0)
            throw std::invalid_argument("GLM4 text prefix is not UTF-8");
    }
    std::vector<std::int32_t> result;
    std::size_t offset = 0;
    // Next occurrence of each added token, searched again only after it is passed.
    std::vector<std::size_t> next(impl_->added.size());
    for (std::size_t index = 0; index < next.size(); ++index)
        next[index] = text.find(impl_->added[index].first);
    while (offset < text.size()) {
        std::size_t first = std::string_view::npos;
        std::size_t length = 0;
        std::int32_t id = 0;
        for (std::size_t index = 0; index < impl_->added.size(); ++index) {
            const auto& [token, token_id] = impl_->added[index];
            if (next[index] != std::string_view::npos && next[index] < offset)
                next[index] = text.find(token, offset);
            const auto at = next[index];
            if (at != std::string_view::npos &&
                (at < first || (at == first && token.size() > length))) {
                first = at;
                length = token.size();
                id = token_id;
            }
        }
        if (first == std::string_view::npos) {
            impl_->ordinary(text.substr(offset), result, max_tokens);
            break;
        }
        impl_->ordinary(text.substr(offset, first - offset), result, max_tokens);
        append(result, id, max_tokens);
        offset = first + length;
    }
    return result;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (impl_->special_ids.count(id) != 0)
            continue;
        const auto found = impl_->inverse.find(id);
        if (found == impl_->inverse.end())
            throw std::invalid_argument("invalid GLM4 token ID");
        const auto token = icu::UnicodeString::fromUTF8(found->second);
        for (std::int32_t index = 0; index < token.length();) {
            const UChar32 cp = token.char32At(index);
            index += U16_LENGTH(cp);
            const auto byte = impl_->byte_decoder.find(cp);
            if (byte == impl_->byte_decoder.end())
                bytes += utf8(icu::UnicodeString(cp));
            else
                bytes.push_back(static_cast<char>(byte->second));
        }
    }
    // Byte-level BPE can stop inside a code point; decode like a lossy UTF-8 reader.
    return utf8(icu::UnicodeString::fromUTF8(bytes));
}

} // namespace trtmc::glm4

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere/runtime/tokenizer.h"

#include <array>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::cohere {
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
        throw std::invalid_argument("Cohere text prefix exceeds the token budget");
    ids.push_back(id);
}

std::int32_t token_id(const nlohmann::json& value, std::size_t limit) {
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() < 0))
        throw std::invalid_argument("Cohere tokenizer ID must be a non-negative integer");
    const auto id = value.get<std::uint64_t>();
    if (id >= limit || id >= INT32_MAX)
        throw std::invalid_argument("Cohere tokenizer ID is outside the vocabulary");
    return static_cast<std::int32_t>(id);
}

bool is_null_or_absent(const nlohmann::json& object, const char* name) {
    return !object.contains(name) || object.at(name).is_null();
}

// Digits(individual_digits) isolates every character for which Rust's
// char::is_numeric holds: the Unicode categories Nd, Nl and No.
constexpr const char* kDigitPattern = R"(\p{N})";
// The ByteLevel pre-tokenizer's GPT-2 expression (use_regex = true). Oniguruma's
// Unicode \s is White_Space, which unlike ICU's \s includes VT and NEL.
constexpr const char* kBytePattern =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|)"
    R"(\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)";

void require_contract(const nlohmann::json& tokenizer) {
    const auto& model = tokenizer.at("model");
    if (tokenizer.at("version") != "1.0" || !is_null_or_absent(tokenizer, "padding") ||
        !is_null_or_absent(tokenizer, "truncation") ||
        tokenizer.at("normalizer") != nlohmann::json{{"type", "NFC"}})
        throw std::invalid_argument("unsupported Cohere tokenizer normalization");
    const auto& processor = tokenizer.at("post_processor");
    if (processor.at("type") != "TemplateProcessing" || processor.at("single").size() != 2 ||
        processor.at("single")[0] !=
            nlohmann::json{{"SpecialToken", {{"id", "<BOS_TOKEN>"}, {"type_id", 0}}}} ||
        processor.at("single")[1] != nlohmann::json{{"Sequence", {{"id", "A"}, {"type_id", 0}}}})
        throw std::invalid_argument("unsupported Cohere tokenizer post-processor");
    if (model.at("type") != "BPE" || !is_null_or_absent(model, "dropout") ||
        model.at("byte_fallback") != false || model.at("fuse_unk") != false ||
        model.value("ignore_merges", false) != false || !is_null_or_absent(model, "unk_token") ||
        !is_null_or_absent(model, "continuing_subword_prefix") ||
        !is_null_or_absent(model, "end_of_word_suffix")) {
        throw std::invalid_argument("unsupported Cohere tokenizer model");
    }
    const nlohmann::json pre = {{"type", "Sequence"},
                                {"pretokenizers",
                                 {{{"type", "Digits"}, {"individual_digits", true}},
                                  {{"type", "ByteLevel"},
                                   {"add_prefix_space", false},
                                   {"trim_offsets", true},
                                   {"use_regex", true}}}}};
    if (tokenizer.at("pre_tokenizer") != pre || tokenizer.at("decoder").at("type") != "ByteLevel")
        throw std::invalid_argument("unsupported Cohere pre-tokenizer");
}

std::unique_ptr<icu::RegexPattern> compile(const char* expression) {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexPattern> pattern(
        icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(expression), 0, status));
    if (U_FAILURE(status) || !pattern)
        throw std::invalid_argument("invalid Cohere tokenizer split expression");
    return pattern;
}

// Call emit for every match of pattern and every unmatched span between matches.
template <typename Emit>
void isolate(const icu::RegexPattern& pattern, const icu::UnicodeString& input, Emit emit) {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(pattern.matcher(input, status));
    if (U_FAILURE(status) || !matcher)
        throw std::runtime_error("Cohere tokenizer regex allocation failed");
    std::int32_t end = 0;
    while (matcher->find(status)) {
        const std::int32_t start = matcher->start(status);
        if (start > end)
            emit(input.tempSubStringBetween(end, start));
        end = matcher->end(status);
        emit(input.tempSubStringBetween(start, end));
    }
    if (U_FAILURE(status))
        throw std::runtime_error("Cohere tokenizer split failed");
    if (end < input.length())
        emit(input.tempSubString(end));
}

} // namespace

struct Tokenizer::Impl {
    std::unique_ptr<icu::RegexPattern> digits;
    std::unique_ptr<icu::RegexPattern> words;
    const icu::Normalizer2* nfc{nullptr};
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
    std::int32_t id_count{0};

    explicit Impl(std::string_view serialized) {
        const auto tokenizer = nlohmann::json::parse(serialized);
        require_contract(tokenizer);
        const auto& model = tokenizer.at("model");
        digits = compile(kDigitPattern);
        words = compile(kBytePattern);
        UErrorCode status = U_ZERO_ERROR;
        nfc = icu::Normalizer2::getNFCInstance(status);
        if (U_FAILURE(status) || nfc == nullptr)
            throw std::runtime_error("Cohere tokenizer could not load NFC normalization");
        const auto& vocabulary = model.at("vocab");
        const auto& merge_list = model.at("merges");
        const auto& added_tokens = tokenizer.at("added_tokens");
        if (!vocabulary.is_object() || !merge_list.is_array() || !added_tokens.is_array())
            throw std::invalid_argument("invalid Cohere tokenizer vocabulary or merge list");
        const auto id_limit = vocabulary.size() + added_tokens.size();
        for (const auto& [token, value] : vocabulary.items()) {
            const auto id = token_id(value, id_limit);
            if (token.empty() || !inverse.emplace(id, token).second)
                throw std::invalid_argument("invalid or duplicate Cohere base token");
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
                    throw std::invalid_argument("malformed Cohere BPE merge");
                left = entry.substr(0, space);
                right = entry.substr(space + 1);
            } else {
                throw std::invalid_argument("mixed or malformed Cohere BPE merges");
            }
            const auto l = vocab.find(left), r = vocab.find(right), out = vocab.find(left + right);
            if (l == vocab.end() || r == vocab.end() || out == vocab.end() ||
                !merges.emplace(pair_key(l->second, r->second), Merge{merges.size(), out->second})
                     .second) {
                throw std::invalid_argument("invalid or duplicate Cohere BPE merge");
            }
        }
        std::unordered_set<std::string> added_strings;
        for (const auto& item : added_tokens) {
            if (item.at("single_word") != false || item.at("lstrip") != false ||
                item.at("rstrip") != false || item.at("normalized") != false ||
                !item.at("special").is_boolean())
                throw std::invalid_argument("unsupported Cohere added-token matching flags");
            auto text = item.at("content").get<std::string>();
            const auto id = token_id(item.at("id"), id_limit);
            // An added token may restate a base entry; it then keeps the base ID.
            const auto base = vocab.find(text);
            const bool restated = base != vocab.end() && base->second == id;
            if (text.empty() || (base != vocab.end() && !restated) ||
                !added_strings.insert(text).second ||
                (!restated && !inverse.emplace(id, text).second))
                throw std::invalid_argument("invalid or duplicate Cohere added token");
            if (item.at("special").get<bool>())
                special_ids.insert(id);
            added.emplace_back(std::move(text), id);
        }
        if (inverse.size() > INT32_MAX)
            throw std::invalid_argument("Cohere tokenizer vocabulary is too large");
        id_count = static_cast<std::int32_t>(inverse.size());
        for (std::int32_t id = 0; id < id_count; ++id) {
            if (inverse.find(id) == inverse.end())
                throw std::invalid_argument("Cohere tokenizer IDs must be contiguous");
        }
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
                throw std::invalid_argument("Cohere vocabulary lacks a byte-level symbol");
            byte_ids[static_cast<std::size_t>(value)] = symbol->second;
        }
    }

    void piece(const std::string& bytes, std::vector<std::int32_t>& result,
               std::size_t budget) const {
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
        UErrorCode status = U_ZERO_ERROR;
        const auto input =
            nfc->normalize(icu::UnicodeString::fromUTF8(icu::StringPiece(
                               bytes.data(), static_cast<std::int32_t>(bytes.size()))),
                           status);
        if (U_FAILURE(status))
            throw std::runtime_error("Cohere tokenizer NFC normalization failed");
        isolate(*digits, input, [&](const icu::UnicodeString& span) {
            isolate(*words, span,
                    [&](const icu::UnicodeString& word) { piece(utf8(word), result, budget); });
        });
    }
};

Tokenizer::Tokenizer(std::string_view serialized) : impl_(std::make_unique<Impl>(serialized)) {}
Tokenizer::~Tokenizer() = default;

std::int32_t Tokenizer::vocab_size() const {
    return impl_->id_count;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
    if (text.size() > static_cast<std::size_t>(INT32_MAX))
        throw std::invalid_argument("Cohere tokenizer input is too large");
    const auto length = static_cast<std::int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t i = 0; i < length;) {
        UChar32 codepoint;
        U8_NEXT(bytes, i, length, codepoint);
        if (codepoint < 0)
            throw std::invalid_argument("Cohere text prefix is not UTF-8");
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
            throw std::invalid_argument("invalid Cohere token ID");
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

} // namespace trtmc::cohere

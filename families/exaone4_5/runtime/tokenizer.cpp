/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::exaone4_5 {
namespace {
std::string utf8(const icu::UnicodeString& text) {
    std::string result;
    text.toUTF8String(result);
    return result;
}
// A token id is a JSON integer (never a float or a boolean) that fits int32.
int32_t token_id(const nlohmann::json& value) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() &&
         value.get<uint64_t>() > uint64_t(std::numeric_limits<int32_t>::max())) ||
        (!value.is_number_unsigned() &&
         (value.get<int64_t>() < 0 ||
          value.get<int64_t>() > int64_t(std::numeric_limits<int32_t>::max()))))
        throw std::invalid_argument("Invalid EXAONE 4.5 token id");
    return static_cast<int32_t>(value.get<int64_t>());
}
std::string pair_key(const std::string& a, const std::string& b) {
    return a + '\0' + b;
}
void append_token(std::vector<int32_t>& tokens, int32_t id, size_t budget) {
    if (tokens.size() >= budget)
        throw std::invalid_argument("EXAONE 4.5 text needs more tokens than its budget");
    tokens.push_back(id);
}
bool is_byte_level(const nlohmann::json& stage) {
    return stage.is_object() && stage.value("type", "") == "ByteLevel" &&
           stage.contains("trim_offsets") && stage["trim_offsets"].is_boolean() &&
           stage.contains("add_prefix_space") && stage["add_prefix_space"].is_boolean() &&
           (!stage.contains("use_regex") || stage["use_regex"].is_boolean());
}
// The serialized expressions target Oniguruma, whose Unicode \s is the White_Space property.
// ICU's \s omits U+000B and U+0085, so spell the property out.
std::string onig_whitespace(const std::string& expression) {
    std::string result;
    for (size_t i = 0; i < expression.size(); ++i) {
        if (expression[i] != '\\' || i + 1 == expression.size()) {
            result += expression[i];
            continue;
        }
        const char next = expression[++i];
        if (next == 's')
            result += "\\p{White_Space}";
        else if (next == 'S')
            result += "\\P{White_Space}";
        else {
            result += '\\';
            result += next;
        }
    }
    return result;
}
} // namespace

struct Tokenizer::Impl {
    std::vector<std::unique_ptr<icu::RegexPattern>> splits;
    std::unordered_map<std::string, int32_t> vocab, ranks;
    std::unordered_map<int32_t, std::string> inverse;
    std::unordered_set<int32_t> special_ids;
    std::vector<std::pair<std::string, int32_t>> added;
    std::array<std::string, 256> byte_encoder;
    std::unordered_map<UChar32, unsigned char> byte_decoder;
    // The most bytes one token spans.
    size_t longest = 1;
    bool ignore_merges{};

    explicit Impl(std::string_view serialized) {
        const auto j = parse_json(serialized, "tokenizer.json");
        if (j.contains("version") && j.at("version") != "1.0")
            throw std::invalid_argument("Unsupported EXAONE 4.5 tokenizer version");
        const auto& model = j.at("model");
        const auto& normalizer = j.at("normalizer");
        if (model.at("type") != "BPE" || model.value("byte_fallback", false) ||
            !model.value("dropout", nlohmann::json()).is_null() ||
            !model.value("unk_token", nlohmann::json()).is_null() ||
            !model.value("continuing_subword_prefix", nlohmann::json()).is_null() ||
            !model.value("end_of_word_suffix", nlohmann::json()).is_null() ||
            normalizer != nlohmann::json{{"type", "NFC"}})
            throw std::invalid_argument("Unsupported EXAONE 4.5 tokenizer model");
        // Truncation, padding and a post-processor that adds tokens change what the reference
        // encodes; the runtime implements none of them (the ByteLevel post-processor only moves
        // offsets).
        const auto absent = [&](const char* key) {
            return !j.contains(key) || j.at(key).is_null();
        };
        if (!absent("truncation") || !absent("padding") ||
            !(absent("post_processor") || is_byte_level(j.at("post_processor"))))
            throw std::invalid_argument("Unsupported EXAONE 4.5 tokenizer post-processing");
        const auto& pre = j.at("pre_tokenizer");
        const auto& parts = pre.at("pretokenizers");
        if (pre.at("type") != "Sequence" || !parts.is_array() || parts.size() < 2)
            throw std::invalid_argument("Unsupported EXAONE 4.5 pre-tokenizer");
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const auto& part = parts[i];
            if (part.at("type") != "Split" || part.at("behavior") != "Isolated" ||
                !part.contains("invert") || !part["invert"].is_boolean() ||
                part["invert"].get<bool>() || !part.at("pattern").contains("Regex"))
                throw std::invalid_argument("Unsupported EXAONE 4.5 split pre-tokenizer");
            UErrorCode status = U_ZERO_ERROR;
            const auto expression = onig_whitespace(part.at("pattern").at("Regex"));
            splits.emplace_back(
                icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(expression), 0, status));
            if (U_FAILURE(status) || !splits.back())
                throw std::invalid_argument("Invalid EXAONE 4.5 tokenizer split expression");
        }
        const auto& last = parts.back();
        if (!is_byte_level(last) || last.value("add_prefix_space", false) ||
            last.value("use_regex", true) || !is_byte_level(j.at("decoder")))
            throw std::invalid_argument("Unsupported EXAONE 4.5 byte-level stage");
        const auto& base_vocab = model.at("vocab");
        if (!base_vocab.is_object())
            throw std::invalid_argument("EXAONE 4.5 base vocabulary must be an object");
        for (const auto& [token, value] : base_vocab.items()) {
            const auto id = token_id(value);
            if (static_cast<size_t>(id) >= base_vocab.size())
                throw std::invalid_argument("EXAONE 4.5 base vocabulary IDs must be contiguous");
            vocab.emplace(token, id);
            if (!inverse.emplace(id, token).second)
                throw std::invalid_argument("Duplicate EXAONE 4.5 token id");
        }
        const auto& merges = model.at("merges");
        if (!merges.is_array())
            throw std::invalid_argument("Malformed EXAONE 4.5 BPE merge list");
        const bool string_merges = !merges.empty() && merges.front().is_string();
        int rank = 0;
        for (const auto& merge : merges) {
            std::string a, b;
            if (!string_merges && merge.is_array() && merge.size() == 2 && merge[0].is_string() &&
                merge[1].is_string()) {
                a = merge[0].get<std::string>();
                b = merge[1].get<std::string>();
            } else if (string_merges && merge.is_string()) {
                const auto text = merge.get<std::string>();
                if (text.rfind("#version", 0) == 0)
                    continue;
                const auto space = text.find(' ');
                if (space == std::string::npos || text.find(' ', space + 1) != std::string::npos)
                    throw std::invalid_argument("Malformed EXAONE 4.5 BPE merge");
                a = text.substr(0, space);
                b = text.substr(space + 1);
            } else
                throw std::invalid_argument("Malformed EXAONE 4.5 BPE merge");
            if (!vocab.count(a) || !vocab.count(b) || !vocab.count(a + b))
                throw std::invalid_argument("EXAONE 4.5 BPE merge outside the vocabulary");
            ranks.insert_or_assign(pair_key(a, b), rank++);
        }
        ignore_merges = model.value("ignore_merges", false);
        // The reference numbers the added tokens outside the base vocabulary in order from the base
        // entry count; a base token registered again keeps its id and takes no number. A file that
        // says otherwise would decode differently, so its ids must be those.
        int64_t next = int64_t(vocab.size());
        const auto& added_tokens = j.at("added_tokens");
        if (!added_tokens.is_array())
            throw std::invalid_argument("EXAONE 4.5 added tokens must be an array");
        for (const auto& item : added_tokens) {
            for (const char* key : {"single_word", "lstrip", "rstrip", "normalized", "special"}) {
                if (!item.contains(key) || !item[key].is_boolean())
                    throw std::invalid_argument("Malformed EXAONE 4.5 added-token flags");
            }
            if (item["single_word"].get<bool>() || item["lstrip"].get<bool>() ||
                item["rstrip"].get<bool>() || item["normalized"].get<bool>())
                throw std::invalid_argument("Unsupported EXAONE 4.5 added-token matching flags");
            if (!item.at("content").is_string())
                throw std::invalid_argument("Invalid EXAONE 4.5 added token");
            std::string text = item.at("content");
            const auto id = token_id(item.at("id"));
            if (text.empty())
                throw std::invalid_argument("Empty EXAONE 4.5 added token");
            // An added token may repeat a base token exactly; any other reuse of a content or an
            // id would make encoding and decoding disagree.
            const auto known = inverse.find(id);
            const auto base = vocab.find(text);
            const auto earlier = std::find_if(
                added.begin(), added.end(), [&](const auto& entry) { return entry.first == text; });
            if ((known != inverse.end() && known->second != text) ||
                (base != vocab.end() && base->second != id) ||
                (earlier != added.end() && earlier->second != id))
                throw std::invalid_argument("Conflicting EXAONE 4.5 added token");
            if (base == vocab.end() && earlier == added.end()) {
                if (id != next)
                    throw std::invalid_argument(
                        "EXAONE 4.5 added token id differs from the reference's");
                ++next;
            }
            if (earlier == added.end())
                added.emplace_back(text, id);
            inverse[id] = text;
            if (item["special"].get<bool>())
                special_ids.insert(id);
        }
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            const bool literal = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            const UChar32 cp = literal ? b : extra++;
            byte_encoder[b] = utf8(icu::UnicodeString(cp));
            byte_decoder.emplace(cp, static_cast<unsigned char>(b));
        }
        for (const auto& entry : vocab)
            longest = std::max<size_t>(
                longest, size_t(std::count_if(entry.first.begin(), entry.first.end(),
                                              [](unsigned char c) { return (c & 0xC0) != 0x80; })));
        for (const auto& entry : added)
            longest = std::max(longest, entry.first.size());
    }

    size_t max_bytes(size_t budget) const {
        // Leave room for UTF-8 spellings that shrink under NFC. Actual token
        // counts are checked independently while encoding.
        constexpr size_t normalization_headroom = 8;
        constexpr auto limit = std::numeric_limits<size_t>::max();
        return budget > limit / longest / normalization_headroom
                   ? limit
                   : budget * longest * normalization_headroom;
    }

    void piece(const std::string& bytes, std::vector<int32_t>& result, size_t budget) const {
        if (ignore_merges && bytes.size() <= longest) {
            std::string encoded;
            for (unsigned char byte : bytes)
                encoded += byte_encoder[byte];
            const auto found = vocab.find(encoded);
            if (found != vocab.end()) {
                append_token(result, found->second, budget);
                return;
            }
        }

        const auto remaining = budget - result.size();
        constexpr auto limit = std::numeric_limits<size_t>::max();
        const auto max_units = remaining > limit / longest ? limit : remaining * longest;
        std::vector<std::string> units;
        for (unsigned char byte : bytes) {
            // The reference drops byte symbols that are absent from the vocabulary.
            const auto& symbol = byte_encoder[byte];
            if (!vocab.count(symbol))
                continue;
            if (units.size() == max_units)
                throw std::invalid_argument("EXAONE 4.5 text piece exceeds its byte budget");
            units.push_back(symbol);
        }
        // Merge the lowest-ranked adjacent pair, leftmost first, until none applies. Like the
        // reference, pairs wait in a priority queue of (rank, left position) over a linked list,
        // so a long piece costs O(n log n); an entry whose pair changed after it was queued is
        // skipped.
        const size_t count = units.size();
        std::vector<size_t> next(count), previous(count);
        for (size_t i = 0; i < count; ++i) {
            next[i] = i + 1;
            previous[i] = i == 0 ? count : i - 1;
        }
        const auto rank_at = [&](size_t left) {
            if (next[left] >= count)
                return -1;
            const auto found = ranks.find(pair_key(units[left], units[next[left]]));
            return found == ranks.end() ? -1 : found->second;
        };
        using Entry = std::pair<int, size_t>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
        const auto enqueue = [&](size_t left) {
            const int rank = rank_at(left);
            if (rank >= 0)
                queue.emplace(rank, left);
        };
        for (size_t i = 0; i + 1 < count; ++i)
            enqueue(i);
        std::vector<bool> absorbed(count);
        while (!queue.empty()) {
            const auto [rank, left] = queue.top();
            queue.pop();
            if (absorbed[left] || rank_at(left) != rank)
                continue;
            const size_t right = next[left];
            units[left] += units[right];
            absorbed[right] = true;
            next[left] = next[right];
            if (next[left] < count)
                previous[next[left]] = left;
            if (previous[left] < count)
                enqueue(previous[left]);
            enqueue(left);
        }
        for (size_t i = 0; i < count; ++i) {
            if (absorbed[i])
                continue;
            const auto& token = units[i];
            const auto found = vocab.find(token);
            if (found == vocab.end())
                throw std::invalid_argument(
                    "EXAONE 4.5 merge produced a token outside the vocabulary");
            append_token(result, found->second, budget);
        }
    }

    // Isolate every match of one split stage; the text between matches stays a piece too.
    void split(const icu::RegexPattern& pattern, const icu::UnicodeString& input,
               std::vector<icu::UnicodeString>& output) const {
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern.matcher(input, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("EXAONE 4.5 regex allocation failed");
        // Pieces outlive this stage's input, so copy them (temporary substrings alias it).
        const auto keep = [&](int32_t start, int32_t stop) {
            output.emplace_back();
            input.extractBetween(start, stop, output.back());
        };
        int32_t end = 0;
        while (matcher->find(status)) {
            const int32_t start = matcher->start(status);
            const int32_t stop = matcher->end(status);
            if (start > end)
                keep(end, start);
            if (stop > start)
                keep(start, stop);
            end = stop;
        }
        if (U_FAILURE(status))
            throw std::runtime_error("EXAONE 4.5 token split failed");
        if (end < input.length())
            keep(end, input.length());
    }

    void ordinary(std::string_view bytes, std::vector<int32_t>& result, size_t budget) const {
        if (bytes.empty())
            return;
        UErrorCode status = U_ZERO_ERROR;
        const auto* nfc = icu::Normalizer2::getNFCInstance(status);
        if (U_FAILURE(status) || nfc == nullptr)
            throw std::runtime_error("EXAONE 4.5 could not initialize NFC normalization");
        icu::UnicodeString normalized;
        nfc->normalize(
            icu::UnicodeString::fromUTF8(icu::StringPiece(bytes.data(), int32_t(bytes.size()))),
            normalized, status);
        if (U_FAILURE(status))
            throw std::runtime_error("EXAONE 4.5 NFC normalization failed");
        std::vector<icu::UnicodeString> pieces{std::move(normalized)};
        for (const auto& pattern : splits) {
            std::vector<icu::UnicodeString> next;
            for (const auto& text : pieces)
                split(*pattern, text, next);
            pieces.swap(next);
        }
        for (const auto& text : pieces)
            piece(utf8(text), result, budget);
    }
};

Tokenizer::Tokenizer(std::string_view serialized) : impl_(std::make_unique<Impl>(serialized)) {}
Tokenizer::~Tokenizer() = default;

size_t Tokenizer::max_bytes(size_t budget) const {
    return impl_->max_bytes(budget);
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, size_t budget) const {
    if (text.size() > impl_->max_bytes(budget))
        throw std::invalid_argument("EXAONE 4.5 text needs more tokens than its budget");
    if (text.size() > size_t(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("EXAONE 4.5 text is longer than an ICU string holds");
    const auto size = static_cast<int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
    for (int32_t i = 0; i < size;) {
        UChar32 character;
        U8_NEXT(bytes, i, size, character);
        if (character < 0)
            throw std::invalid_argument("EXAONE 4.5 text contains invalid UTF-8");
    }
    std::vector<int32_t> result;
    size_t offset = 0;
    // Search an absent or distant added token only once, not once per occurrence.
    std::vector<size_t> next(impl_->added.size());
    for (size_t i = 0; i < next.size(); ++i)
        next[i] = text.find(impl_->added[i].first);
    while (offset < text.size()) {
        size_t first = std::string_view::npos, length = 0;
        int32_t id = 0;
        for (size_t i = 0; i < impl_->added.size(); ++i) {
            const auto& [token, token_id] = impl_->added[i];
            if (next[i] != std::string_view::npos && next[i] < offset)
                next[i] = text.find(token, offset);
            const auto at = next[i];
            if (at != std::string_view::npos &&
                (at < first || (at == first && token.size() > length))) {
                first = at;
                length = token.size();
                id = token_id;
            }
        }
        if (first == std::string_view::npos) {
            impl_->ordinary(text.substr(offset), result, budget);
            break;
        }
        impl_->ordinary(text.substr(offset, first - offset), result, budget);
        append_token(result, id, budget);
        offset = first + length;
    }
    return result;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string bytes;
    for (const int32_t id : ids) {
        if (impl_->special_ids.count(id))
            continue;
        // Like the reference, an id without a token decodes to nothing (a sampled id may name an
        // embedding row the tokenizer does not cover).
        const auto found = impl_->inverse.find(id);
        if (found == impl_->inverse.end())
            continue;
        // As the reference's ByteLevel decoder does, a token becomes bytes only when every
        // character is a byte symbol; otherwise the token's own UTF-8 is kept whole.
        const auto token = icu::UnicodeString::fromUTF8(found->second);
        std::string mapped;
        bool symbols = true;
        for (int32_t i = 0; i < token.length() && symbols;) {
            const UChar32 cp = token.char32At(i);
            i += U16_LENGTH(cp);
            const auto byte = impl_->byte_decoder.find(cp);
            symbols = byte != impl_->byte_decoder.end();
            if (symbols)
                mapped.push_back(static_cast<char>(byte->second));
        }
        bytes += symbols ? mapped : found->second;
    }
    // Byte BPE can end mid-codepoint: decode with replacement, never emit invalid UTF-8.
    return utf8(icu::UnicodeString::fromUTF8(bytes));
}
} // namespace trtmc::exaone4_5

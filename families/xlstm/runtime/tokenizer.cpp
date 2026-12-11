/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xlstm/runtime/tokenizer.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unordered_set>

namespace trtmc::xlstm {
namespace {

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

icu::UnicodeString from_utf8(std::string_view bytes) {
    return icu::UnicodeString::fromUTF8(
        icu::StringPiece(bytes.data(), static_cast<std::int32_t>(bytes.size())));
}

void check_icu(UErrorCode status) {
    if (U_FAILURE(status))
        throw std::runtime_error(std::string("xlstm tokenizer ICU error: ") + u_errorName(status));
}

std::string normalize_nfc(std::string_view text) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
    check_icu(status);
    std::string normalized;
    normalizer->normalize(from_utf8(text), status).toUTF8String(normalized);
    check_icu(status);
    return normalized;
}

void validate_bpe(const nlohmann::json& model) {
    for (const auto* name :
         {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"}) {
        if (model.contains(name) && !model.at(name).is_null())
            throw std::invalid_argument(std::string("xlstm unsupported BPE option: ") + name);
    }
    for (const auto* name : {"fuse_unk", "ignore_merges", "byte_fallback"}) {
        if (model.value(name, false))
            throw std::invalid_argument(std::string("xlstm unsupported BPE option: ") + name);
    }
}

std::unordered_map<UChar32, char> byte_alphabet() {
    std::unordered_map<UChar32, char> alphabet;
    UChar32 next = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool visible =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        alphabet.emplace(visible ? byte : next++, static_cast<char>(byte));
    }
    return alphabet;
}

std::optional<std::string> decode_symbol(std::string_view encoded,
                                         const std::unordered_map<UChar32, char>& alphabet) {
    std::string decoded;
    const auto unicode = from_utf8(encoded);
    for (std::int32_t i = 0; i < unicode.length();) {
        const auto code = unicode.char32At(i);
        const auto byte = alphabet.find(code);
        if (byte == alphabet.end())
            return std::nullopt;
        decoded += byte->second;
        i += U16_LENGTH(code);
    }
    return decoded;
}

nlohmann::json parse_tokenizer(std::string_view serialized) {
    if (serialized.find('\0') != std::string_view::npos)
        throw std::invalid_argument("xlstm tokenizer JSON contains a raw NUL");
    using Event = nlohmann::json::parse_event_t;
    std::vector<std::unordered_set<std::string>> objects;
    return nlohmann::json::parse(serialized, [&](int, Event event, nlohmann::json& value) {
        if (event == Event::object_start)
            objects.emplace_back();
        if (event == Event::key && !objects.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("xlstm tokenizer JSON contains a duplicate object key");
        if (event == Event::object_end)
            objects.pop_back();
        return true;
    });
}

std::int32_t token_id(const nlohmann::json& field, std::int32_t vocab_size) {
    if (!field.is_number_integer() || field < 0 ||
        field.get<std::uint64_t>() >= static_cast<std::uint64_t>(vocab_size))
        throw std::invalid_argument("xlstm tokenizer ID is outside the vocabulary");
    return field.get<std::int32_t>();
}

void validate_sequence_options(const nlohmann::json& tokenizer) {
    for (const auto* name : {"truncation", "padding"}) {
        if (tokenizer.contains(name) && !tokenizer.at(name).is_null())
            throw std::invalid_argument(std::string("xlstm tokenizer does not support ") + name);
    }
    const auto processor = tokenizer.value("post_processor", nlohmann::json(nullptr));
    if (processor.is_null() || processor.value("type", "") == "ByteLevel")
        return;
    const auto single_sequence = nlohmann::json::parse(R"([{"Sequence":{"id":"A","type_id":0}}])");
    if (processor.value("type", "") != "TemplateProcessing" ||
        processor.at("single") != single_sequence)
        throw std::invalid_argument("xlstm tokenizer post-processor must preserve the prefix IDs");
}

bool is_added_supported(const nlohmann::json& token) {
    return !token.at("single_word").get<bool>() && !token.at("lstrip").get<bool>() &&
           !token.at("rstrip").get<bool>();
}

} // namespace

Tokenizer::Tokenizer(std::string_view serialized, std::int32_t vocab_size)
    : decoded_(vocab_size), defined_(vocab_size) {
    const auto json = parse_tokenizer(serialized);
    const auto& model = json.at("model");
    if (model.at("type") != "BPE" || json.at("normalizer").at("type") != "NFC" ||
        json.at("pre_tokenizer").at("type") != "ByteLevel" ||
        json.at("pre_tokenizer").at("add_prefix_space").get<bool>() ||
        !json.at("pre_tokenizer").at("use_regex").get<bool>() ||
        json.at("decoder").at("type") != "ByteLevel")
        throw std::invalid_argument("xlstm requires an NFC byte-level BPE tokenizer");

    validate_bpe(model);
    validate_sequence_options(json);
    const auto& vocab_json = model.at("vocab");
    if (!vocab_json.is_object() || vocab_json.empty() || vocab_json.size() > decoded_.size())
        throw std::invalid_argument("xlstm tokenizer has an invalid BPE vocabulary");
    std::unordered_map<std::string, std::int32_t> vocab;
    vocab.reserve(vocab_json.size());
    const auto alphabet = byte_alphabet();
    for (const auto& [encoded, value] : vocab_json.items()) {
        const auto id = token_id(value, static_cast<std::int32_t>(vocab_json.size()));
        auto decoded = decode_symbol(encoded, alphabet);
        if (defined_[id] || !decoded)
            throw std::invalid_argument(
                "xlstm tokenizer has an invalid BPE symbol or duplicate ID");
        vocab.emplace(encoded, id);
        decoded_[id] = std::move(*decoded);
        defined_[id] = true;
    }

    auto next_added_id = static_cast<std::int32_t>(vocab.size());
    std::unordered_set<std::string> added_text;
    for (const auto& token : json.at("added_tokens")) {
        auto text = token.at("content").get<std::string>();
        const auto id = token_id(token.at("id"), vocab_size);
        const auto base = vocab.find(text);
        const auto expected = base == vocab.end() ? next_added_id++ : base->second;
        if (text.empty() || id != expected || !is_added_supported(token) ||
            !added_text.insert(text).second)
            throw std::invalid_argument("xlstm unsupported added token");
        // TextContinuation decodes generated IDs without special tokens.
        decoded_[id] =
            token.at("special").get<bool>() ? "" : decode_symbol(text, alphabet).value_or(text);
        defined_[id] = true;
        if (token.at("normalized").get<bool>())
            normalized_added_.push_back({normalize_nfc(text), id});
        else
            raw_added_.push_back({std::move(text), id});
    }
    for (const auto& [code, byte] : alphabet) {
        std::string encoded;
        icu::UnicodeString(code).toUTF8String(encoded);
        const auto index = static_cast<unsigned char>(byte);
        const auto symbol = vocab.find(encoded);
        // The trained alphabet omits byte values that cannot occur in UTF-8.
        const bool valid = index != 0xc0 && index != 0xc1 && index < 0xf5;
        if (symbol == vocab.end() && valid)
            throw std::invalid_argument("xlstm tokenizer is missing a UTF-8 byte symbol");
        byte_to_id_[index] = symbol == vocab.end() ? -1 : symbol->second;
    }

    std::size_t rank = 0;
    for (const auto& rule : model.at("merges")) {
        if (!rule.is_array() || rule.size() != 2 || !rule[0].is_string() || !rule[1].is_string())
            throw std::invalid_argument("xlstm tokenizer merge must contain two string operands");
        const auto left = rule[0].get<std::string>();
        const auto right = rule[1].get<std::string>();
        const auto key = pair_key(vocab.at(left), vocab.at(right));
        if (!merges_.emplace(key, Merge{rank++, vocab.at(left + right)}).second)
            throw std::invalid_argument("xlstm tokenizer has duplicate merge rules");
    }
    const auto longest_first = [](const Added& left, const Added& right) {
        return left.text.size() > right.text.size();
    };
    std::stable_sort(raw_added_.begin(), raw_added_.end(), longest_first);
    std::stable_sort(normalized_added_.begin(), normalized_added_.end(), longest_first);

    UErrorCode status = U_ZERO_ERROR;
    pattern_.reset(icu::RegexPattern::compile(
        from_utf8(
            R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)"),
        0, status));
    check_icu(status);
}

void Tokenizer::encode_piece(std::string_view bytes, std::vector<std::int32_t>& result) const {
    if (bytes.empty())
        return;
    struct Symbol {
        std::int32_t id;
        std::size_t prev;
        std::size_t next;
        std::size_t version{0};
    };
    const auto end = bytes.size();
    std::vector<Symbol> symbols;
    symbols.reserve(end);
    for (std::size_t i = 0; i < end; ++i)
        symbols.push_back(
            {byte_to_id_[static_cast<unsigned char>(bytes[i])], i ? i - 1 : end, i + 1});

    using Candidate = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t, std::int32_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
    const auto enqueue = [&](std::size_t left) {
        if (left == end || symbols[left].next == end)
            return;
        const auto right = symbols[left].next;
        const auto rule = merges_.find(pair_key(symbols[left].id, symbols[right].id));
        if (rule != merges_.end())
            queue.emplace(rule->second.rank, left, symbols[left].version, symbols[right].version,
                          rule->second.id);
    };
    for (std::size_t i = 0; i + 1 < end; ++i)
        enqueue(i);
    while (!queue.empty()) {
        const auto [rank, left, left_version, right_version, id] = queue.top();
        queue.pop();
        auto& l = symbols[left];
        if (l.version != left_version || l.next == end)
            continue;
        auto& r = symbols[l.next];
        if (r.version != right_version)
            continue;
        l.id = id;
        l.next = r.next;
        ++l.version;
        ++r.version;
        if (l.next != end)
            symbols[l.next].prev = left;
        enqueue(l.prev);
        enqueue(left);
    }
    for (std::size_t i = 0; i < end; i = symbols[i].next)
        result.push_back(symbols[i].id);
}

void Tokenizer::encode_plain(std::string_view bytes, std::vector<std::int32_t>& result) const {
    if (bytes.empty())
        return;
    UErrorCode status = U_ZERO_ERROR;
    const auto unicode = from_utf8(bytes);
    const std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(unicode, status));
    check_icu(status);
    while (matcher->find(status)) {
        std::string piece;
        matcher->group(status).toUTF8String(piece);
        check_icu(status);
        encode_piece(piece, result);
    }
    check_icu(status);
}

void Tokenizer::encode_segment(std::string_view bytes, bool raw,
                               std::vector<std::int32_t>& ids) const {
    const auto& added = raw ? raw_added_ : normalized_added_;
    std::vector<std::size_t> offsets;
    offsets.reserve(added.size());
    for (const auto& token : added)
        offsets.push_back(bytes.find(token.text));
    std::size_t cursor = 0;
    while (cursor < bytes.size()) {
        const Added* found = nullptr;
        auto position = bytes.size();
        for (std::size_t index = 0; index < added.size(); ++index) {
            auto& offset = offsets[index];
            if (offset < cursor)
                offset = bytes.find(added[index].text, cursor);
            if (offset < position) {
                position = offset;
                found = &added[index];
            }
        }
        const auto unmatched = bytes.substr(cursor, position - cursor);
        if (raw)
            encode_segment(normalize_nfc(unmatched), false, ids);
        else
            encode_plain(unmatched, ids);
        cursor = position;
        if (found) {
            ids.push_back(found->id);
            cursor += found->text.size();
        }
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<std::int32_t> ids;
    encode_segment(text, true, ids);
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= decoded_.size())
            throw std::invalid_argument("xlstm cannot decode an ID outside the vocabulary");
        // The model vocabulary is padded beyond the tokenizer vocabulary.
        if (defined_[id])
            bytes += decoded_[id];
    }
    std::string valid_utf8;
    from_utf8(bytes).toUTF8String(valid_utf8);
    return valid_utf8;
}

} // namespace trtmc::xlstm

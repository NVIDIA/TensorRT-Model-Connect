/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include <algorithm>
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

namespace trtmc::qwen4_moe_fp8 {
namespace {
std::string utf8(const icu::UnicodeString& text) {
    std::string result;
    text.toUTF8String(result);
    return result;
}
std::string pair_key(const std::string& a, const std::string& b) {
    return a + '\0' + b;
}

void require_utf8(std::string_view text) {
    if (text.size() > static_cast<std::size_t>(INT32_MAX))
        throw std::length_error("Qwen4 FP8 tokenizer input exceeds ICU limits");
    auto ptr = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto size = static_cast<int32_t>(text.size());
    for (int32_t index = 0; index < size;) {
        UChar32 code;
        U8_NEXT(ptr, index, size, code);
        if (code < 0)
            throw std::invalid_argument("Qwen4 FP8 prompt must be UTF-8");
    }
}
} // namespace

struct Tokenizer::Impl {
    std::unique_ptr<icu::RegexPattern> pattern;
    std::unordered_map<std::string, int32_t> vocab, ranks;
    std::unordered_map<int32_t, std::string> inverse;
    std::unordered_set<int32_t> special_ids;
    std::vector<std::pair<std::string, int32_t>> added;
    std::array<std::string, 256> byte_encoder;
    std::unordered_map<UChar32, unsigned char> byte_decoder;
    bool ignore_merges{};
    std::size_t longest_token{};

    explicit Impl(std::string_view serialized) {
        const auto j = nlohmann::json::parse(serialized);
        const auto& model = j.at("model");
        const auto& pre = j.at("pre_tokenizer");
        if (model.at("type") != "BPE" || !j.at("normalizer").is_null() ||
            pre.at("type") != "Sequence" || model.at("byte_fallback") != false ||
            model.at("unk_token") != nullptr || model.at("continuing_subword_prefix") != "" ||
            model.at("end_of_word_suffix") != "" || model.at("fuse_unk") != false ||
            !model.at("dropout").is_null())
            throw std::invalid_argument("Unsupported Qwen4 FP8 tokenizer contract");
        const auto& parts = pre.at("pretokenizers");
        if (parts.size() != 2 || parts[0].at("type") != "Split" ||
            parts[0].at("behavior") != "Isolated" || parts[0].value("invert", false) ||
            parts[1].at("type") != "ByteLevel" || parts[1].value("add_prefix_space", false) ||
            parts[1].value("use_regex", true) || j.at("decoder").at("type") != "ByteLevel")
            throw std::invalid_argument("Unsupported Qwen4 FP8 pre-tokenizer");
        UErrorCode status = U_ZERO_ERROR;
        const auto expression = parts[0].at("pattern").at("Regex").get<std::string>();
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(expression), 0, status));
        if (U_FAILURE(status) || !pattern)
            throw std::invalid_argument("Invalid Qwen4 FP8 tokenizer split expression");
        const auto& vocabulary = model.at("vocab");
        if (!vocabulary.is_object() || vocabulary.empty() || vocabulary.size() > 248320)
            throw std::invalid_argument("Invalid Qwen4 FP8 vocabulary size");
        for (const auto& [token, value] : vocabulary.items()) {
            if (!value.is_number_unsigned() || value >= vocabulary.size() || token.empty())
                throw std::invalid_argument("Invalid Qwen4 FP8 vocabulary token");
            const auto id = value.get<int32_t>();
            if (!inverse.emplace(id, token).second)
                throw std::invalid_argument("Duplicate Qwen4 FP8 base token ID");
            vocab.emplace(token, id);
            longest_token = std::max(longest_token, token.size());
        }
        int rank = 0;
        bool arrays = model.at("merges").empty() || model.at("merges").front().is_array();
        for (const auto& merge : model.at("merges")) {
            std::string a, b;
            if (merge.is_array() != arrays)
                throw std::invalid_argument("Mixed Qwen4 FP8 BPE merge forms");
            if (merge.is_array()) {
                if (merge.size() != 2)
                    throw std::invalid_argument("Malformed Qwen4 FP8 BPE merge");
                a = merge.at(0);
                b = merge.at(1);
            } else {
                const auto text = merge.get<std::string>();
                const auto space = text.find(' ');
                if (space == std::string::npos)
                    throw std::invalid_argument("Malformed Qwen4 FP8 BPE merge");
                a = text.substr(0, space);
                b = text.substr(space + 1);
            }
            if (!vocab.count(a) || !vocab.count(b) || !vocab.count(a + b) ||
                !ranks.emplace(pair_key(a, b), rank).second)
                throw std::invalid_argument("Invalid or duplicate Qwen4 FP8 BPE merge");
            ++rank;
        }
        ignore_merges = model.value("ignore_merges", false);
        for (const auto& item : j.at("added_tokens")) {
            // Matching flags must not be silently discarded.
            if (item.value("single_word", false) || item.value("lstrip", false) ||
                item.value("rstrip", false) || item.value("normalized", false))
                throw std::invalid_argument("Unsupported Qwen4 FP8 added-token matching flags");
            std::string text = item.at("content");
            const auto& id_field = item.at("id");
            if (text.empty() || vocab.count(text) || !id_field.is_number_unsigned() ||
                id_field != vocabulary.size() + added.size() || id_field >= 248320 ||
                std::any_of(added.begin(), added.end(),
                            [&](const auto& t) { return t.first == text; }))
                throw std::invalid_argument("Invalid Qwen4 FP8 added token");
            const auto id = id_field.get<int32_t>();
            added.emplace_back(text, id);
            inverse[id] = text;
            longest_token = std::max(longest_token, text.size());
            if (item.value("special", false))
                special_ids.insert(id);
        }
        // The compatibility file covers only the known added tokens. The
        // provider registers the remaining vocabulary IDs as control markers,
        // but keeps their literal text even when decoding skips known specials.
        if (vocabulary.size() == 248044) {
            const auto first_missing = vocabulary.size() + added.size();
            if (first_missing < 248077)
                throw std::invalid_argument("Incomplete Qwen4 FP8 compatibility vocabulary");
            for (auto id = static_cast<int32_t>(first_missing); id < 248320; ++id) {
                const auto marker = "<|reserved_token_" + std::to_string(id) + "|>";
                if (vocab.count(marker) ||
                    std::any_of(added.begin(), added.end(),
                                [&](const auto& t) { return t.first == marker; }))
                    throw std::invalid_argument("Duplicate Qwen4 FP8 reserved token");
                added.emplace_back(marker, id);
                inverse.emplace(id, marker);
                longest_token = std::max(longest_token, marker.size());
            }
        }
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            const bool literal = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            const UChar32 cp = literal ? b : extra++;
            byte_encoder[b] = utf8(icu::UnicodeString(cp));
            if (!vocab.count(byte_encoder[b]))
                throw std::invalid_argument("Missing byte in Qwen4 FP8 vocabulary");
            byte_decoder.emplace(cp, static_cast<unsigned char>(b));
        }
    }

    static void emit(std::vector<int32_t>& result, int32_t id, std::size_t budget) {
        if (result.size() >= budget)
            throw std::length_error("Qwen4 FP8 prompt exceeds its token budget");
        result.push_back(id);
    }

    void piece(const std::string& bytes, std::vector<int32_t>& result, std::size_t budget) const {
        std::string encoded;
        if (ignore_merges) {
            for (unsigned char b : bytes)
                encoded += byte_encoder[b];
            const auto found = vocab.find(encoded);
            if (found != vocab.end()) {
                emit(result, found->second, budget);
                return;
            }
        }
        const auto end = bytes.size();
        if (end == 0)
            return;
        struct Unit {
            std::string text;
            std::size_t previous, next;
        };
        std::vector<Unit> units;
        units.reserve(end);
        for (std::size_t i = 0; i < end; ++i)
            units.push_back(
                {byte_encoder[static_cast<unsigned char>(bytes[i])], i ? i - 1 : end, i + 1});
        using Pair = std::tuple<int, std::size_t, std::size_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> queue;
        auto enqueue = [&](std::size_t left) {
            if (left == end || units[left].next == end)
                return;
            const auto right = units[left].next;
            const auto found = ranks.find(pair_key(units[left].text, units[right].text));
            if (found != ranks.end())
                queue.emplace(found->second, left, right);
        };
        for (std::size_t i = 0; i + 1 < end; ++i)
            enqueue(i);
        while (!queue.empty()) {
            const auto [rank, left, right] = queue.top();
            queue.pop();
            auto& first = units[left];
            auto& second = units[right];
            if (first.text.empty() || second.text.empty() || first.next != right)
                continue;
            const auto found = ranks.find(pair_key(first.text, second.text));
            if (found == ranks.end() || found->second != rank)
                continue;
            first.text += second.text;
            first.next = second.next;
            if (first.next != end)
                units[first.next].previous = left;
            second.text.clear();
            enqueue(first.previous);
            enqueue(left);
        }
        for (std::size_t i = 0; i != end; i = units[i].next) {
            const auto found = vocab.find(units[i].text);
            emit(result, found->second, budget);
        }
    }

    void ordinary(std::string_view bytes, std::vector<int32_t>& result, std::size_t budget) const {
        if (bytes.empty())
            return;
        if (bytes.size() > static_cast<std::size_t>(INT32_MAX))
            throw std::length_error("Qwen4 FP8 tokenizer input exceeds ICU limits");
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(bytes.data(), static_cast<int32_t>(bytes.size())));
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(input, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("Qwen4 FP8 regex allocation failed");
        int32_t end = 0;
        while (matcher->find(status)) {
            const int32_t start = matcher->start(status);
            if (start > end)
                piece(utf8(input.tempSubStringBetween(end, start)), result, budget);
            end = matcher->end(status);
            piece(utf8(input.tempSubStringBetween(start, end)), result, budget);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("Qwen4 FP8 token split failed");
        if (end < input.length())
            piece(utf8(input.tempSubString(end)), result, budget);
    }
};

Tokenizer::Tokenizer(std::string_view serialized) : impl_(std::make_unique<Impl>(serialized)) {}
Tokenizer::~Tokenizer() = default;
std::vector<int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens,
                                       bool recognize_special) const {
    const auto max_length = impl_->longest_token;
    if (!max_tokens || (text.size() && (text.size() - 1) / max_length >= max_tokens))
        throw std::length_error("Qwen4 FP8 prompt exceeds its token budget");
    require_utf8(text);
    std::vector<int32_t> result;
    if (!recognize_special) {
        impl_->ordinary(text, result, max_tokens);
        return result;
    }
    size_t offset = 0;
    // Search an absent or distant added token only once, not once per media marker.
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
            impl_->ordinary(text.substr(offset), result, max_tokens);
            break;
        }
        impl_->ordinary(text.substr(offset, first - offset), result, max_tokens);
        Impl::emit(result, id, max_tokens);
        offset = first + length;
    }
    return result;
}
std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string result;
    for (int32_t id : ids) {
        if (impl_->special_ids.count(id))
            continue;
        const auto found = impl_->inverse.find(id);
        if (found == impl_->inverse.end())
            throw std::invalid_argument("Invalid Qwen4 FP8 token ID");
        if (static_cast<std::size_t>(id) >= impl_->vocab.size()) {
            result += found->second;
            continue;
        }
        const auto token = icu::UnicodeString::fromUTF8(found->second);
        for (int32_t i = 0; i < token.length();) {
            const UChar32 cp = token.char32At(i);
            i += U16_LENGTH(cp);
            const auto byte = impl_->byte_decoder.find(cp);
            if (byte == impl_->byte_decoder.end())
                result += utf8(icu::UnicodeString(cp));
            else
                result.push_back(static_cast<char>(byte->second));
        }
    }
    // Byte BPE can end mid-codepoint. Match replacement decoding rather than emit invalid UTF-8.
    return utf8(icu::UnicodeString::fromUTF8(result));
}
} // namespace trtmc::qwen4_moe_fp8

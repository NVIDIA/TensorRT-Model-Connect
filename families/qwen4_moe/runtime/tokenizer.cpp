/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json_util.h"

#include <array>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::qwen4_moe {
namespace {

constexpr auto kQwen4Pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr auto kIcuQwen4Pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\p{White_Space}\p{L}\p{M}\p{N}]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)";

std::string to_utf8(const icu::UnicodeString& text) {
    std::string out;
    text.toUTF8String(out);
    return out;
}

std::uint64_t id_pair(std::int32_t left, std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

// Strict UTF-8 validation (RFC 3629): rejects truncated sequences, overlong encodings, and
// UTF-16 surrogate code points.
bool is_valid_utf8(std::string_view s) noexcept {
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c <= 0x7FU) {
            ++i;
            continue;
        }
        std::size_t need = 0;
        std::uint32_t cp = 0;
        std::uint32_t min_cp = 0;
        if ((c & 0xE0U) == 0xC0U) {
            need = 1;
            cp = c & 0x1FU;
            min_cp = 0x80U;
        } else if ((c & 0xF0U) == 0xE0U) {
            need = 2;
            cp = c & 0x0FU;
            min_cp = 0x800U;
        } else if ((c & 0xF8U) == 0xF0U) {
            need = 3;
            cp = c & 0x07U;
            min_cp = 0x10000U;
        } else {
            return false;
        }
        if (i + need >= n)
            return false;
        for (std::size_t k = 1; k <= need; ++k) {
            const auto cont = static_cast<unsigned char>(s[i + k]);
            if ((cont & 0xC0U) != 0x80U)
                return false;
            cp = (cp << 6U) | (cont & 0x3FU);
        }
        if (cp < min_cp || cp > 0x10FFFFU || (cp >= 0xD800U && cp <= 0xDFFFU))
            return false;
        i += need + 1;
    }
    return true;
}

// Convert decoded byte sequence to valid UTF-8, taking multi-byte sequences only when all
// continuation bytes are present and replacing malformed bytes with U+FFFD.
std::string sanitize_utf8_bytes(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    std::size_t i = 0;
    const std::size_t n = raw.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(raw[i]);
        if (c <= 0x7FU) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        std::size_t need = 0;
        std::uint32_t cp = 0;
        std::uint32_t min_cp = 0;
        if ((c & 0xE0U) == 0xC0U) {
            need = 1;
            cp = c & 0x1FU;
            min_cp = 0x80U;
        } else if ((c & 0xF0U) == 0xE0U) {
            need = 2;
            cp = c & 0x0FU;
            min_cp = 0x800U;
        } else if ((c & 0xF8U) == 0xF0U) {
            need = 3;
            cp = c & 0x07U;
            min_cp = 0x10000U;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        bool ok = (i + need < n);
        if (ok) {
            for (std::size_t k = 1; k <= need; ++k) {
                const auto cont = static_cast<unsigned char>(raw[i + k]);
                if ((cont & 0xC0U) != 0x80U) {
                    ok = false;
                    break;
                }
                cp = (cp << 6U) | (cont & 0x3FU);
            }
        }
        if (ok && cp >= min_cp && cp <= 0x10FFFFU && !(cp >= 0xD800U && cp <= 0xDFFFU)) {
            out.append(raw.data() + i, need + 1);
            i += need + 1;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    return out;
}

} // namespace

struct Tokenizer::Impl {
    struct Merge {
        std::int32_t rank;
        std::int32_t id;
    };

    std::unique_ptr<icu::RegexPattern> pattern;
    std::unordered_map<std::string, std::int32_t> vocab;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::unordered_map<std::int32_t, std::string> inverse;
    std::unordered_set<std::int32_t> special_ids;
    std::unordered_set<std::int32_t> added_ids;
    std::vector<std::pair<std::string, std::int32_t>> added;
    std::array<std::string, 256> byte_encoder;
    std::array<std::int32_t, 256> byte_id{};
    std::unordered_map<UChar32, unsigned char> byte_decoder;
    bool ignore_merges{false};

    Impl(std::string_view serialized, std::int32_t limit) {
        if (limit <= 0)
            throw std::invalid_argument("Qwen4-MoE tokenizer vocab_limit must be positive");
        const auto doc = parse_json_strict(serialized);
        if (!doc.is_object() || !doc.contains("version") || doc.at("version") != "1.0")
            throw std::invalid_argument("Unsupported Qwen4-MoE tokenizer.json version");
        if (!doc.contains("truncation") || !doc.at("truncation").is_null())
            throw std::invalid_argument("Qwen4-MoE tokenizer does not support truncation");
        if (!doc.contains("padding") || !doc.at("padding").is_null())
            throw std::invalid_argument("Qwen4-MoE tokenizer does not support padding");
        if (!doc.contains("normalizer") || !doc.at("normalizer").is_null())
            throw std::invalid_argument("Qwen4-MoE tokenizer expects null normalizer");

        const auto& model = doc.at("model");
        if (!model.is_object() || model.at("type") != "BPE" || !model.at("dropout").is_null() ||
            !model.at("unk_token").is_null() || model.at("byte_fallback") != false ||
            model.at("fuse_unk") != false || model.at("continuing_subword_prefix") != "" ||
            model.at("end_of_word_suffix") != "" || !model.at("ignore_merges").is_boolean())
            throw std::invalid_argument("Unsupported Qwen4-MoE BPE tokenizer model config");
        ignore_merges = model.at("ignore_merges").get<bool>();

        const auto byte_level = nlohmann::json{{"type", "ByteLevel"},
                                               {"add_prefix_space", false},
                                               {"trim_offsets", false},
                                               {"use_regex", false}};
        const auto split = nlohmann::json{{"type", "Split"},
                                          {"behavior", "Isolated"},
                                          {"invert", false},
                                          {"pattern", {{"Regex", kQwen4Pattern}}}};
        const auto& pre = doc.at("pre_tokenizer");
        if (!pre.is_object() || pre.at("type") != "Sequence" || !pre.contains("pretokenizers") ||
            !pre.at("pretokenizers").is_array() || pre.at("pretokenizers").size() != 2 ||
            pre.at("pretokenizers").at(0) != split || pre.at("pretokenizers").at(1) != byte_level ||
            doc.at("decoder") != byte_level || doc.at("post_processor") != byte_level)
            throw std::invalid_argument("Unsupported Qwen4-MoE pre-tokenizer/decoder layout");

        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kIcuQwen4Pattern), 0, status));
        if (U_FAILURE(status) || !pattern)
            throw std::runtime_error("Failed to compile Qwen4-MoE ICU pre-tokenizer pattern");

        const auto& raw_vocab = model.at("vocab");
        if (!raw_vocab.is_object() || raw_vocab.empty() ||
            raw_vocab.size() > static_cast<std::size_t>(limit))
            throw std::invalid_argument("Invalid Qwen4-MoE base vocabulary size");
        vocab.reserve(raw_vocab.size());
        inverse.reserve(raw_vocab.size());
        for (const auto& [token, raw_id] : raw_vocab.items()) {
            if (!raw_id.is_number_unsigned() || raw_id.get<std::uint64_t>() >= raw_vocab.size() ||
                token.empty())
                throw std::invalid_argument("Invalid or non-contiguous Qwen4-MoE base vocab entry");
            const auto id = static_cast<std::int32_t>(raw_id.get<std::uint64_t>());
            if (!inverse.emplace(id, token).second)
                throw std::invalid_argument("Duplicate Qwen4-MoE base vocabulary id");
            vocab.emplace(token, id);
        }

        const auto& raw_merges = model.at("merges");
        if (!raw_merges.is_array() || raw_merges.size() > vocab.size() + 1)
            throw std::invalid_argument("Invalid Qwen4-MoE BPE merges list");
        int merge_format = 0; // 1 = string, 2 = array
        std::int32_t rank = 0;
        merges.reserve(raw_merges.size());
        for (const auto& entry : raw_merges) {
            std::string left, right;
            if (entry.is_string()) {
                const auto& text = entry.get_ref<const std::string&>();
                if (text.compare(0, 8, "#version") == 0)
                    continue;
                if (merge_format == 2)
                    throw std::invalid_argument("Mixed string and array BPE merges are invalid");
                merge_format = 1;
                const auto space = text.find(' ');
                if (space == 0 || space == std::string::npos || space + 1 == text.size() ||
                    text.find(' ', space + 1) != std::string::npos)
                    throw std::invalid_argument("Malformed Qwen4-MoE BPE string merge");
                left = text.substr(0, space);
                right = text.substr(space + 1);
            } else if (entry.is_array() && entry.size() == 2 && entry.at(0).is_string() &&
                       entry.at(1).is_string()) {
                if (merge_format == 1)
                    throw std::invalid_argument("Mixed string and array BPE merges are invalid");
                merge_format = 2;
                left = entry.at(0).get<std::string>();
                right = entry.at(1).get<std::string>();
                if (left.empty() || right.empty())
                    throw std::invalid_argument("Empty operand in Qwen4-MoE BPE merge");
            } else {
                throw std::invalid_argument("Invalid Qwen4-MoE BPE merge entry");
            }
            const auto li = vocab.find(left);
            const auto ri = vocab.find(right);
            const auto mi = vocab.find(left + right);
            if (li == vocab.end() || ri == vocab.end() || mi == vocab.end())
                throw std::invalid_argument("Qwen4-MoE BPE merge references token outside vocab");
            if (!merges.emplace(id_pair(li->second, ri->second), Merge{rank++, mi->second}).second)
                throw std::invalid_argument("Duplicate Qwen4-MoE BPE merge pair");
        }

        const auto& raw_added = doc.at("added_tokens");
        if (!raw_added.is_array() ||
            raw_added.size() > static_cast<std::size_t>(limit) - vocab.size())
            throw std::invalid_argument("Invalid Qwen4-MoE added_tokens count");
        std::unordered_set<std::string> seen_added;
        std::size_t expected_next_id = vocab.size();
        for (const auto& item : raw_added) {
            if (!item.is_object())
                throw std::invalid_argument("Malformed Qwen4-MoE added_tokens item");
            for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
                if (!item.contains(flag) || !item.at(flag).is_boolean() || item.at(flag) != false)
                    throw std::invalid_argument(
                        std::string("Qwen4-MoE added token requires false ") + flag);
            }
            if (!item.contains("special") || !item.at("special").is_boolean())
                throw std::invalid_argument("Qwen4-MoE added token requires boolean special");
            const std::string content = require_string(item, "content");
            const auto id = require_int32(item, "id", 0, limit - 1);
            if (static_cast<std::size_t>(id) != expected_next_id || content.empty() ||
                vocab.find(content) != vocab.end() || !seen_added.insert(content).second)
                throw std::invalid_argument("Invalid or non-contiguous Qwen4-MoE added token");
            ++expected_next_id;
            added.emplace_back(content, id);
            added_ids.insert(id);
            inverse.emplace(id, content);
            if (item.at("special").get<bool>())
                special_ids.insert(id);
        }

        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            const UChar32 cp = printable ? b : extra++;
            byte_encoder[static_cast<std::size_t>(b)] = to_utf8(icu::UnicodeString(cp));
            byte_decoder.emplace(cp, static_cast<unsigned char>(b));
        }
        for (int b = 0; b < 256; ++b) {
            const auto found = vocab.find(byte_encoder[static_cast<std::size_t>(b)]);
            if (found == vocab.end())
                throw std::invalid_argument("Qwen4-MoE tokenizer must contain all 256 byte tokens");
            byte_id[static_cast<std::size_t>(b)] = found->second;
        }
    }

    void merge_piece(const std::string& bytes, std::vector<std::int32_t>& out) const {
        if (bytes.empty())
            return;
        if (ignore_merges) {
            std::string mapped;
            mapped.reserve(bytes.size() * 2);
            for (unsigned char b : bytes)
                mapped.append(byte_encoder[b]);
            const auto direct = vocab.find(mapped);
            if (direct != vocab.end()) {
                out.push_back(direct->second);
                return;
            }
        }
        struct Unit {
            std::int32_t id;
            std::int32_t prev;
            std::int32_t next;
            bool live;
        };
        std::vector<Unit> units;
        units.reserve(bytes.size());
        for (unsigned char b : bytes) {
            const auto idx = static_cast<std::int32_t>(units.size());
            units.push_back({byte_id[b], idx - 1, idx + 1, true});
        }
        units.back().next = -1;

        using Candidate = std::tuple<std::int32_t, std::int32_t, std::int32_t>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> pq;
        const auto offer = [&](std::int32_t left) {
            const std::int32_t right = units[static_cast<std::size_t>(left)].next;
            if (right < 0)
                return;
            const auto it = merges.find(id_pair(units[static_cast<std::size_t>(left)].id,
                                                units[static_cast<std::size_t>(right)].id));
            if (it != merges.end())
                pq.emplace(it->second.rank, left, it->second.id);
        };
        for (std::int32_t i = 0; i + 1 < static_cast<std::int32_t>(units.size()); ++i)
            offer(i);
        while (!pq.empty()) {
            const auto [rank, left, merged] = pq.top();
            pq.pop();
            Unit& u = units[static_cast<std::size_t>(left)];
            if (!u.live || u.next < 0)
                continue;
            Unit& r = units[static_cast<std::size_t>(u.next)];
            const auto it = merges.find(id_pair(u.id, r.id));
            if (it == merges.end() || it->second.rank != rank || it->second.id != merged)
                continue;
            u.id = merged;
            r.live = false;
            u.next = r.next;
            if (r.next >= 0)
                units[static_cast<std::size_t>(r.next)].prev = left;
            if (u.prev >= 0)
                offer(u.prev);
            offer(left);
        }
        for (std::int32_t idx = 0; idx >= 0; idx = units[static_cast<std::size_t>(idx)].next)
            out.push_back(units[static_cast<std::size_t>(idx)].id);
    }

    void encode_plain(std::string_view text, std::vector<std::int32_t>& out) const {
        if (text.empty())
            return;
        if (!is_valid_utf8(text))
            throw std::invalid_argument("Qwen4-MoE tokenizer received malformed UTF-8 input");
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(input, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("Qwen4-MoE regex matcher initialization failed");
        std::int32_t prev_end = 0;
        while (matcher->find(status)) {
            const std::int32_t start = matcher->start(status);
            if (start > prev_end)
                merge_piece(to_utf8(input.tempSubStringBetween(prev_end, start)), out);
            prev_end = matcher->end(status);
            merge_piece(to_utf8(input.tempSubStringBetween(start, prev_end)), out);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("Qwen4-MoE regex pre-tokenization failed");
        if (prev_end < input.length())
            merge_piece(to_utf8(input.tempSubString(prev_end)), out);
    }
};

Tokenizer::Tokenizer(std::string_view serialized_json, std::int32_t vocab_limit)
    : impl_(std::make_unique<Impl>(serialized_json, vocab_limit)) {}

Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode_ordinary(std::string_view text) const {
    if (text.size() > (1U << 20U))
        throw std::invalid_argument("Qwen4-MoE text segment exceeds tokenizer byte limit");
    std::vector<std::int32_t> out;
    impl_->encode_plain(text, out);
    return out;
}

std::vector<std::int32_t> Tokenizer::encode_with_special(std::string_view text) const {
    if (text.size() > (1U << 20U))
        throw std::invalid_argument("Qwen4-MoE text segment exceeds tokenizer byte limit");
    if (!is_valid_utf8(text))
        throw std::invalid_argument("Qwen4-MoE tokenizer received malformed UTF-8 input");
    std::vector<std::int32_t> out;
    const auto& added = impl_->added;
    std::vector<std::size_t> next_pos(added.size());
    for (std::size_t i = 0; i < added.size(); ++i)
        next_pos[i] = text.find(added[i].first);

    std::size_t offset = 0;
    while (offset < text.size()) {
        std::size_t best_pos = std::string_view::npos;
        std::size_t best_len = 0;
        std::int32_t best_id = -1;
        for (std::size_t i = 0; i < added.size(); ++i) {
            if (next_pos[i] != std::string_view::npos && next_pos[i] < offset)
                next_pos[i] = text.find(added[i].first, offset);
            const std::size_t at = next_pos[i];
            if (at != std::string_view::npos &&
                (at < best_pos || (at == best_pos && added[i].first.size() > best_len))) {
                best_pos = at;
                best_len = added[i].first.size();
                best_id = added[i].second;
            }
        }
        if (best_pos == std::string_view::npos) {
            impl_->encode_plain(text.substr(offset), out);
            break;
        }
        impl_->encode_plain(text.substr(offset, best_pos - offset), out);
        out.push_back(best_id);
        offset = best_pos + best_len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids,
                              bool skip_special_tokens) const {
    std::string raw_bytes;
    std::string result;
    const auto flush_bytes = [&]() {
        if (!raw_bytes.empty()) {
            result.append(sanitize_utf8_bytes(raw_bytes));
            raw_bytes.clear();
        }
    };
    for (const std::int32_t id : ids) {
        if (skip_special_tokens && impl_->special_ids.count(id))
            continue;
        const auto it = impl_->inverse.find(id);
        if (it == impl_->inverse.end())
            throw std::invalid_argument("Qwen4-MoE token id is outside tokenizer vocabulary");
        if (impl_->added_ids.count(id)) {
            flush_bytes();
            result.append(it->second);
            continue;
        }
        const auto piece = icu::UnicodeString::fromUTF8(it->second);
        for (std::int32_t i = 0; i < piece.length();) {
            const UChar32 cp = piece.char32At(i);
            i += U16_LENGTH(cp);
            const auto decoded = impl_->byte_decoder.find(cp);
            if (decoded == impl_->byte_decoder.end()) {
                raw_bytes.append(to_utf8(icu::UnicodeString(cp)));
            } else {
                raw_bytes.push_back(static_cast<char>(decoded->second));
            }
        }
    }
    flush_bytes();
    return result;
}

std::int32_t Tokenizer::vocab_size() const {
    return static_cast<std::int32_t>(impl_->inverse.size());
}

std::int32_t Tokenizer::added_token_id(std::string_view content) const {
    for (const auto& [text, id] : impl_->added) {
        if (text == content)
            return id;
    }
    return -1;
}

} // namespace trtmc::qwen4_moe

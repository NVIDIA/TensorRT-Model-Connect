/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omdet_turbo/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::omdet_turbo {
namespace {

constexpr std::string_view kBosToken = "<|startoftext|>";
constexpr std::string_view kEosToken = "<|endoftext|>";
constexpr std::string_view kSuffix = "</w>";
constexpr std::string_view kSplitPattern =
    R"(<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+)";
constexpr std::size_t kMaxTokenizerBytes = 8U * 1024U * 1024U;
constexpr std::size_t kMaxInputBytes = 8192U;
// Upper bound for a pipeline-generated default task ("Detect <c1>, ..., <c256>.").
constexpr std::size_t kMaxGeneratedTaskBytes = 256U * kMaxInputBytes + 1024U;

std::array<std::string, 256> make_byte_symbols() {
    std::array<std::string, 256> symbols;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        icu::UnicodeString(static_cast<UChar32>(visible ? b : extra++))
            .toUTF8String(symbols[static_cast<std::size_t>(b)]);
    }
    return symbols;
}

void check_icu(UErrorCode status) {
    if (U_FAILURE(status)) {
        throw std::runtime_error(std::string("OmDet-Turbo ICU error: ") + u_errorName(status));
    }
}

void validate_utf8_input(std::string_view text, std::size_t max_bytes) {
    if (text.size() > max_bytes)
        throw std::invalid_argument("OmDet-Turbo text input exceeds maximum byte limit");
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto len = static_cast<std::int32_t>(text.size());
    std::int32_t pos = 0;
    while (pos < len) {
        UChar32 cp = 0;
        U8_NEXT(bytes, pos, len, cp);
        if (cp < 0)
            throw std::invalid_argument("OmDet-Turbo text input contains invalid UTF-8");
    }
}

std::int32_t require_u32_field(const nlohmann::json& obj, const char* key, std::int32_t min_val,
                               std::int32_t max_val) {
    const auto& val = obj.at(key);
    if (!val.is_number_unsigned())
        throw std::invalid_argument(std::string("OmDet-Turbo tokenizer field is not uint: ") + key);
    const auto raw = val.get<std::uint64_t>();
    if (raw < static_cast<std::uint64_t>(min_val) || raw > static_cast<std::uint64_t>(max_val))
        throw std::invalid_argument(std::string("OmDet-Turbo tokenizer field out of range: ") +
                                    key);
    return static_cast<std::int32_t>(raw);
}

struct MergeEntry {
    int rank;
    std::int32_t result;
};

struct SymbolNode {
    std::int32_t id;
    int prev;
    int next;
};

struct MergeCandidate {
    int rank;
    int left;
    int right;
    std::int32_t result;

    bool operator>(const MergeCandidate& other) const noexcept {
        return std::tie(rank, left) > std::tie(other.rank, other.left);
    }
};

struct UniqueKeySax : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    bool has_duplicate{false};
    bool has_parse_error{false};

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        scopes.emplace_back();
        return true;
    }
    bool key(string_t& val) override {
        if (!scopes.empty() && !scopes.back().insert(val).second) {
            has_duplicate = true;
            return false;
        }
        return true;
    }
    bool end_object() override {
        if (!scopes.empty())
            scopes.pop_back();
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception&) override {
        has_parse_error = true;
        return false;
    }
};

nlohmann::json parse_unique_json(std::string_view payload, const char* label) {
    UniqueKeySax sax;
    nlohmann::json::sax_parse(payload.begin(), payload.end(), &sax);
    if (sax.has_duplicate)
        throw std::invalid_argument(std::string("Duplicate JSON key in ") + label);
    if (sax.has_parse_error)
        throw std::invalid_argument(std::string("Malformed JSON in ") + label);
    return nlohmann::json::parse(payload.begin(), payload.end());
}

} // namespace

struct ClipBpeTokenizer::Impl {
    std::int32_t max_len{77};
    std::int32_t vocab_len{0};
    std::int32_t bos_id{0};
    std::int32_t eos_id{0};
    std::int32_t pad_id{0};

    const icu::Normalizer2* nfc{nullptr};
    std::unique_ptr<icu::RegexPattern> split_re;
    std::unique_ptr<icu::RegexPattern> ws_re;
    std::array<std::int32_t, 256> byte_ids{};
    std::array<std::int32_t, 256> last_byte_ids{};
    std::unordered_map<std::uint64_t, MergeEntry> merges;

    std::uint64_t pair_key(std::int32_t left, std::int32_t right) const noexcept {
        return static_cast<std::uint64_t>(left) * static_cast<std::uint64_t>(vocab_len) +
               static_cast<std::uint64_t>(right);
    }

    explicit Impl(std::string_view payload) {
        if (payload.empty() || payload.size() > kMaxTokenizerBytes)
            throw std::invalid_argument("OmDet-Turbo tokenizer payload has invalid size");
        const auto root = parse_unique_json(payload, "omdet_turbo tokenizer.json");
        if (!root.is_object() || root.at("version") != "1.0" || root.at("type") != "clip_bpe" ||
            root.at("bos_token") != kBosToken || root.at("eos_token") != kEosToken ||
            root.at("end_of_word_suffix") != kSuffix) {
            throw std::invalid_argument("OmDet-Turbo tokenizer header does not match CLIP profile");
        }
        max_len = require_u32_field(root, "max_length", 2, 4096);
        const auto& vocab = root.at("vocab");
        const auto& rules = root.at("merges");
        if (!vocab.is_object() || vocab.empty() || vocab.size() > 1U << 20 || !rules.is_array()) {
            throw std::invalid_argument("OmDet-Turbo tokenizer vocab or merges has invalid shape");
        }
        vocab_len = static_cast<std::int32_t>(vocab.size());
        bos_id = require_u32_field(root, "bos_token_id", 0, vocab_len - 1);
        eos_id = require_u32_field(root, "eos_token_id", 0, vocab_len - 1);
        pad_id = require_u32_field(root, "pad_token_id", 0, vocab_len - 1);

        std::vector<bool> seen(static_cast<std::size_t>(vocab_len), false);
        std::unordered_map<std::string, std::int32_t> token_to_id;
        token_to_id.reserve(vocab.size());
        for (const auto& entry : vocab.items()) {
            if (entry.key().empty() || entry.key().size() > 2U * kMaxInputBytes ||
                !entry.value().is_number_unsigned()) {
                throw std::invalid_argument("OmDet-Turbo tokenizer contains invalid vocab entry");
            }
            const auto raw_id = entry.value().get<std::uint64_t>();
            if (raw_id >= static_cast<std::uint64_t>(vocab_len))
                throw std::invalid_argument("OmDet-Turbo tokenizer vocab ID out of range");
            const auto id = static_cast<std::int32_t>(raw_id);
            if (seen[static_cast<std::size_t>(id)])
                throw std::invalid_argument("OmDet-Turbo tokenizer duplicates a vocab ID");
            seen[static_cast<std::size_t>(id)] = true;
            token_to_id.emplace(entry.key(), id);
        }

        const auto id_for = [&](const std::string& tok) -> std::int32_t {
            const auto it = token_to_id.find(tok);
            if (it == token_to_id.end())
                throw std::invalid_argument("OmDet-Turbo tokenizer missing token: " + tok);
            return it->second;
        };

        if (id_for(std::string(kBosToken)) != bos_id || id_for(std::string(kEosToken)) != eos_id)
            throw std::invalid_argument("OmDet-Turbo tokenizer BOS/EOS IDs disagree with vocab");

        const auto symbols = make_byte_symbols();
        for (std::size_t b = 0; b < 256; ++b) {
            byte_ids[b] = id_for(symbols[b]);
            last_byte_ids[b] = id_for(symbols[b] + std::string(kSuffix));
        }

        merges.reserve(rules.size());
        int rank = 0;
        for (const auto& item : rules) {
            if (!item.is_string())
                throw std::invalid_argument("OmDet-Turbo BPE merge rule must be a string");
            const auto& rule = item.get_ref<const std::string&>();
            const auto sp = rule.find(' ');
            if (sp == 0 || sp == std::string::npos || sp + 1 == rule.size() ||
                rule.find(' ', sp + 1) != std::string::npos) {
                throw std::invalid_argument("OmDet-Turbo BPE merge rule has invalid format");
            }
            const std::string left = rule.substr(0, sp);
            const std::string right = rule.substr(sp + 1);
            const auto key = pair_key(id_for(left), id_for(right));
            if (!merges.emplace(key, MergeEntry{rank++, id_for(left + right)}).second)
                throw std::invalid_argument("OmDet-Turbo BPE merge rule is duplicated");
        }

        UErrorCode status = U_ZERO_ERROR;
        split_re.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kSplitPattern), 0, status));
        ws_re.reset(icu::RegexPattern::compile(icu::UnicodeString("\\s+"), 0, status));
        nfc = icu::Normalizer2::getNFCInstance(status);
        check_icu(status);
    }

    void encode_word(std::string_view utf8_bytes, std::vector<std::int32_t>& out) const {
        if (utf8_bytes.empty())
            return;
        const auto limit = static_cast<std::size_t>(max_len - 1);
        const int n = static_cast<int>(utf8_bytes.size());
        std::vector<SymbolNode> nodes;
        nodes.reserve(utf8_bytes.size());
        for (int i = 0; i < n; ++i) {
            const auto b = static_cast<std::uint8_t>(utf8_bytes[static_cast<std::size_t>(i)]);
            nodes.push_back(SymbolNode{i + 1 == n ? last_byte_ids[b] : byte_ids[b], i - 1,
                                       i + 1 == n ? -1 : i + 1});
        }

        std::priority_queue<MergeCandidate, std::vector<MergeCandidate>,
                            std::greater<MergeCandidate>>
            pq;
        const auto push_pair = [&](int left) {
            if (left < 0 || nodes[static_cast<std::size_t>(left)].next < 0)
                return;
            const int right = nodes[static_cast<std::size_t>(left)].next;
            const auto it = merges.find(pair_key(nodes[static_cast<std::size_t>(left)].id,
                                                 nodes[static_cast<std::size_t>(right)].id));
            if (it != merges.end())
                pq.push(MergeCandidate{it->second.rank, left, right, it->second.result});
        };
        for (int i = 0; i + 1 < n; ++i)
            push_pair(i);

        while (!pq.empty()) {
            const auto cand = pq.top();
            pq.pop();
            auto& left = nodes[static_cast<std::size_t>(cand.left)];
            auto& right = nodes[static_cast<std::size_t>(cand.right)];
            if (left.id < 0 || right.id < 0 || left.next != cand.right)
                continue;
            const auto it = merges.find(pair_key(left.id, right.id));
            if (it == merges.end() || it->second.rank != cand.rank)
                continue;
            left.id = cand.result;
            left.next = right.next;
            if (left.next >= 0)
                nodes[static_cast<std::size_t>(left.next)].prev = cand.left;
            right.id = -1;
            push_pair(left.prev);
            push_pair(cand.left);
        }

        for (int idx = 0; idx >= 0 && out.size() < limit;
             idx = nodes[static_cast<std::size_t>(idx)].next) {
            out.push_back(nodes[static_cast<std::size_t>(idx)].id);
        }
    }

    void encode_segment(const icu::UnicodeString& seg, std::vector<std::int32_t>& out) const {
        const auto limit = static_cast<std::size_t>(max_len - 1);
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString normalized;
        nfc->normalize(seg, normalized, status);
        std::unique_ptr<icu::RegexMatcher> ws_matcher(ws_re->matcher(normalized, status));
        check_icu(status);
        icu::UnicodeString compact = ws_matcher->replaceAll(icu::UnicodeString(" "), status);
        check_icu(status);
        compact.trim();

        // Lowercase each Unicode scalar independently to avoid context-dependent mappings.
        icu::UnicodeString lower;
        for (std::int32_t i = 0; i < compact.length();) {
            const UChar32 cp = compact.char32At(i);
            lower.append(icu::UnicodeString(cp).toLower(icu::Locale::getRoot()));
            i += U16_LENGTH(cp);
        }

        const icu::UnicodeString bos_str = icu::UnicodeString::fromUTF8(kBosToken);
        std::int32_t cursor = 0;
        while (cursor < lower.length() && out.size() < limit) {
            const std::int32_t bos_pos = lower.indexOf(bos_str, cursor);
            const std::int32_t stop = bos_pos < 0 ? lower.length() : bos_pos;
            const icu::UnicodeString piece_span = lower.tempSubStringBetween(cursor, stop);
            std::unique_ptr<icu::RegexMatcher> matcher(split_re->matcher(piece_span, status));
            check_icu(status);
            while (out.size() < limit && matcher->find(status)) {
                std::string token_utf8;
                matcher->group(status).toUTF8String(token_utf8);
                encode_word(token_utf8, out);
            }
            check_icu(status);
            if (bos_pos < 0 || out.size() >= limit)
                break;
            out.push_back(bos_id);
            cursor = bos_pos + bos_str.length();
        }
    }
    EncodedText encode_with_limit(std::string_view text, std::size_t max_bytes) const {
        validate_utf8_input(text, max_bytes);
        const auto limit = static_cast<std::size_t>(max_len - 1);
        const icu::UnicodeString source = icu::UnicodeString::fromUTF8(text);
        const icu::UnicodeString eos_str = icu::UnicodeString::fromUTF8(kEosToken);

        std::vector<std::int32_t> tokens;
        tokens.reserve(static_cast<std::size_t>(max_len));
        tokens.push_back(bos_id);

        std::int32_t cursor = 0;
        while (cursor < source.length() && tokens.size() < limit) {
            const std::int32_t eos_pos = source.indexOf(eos_str, cursor);
            const std::int32_t stop = eos_pos < 0 ? source.length() : eos_pos;
            encode_segment(source.tempSubStringBetween(cursor, stop), tokens);
            if (eos_pos < 0 || tokens.size() >= limit)
                break;
            tokens.push_back(eos_id);
            cursor = eos_pos + eos_str.length();
        }
        tokens.push_back(eos_id);

        EncodedText result;
        result.attention_length = static_cast<std::int32_t>(tokens.size());
        result.input_ids.assign(static_cast<std::size_t>(max_len), pad_id);
        std::copy(tokens.begin(), tokens.end(), result.input_ids.begin());

        // Match PyTorch hidden_states.argmax(dim=-1): first index of the maximum token ID.
        const auto max_it = std::max_element(result.input_ids.begin(), result.input_ids.end());
        result.eos_index =
            static_cast<std::int32_t>(std::distance(result.input_ids.begin(), max_it));
        return result;
    }
};

ClipBpeTokenizer::ClipBpeTokenizer(std::string_view json_payload)
    : impl_(std::make_unique<Impl>(json_payload)) {}

ClipBpeTokenizer::~ClipBpeTokenizer() = default;

std::int32_t ClipBpeTokenizer::max_length() const noexcept {
    return impl_->max_len;
}

std::int32_t ClipBpeTokenizer::vocab_size() const noexcept {
    return impl_->vocab_len;
}

EncodedText ClipBpeTokenizer::encode(std::string_view text) const {
    return impl_->encode_with_limit(text, kMaxInputBytes);
}

EncodedText ClipBpeTokenizer::encode_generated_task(std::string_view text) const {
    return impl_->encode_with_limit(text, kMaxGeneratedTaskBytes);
}

} // namespace trtmc::omdet_turbo

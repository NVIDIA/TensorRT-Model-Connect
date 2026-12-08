/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ibert/runtime/tokenizer.h"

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
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::ibert {
namespace {

constexpr std::size_t kMaxTokenizerBytes = 16 * 1024 * 1024;
constexpr std::size_t kMaxTextBytes = 1024 * 1024;
// GPT-2 ByteLevel BPE pre-tokenization pattern and 256-entry byte-to-Unicode symbol table
// (adapted from openai/gpt-2; see families/ibert/NOTICE).
constexpr std::string_view kGpt2Pattern =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)";

std::array<std::string, 256> gpt2_byte_symbols() {
    std::array<std::string, 256> symbols;
    int next_cp = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174);
        icu::UnicodeString(static_cast<UChar32>(direct ? byte : next_cp++))
            .toUTF8String(symbols[static_cast<std::size_t>(byte)]);
    }
    return symbols;
}

void check_icu(UErrorCode status, const char* context) {
    if (U_FAILURE(status)) {
        throw std::runtime_error(std::string("I-BERT ICU error (") + context +
                                 "): " + u_errorName(status));
    }
}

void validate_utf8(std::string_view text) {
    if (text.size() > kMaxTextBytes) {
        throw std::invalid_argument("I-BERT input text exceeds maximum byte budget");
    }
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto length = static_cast<std::int32_t>(text.size());
    std::int32_t pos = 0;
    while (pos < length) {
        UChar32 cp = 0;
        U8_NEXT(bytes, pos, length, cp);
        if (cp < 0) {
            throw std::invalid_argument("I-BERT input text is not valid UTF-8");
        }
    }
}

bool is_word_char(UChar32 cp) {
    // Match Unicode UAX#18 / Rust regex \w used by tokenizers single_word boundaries:
    // Alphabetic, Mark (Mn/Mc/Me), Decimal_Number (Nd), Connector_Punctuation (Pc), Join_Control.
    if (u_hasBinaryProperty(cp, UCHAR_ALPHABETIC) || u_hasBinaryProperty(cp, UCHAR_JOIN_CONTROL)) {
        return true;
    }
    const auto mask = U_GET_GC_MASK(cp);
    return (mask & (U_GC_M_MASK | U_GC_ND_MASK | U_GC_PC_MASK)) != 0;
}

bool is_whitespace_cp(UChar32 cp) {
    return u_isUWhiteSpace(cp) != 0;
}

std::size_t prev_utf8_cp(std::string_view text, std::size_t offset, UChar32& out_cp) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    std::int32_t pos = static_cast<std::int32_t>(offset);
    U8_PREV(bytes, 0, pos, out_cp);
    return static_cast<std::size_t>(pos);
}

std::size_t next_utf8_cp(std::string_view text, std::size_t offset, UChar32& out_cp) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto length = static_cast<std::int32_t>(text.size());
    std::int32_t pos = static_cast<std::int32_t>(offset);
    U8_NEXT(bytes, pos, length, out_cp);
    return static_cast<std::size_t>(pos);
}

bool read_optional_bool(const nlohmann::json& obj, const char* key, bool default_value) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return default_value;
    }
    if (!it->is_boolean()) {
        throw std::invalid_argument(std::string("I-BERT tokenizer.json field '") + key +
                                    "' must be a boolean");
    }
    return it->get<bool>();
}

struct DuplicateKeyDetector : nlohmann::json_sax<nlohmann::json> {
    std::vector<std::unordered_set<std::string>> stack;
    bool duplicate = false;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        stack.emplace_back();
        return true;
    }
    bool end_object() override {
        if (!stack.empty()) {
            stack.pop_back();
        }
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool key(string_t& val) override {
        if (!stack.empty() && !stack.back().insert(val).second) {
            duplicate = true;
            return false;
        }
        return true;
    }
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override {
        return false;
    }
};

void reject_duplicate_keys(std::string_view json_text) {
    DuplicateKeyDetector detector;
    const bool ok = nlohmann::json::sax_parse(json_text.begin(), json_text.end(), &detector);
    if (detector.duplicate) {
        throw std::invalid_argument("I-BERT tokenizer.json contains a duplicate key");
    }
    if (!ok) {
        throw std::invalid_argument("I-BERT tokenizer.json is not valid JSON");
    }
}

struct AddedToken {
    std::int32_t id = 0;
    std::string content;
    bool single_word = false;
    bool lstrip = false;
    bool rstrip = false;
};

struct MergeRule {
    std::int32_t rank = 0;
    std::int32_t result = 0;
};

struct Symbol {
    std::int32_t id = 0;
    std::int32_t prev = -1;
    std::int32_t next = -1;
};

struct CandidateMerge {
    std::int32_t rank = 0;
    std::int32_t left = 0;
    std::int32_t right = 0;
    std::int32_t result = 0;
    bool operator>(const CandidateMerge& other) const {
        return std::tie(rank, left) > std::tie(other.rank, other.left);
    }
};

} // namespace

struct ByteLevelBpeTokenizer::Impl {
    std::int32_t vocab_size = 0;
    std::int32_t bos_id = 0;
    std::int32_t eos_id = 0;
    std::size_t max_token_bytes = 1;
    bool add_prefix_space = false;
    bool use_regex = true;
    std::array<std::int32_t, 256> byte_ids{};
    std::unordered_map<std::uint64_t, MergeRule> merges;
    std::vector<AddedToken> added_tokens;
    std::unique_ptr<icu::RegexPattern> pattern;

    std::uint64_t pair_key(std::int32_t left, std::int32_t right) const noexcept {
        return static_cast<std::uint64_t>(left) * static_cast<std::uint64_t>(vocab_size) +
               static_cast<std::uint64_t>(right);
    }

    Impl(std::string_view source, std::int32_t expected_vocab_size, std::int32_t expected_bos_id,
         std::int32_t expected_eos_id, std::int32_t expected_mask_id)
        : vocab_size(expected_vocab_size), bos_id(expected_bos_id), eos_id(expected_eos_id) {
        if (source.empty() || source.size() > kMaxTokenizerBytes) {
            throw std::invalid_argument("I-BERT tokenizer.json size is invalid");
        }
        if (expected_vocab_size <= 0) {
            throw std::invalid_argument("I-BERT tokenizer expected_vocab_size must be positive");
        }
        reject_duplicate_keys(source);
        const auto doc = nlohmann::json::parse(source);
        if (!doc.is_object()) {
            throw std::invalid_argument("I-BERT tokenizer.json must be a JSON object");
        }
        if (!doc.contains("version") || doc.at("version") != "1.0") {
            throw std::invalid_argument("I-BERT tokenizer.json version must be '1.0'");
        }
        if (doc.contains("normalizer") && !doc.at("normalizer").is_null()) {
            throw std::invalid_argument("I-BERT tokenizer.json normalizer must be null");
        }

        const auto& pre = doc.at("pre_tokenizer");
        if (!pre.is_object() || !pre.contains("type") || pre.at("type") != "ByteLevel") {
            throw std::invalid_argument("I-BERT tokenizer.json requires ByteLevel pre_tokenizer");
        }
        add_prefix_space = read_optional_bool(pre, "add_prefix_space", false);
        (void)read_optional_bool(pre, "trim_offsets", true);
        use_regex = read_optional_bool(pre, "use_regex", true);

        const auto& post = doc.at("post_processor");
        if (!post.is_object() || !post.contains("type") || post.at("type") != "RobertaProcessing") {
            throw std::invalid_argument(
                "I-BERT tokenizer.json requires RobertaProcessing post_processor");
        }
        const auto& cls = post.at("cls");
        const auto& sep = post.at("sep");
        if (!cls.is_array() || cls.size() != 2 || !cls[0].is_string() ||
            !cls[1].is_number_unsigned() || !sep.is_array() || sep.size() != 2 ||
            !sep[0].is_string() || !sep[1].is_number_unsigned()) {
            throw std::invalid_argument("I-BERT tokenizer.json cls/sep format is invalid");
        }
        if (cls[1].get<std::uint64_t>() != static_cast<std::uint64_t>(bos_id) ||
            sep[1].get<std::uint64_t>() != static_cast<std::uint64_t>(eos_id)) {
            throw std::invalid_argument("I-BERT tokenizer.json cls/sep IDs mismatch runtime.json");
        }

        const auto& model = doc.at("model");
        if (!model.is_object()) {
            throw std::invalid_argument("I-BERT tokenizer.json model must be an object");
        }
        if (model.contains("type") && model.at("type") != "BPE") {
            throw std::invalid_argument(
                "I-BERT tokenizer.json model.type must be 'BPE' when present");
        }
        if (model.contains("dropout") && !model.at("dropout").is_null()) {
            throw std::invalid_argument("I-BERT tokenizer.json model.dropout must be null");
        }
        for (const char* empty_field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
            if (model.contains(empty_field) && !model.at(empty_field).is_null()) {
                if (!model.at(empty_field).is_string() ||
                    !model.at(empty_field).get_ref<const std::string&>().empty()) {
                    throw std::invalid_argument(std::string("I-BERT tokenizer.json model.") +
                                                empty_field + " must be empty");
                }
            }
        }
        for (const char* false_field : {"fuse_unk", "byte_fallback", "ignore_merges"}) {
            if (model.contains(false_field) && !model.at(false_field).is_null()) {
                if (!model.at(false_field).is_boolean() || model.at(false_field).get<bool>()) {
                    throw std::invalid_argument(std::string("I-BERT tokenizer.json model.") +
                                                false_field + " must be false");
                }
            }
        }

        const auto& vocab = model.at("vocab");
        if (!vocab.is_object() || vocab.empty() ||
            vocab.size() > static_cast<std::size_t>(vocab_size)) {
            throw std::invalid_argument("I-BERT tokenizer.json base vocab size is out of range");
        }
        const std::size_t base_vocab_size = vocab.size();
        std::vector<bool> seen(static_cast<std::size_t>(vocab_size), false);
        std::unordered_map<std::string, std::int32_t> token_to_id;
        token_to_id.reserve(base_vocab_size);
        for (const auto& entry : vocab.items()) {
            if (entry.key().empty() || !entry.value().is_number_unsigned()) {
                throw std::invalid_argument("I-BERT tokenizer.json has an invalid vocab entry");
            }
            const auto raw_id = entry.value().get<std::uint64_t>();
            if (raw_id >= static_cast<std::uint64_t>(base_vocab_size)) {
                throw std::invalid_argument(
                    "I-BERT tokenizer.json base vocab ID out of contiguous range");
            }
            const auto id = static_cast<std::int32_t>(raw_id);
            if (seen[static_cast<std::size_t>(id)]) {
                throw std::invalid_argument("I-BERT tokenizer.json repeats a vocab ID");
            }
            seen[static_cast<std::size_t>(id)] = true;
            max_token_bytes = std::max(max_token_bytes, entry.key().size());
            token_to_id.emplace(entry.key(), id);
        }

        const auto lookup_id = [&](const std::string& token) -> std::int32_t {
            const auto it = token_to_id.find(token);
            if (it == token_to_id.end()) {
                throw std::invalid_argument("I-BERT tokenizer.json missing required vocab token");
            }
            return it->second;
        };

        const auto symbols = gpt2_byte_symbols();
        for (std::size_t i = 0; i < symbols.size(); ++i) {
            byte_ids[i] = lookup_id(symbols[i]);
        }

        const auto& raw_merges = model.at("merges");
        if (!raw_merges.is_array()) {
            throw std::invalid_argument("I-BERT tokenizer.json model.merges must be an array");
        }
        merges.reserve(raw_merges.size());
        enum class MergeKind { kUnset, kString, kPair };
        MergeKind kind = MergeKind::kUnset;
        std::int32_t rank = 0;
        for (std::size_t idx = 0; idx < raw_merges.size(); ++idx) {
            const auto& item = raw_merges[idx];
            std::string left;
            std::string right;
            if (item.is_string()) {
                const auto& rule = item.get_ref<const std::string&>();
                if (idx == 0 && rule.rfind("#version", 0) == 0) {
                    continue;
                }
                if (kind == MergeKind::kPair) {
                    throw std::invalid_argument("I-BERT tokenizer.json mixes merge formats");
                }
                kind = MergeKind::kString;
                const auto sep_pos = rule.find(' ');
                if (sep_pos == 0 || sep_pos == std::string::npos || sep_pos + 1 == rule.size() ||
                    rule.find(' ', sep_pos + 1) != std::string::npos) {
                    throw std::invalid_argument("I-BERT tokenizer.json has an invalid merge rule");
                }
                left = rule.substr(0, sep_pos);
                right = rule.substr(sep_pos + 1);
            } else if (item.is_array()) {
                if (kind == MergeKind::kString) {
                    throw std::invalid_argument("I-BERT tokenizer.json mixes merge formats");
                }
                kind = MergeKind::kPair;
                if (item.size() != 2 || !item[0].is_string() || !item[1].is_string()) {
                    throw std::invalid_argument("I-BERT tokenizer.json has an invalid merge pair");
                }
                left = item[0].get<std::string>();
                right = item[1].get<std::string>();
                if (left.empty() || right.empty()) {
                    throw std::invalid_argument("I-BERT tokenizer.json has an empty merge token");
                }
            } else {
                throw std::invalid_argument("I-BERT tokenizer.json has unsupported merge entry");
            }
            const auto left_id = lookup_id(left);
            const auto right_id = lookup_id(right);
            const auto merged_id = lookup_id(left + right);
            if (!merges.emplace(pair_key(left_id, right_id), MergeRule{rank++, merged_id}).second) {
                throw std::invalid_argument("I-BERT tokenizer.json repeats a BPE merge pair");
            }
        }

        if (!doc.contains("added_tokens") || !doc.at("added_tokens").is_array()) {
            throw std::invalid_argument("I-BERT tokenizer.json added_tokens must be an array");
        }
        const auto& raw_added = doc.at("added_tokens");
        std::unordered_set<std::string> seen_contents;
        std::unordered_set<std::int32_t> seen_added_ids;
        bool saw_mask_token = false;
        for (const auto& entry : raw_added) {
            if (!entry.is_object() || !entry.contains("id") ||
                !entry.at("id").is_number_unsigned() || !entry.contains("content") ||
                !entry.at("content").is_string()) {
                throw std::invalid_argument("I-BERT tokenizer.json added_tokens entry is invalid");
            }
            const auto raw_id = entry.at("id").get<std::uint64_t>();
            if (raw_id >= static_cast<std::uint64_t>(vocab_size)) {
                throw std::invalid_argument("I-BERT tokenizer.json added token ID out of range");
            }
            AddedToken tok;
            tok.id = static_cast<std::int32_t>(raw_id);
            tok.content = entry.at("content").get<std::string>();
            if (tok.content.empty() || !seen_contents.insert(tok.content).second) {
                throw std::invalid_argument(
                    "I-BERT tokenizer.json added token content is empty or duplicated");
            }
            if (!seen_added_ids.insert(tok.id).second) {
                throw std::invalid_argument("I-BERT tokenizer.json repeats an added token ID");
            }
            tok.single_word = read_optional_bool(entry, "single_word", false);
            tok.lstrip = read_optional_bool(entry, "lstrip", false);
            tok.rstrip = read_optional_bool(entry, "rstrip", false);
            (void)read_optional_bool(entry, "normalized", true);
            (void)read_optional_bool(entry, "special", false);
            const auto vocab_it = token_to_id.find(tok.content);
            if (vocab_it != token_to_id.end()) {
                if (vocab_it->second != tok.id) {
                    throw std::invalid_argument(
                        "I-BERT tokenizer.json added token ID disagrees with vocab");
                }
            } else if (seen[static_cast<std::size_t>(tok.id)]) {
                throw std::invalid_argument(
                    "I-BERT tokenizer.json added token ID collides with base vocab");
            } else {
                seen[static_cast<std::size_t>(tok.id)] = true;
                token_to_id.emplace(tok.content, tok.id);
            }
            if (tok.content == "<mask>") {
                if (tok.id != expected_mask_id) {
                    throw std::invalid_argument(
                        "I-BERT tokenizer.json '<mask>' ID disagrees with runtime.json");
                }
                saw_mask_token = true;
            }
            added_tokens.push_back(std::move(tok));
        }
        if (!saw_mask_token) {
            throw std::invalid_argument(
                "I-BERT tokenizer.json must declare a '<mask>' added token");
        }
        if (!std::all_of(seen.begin(), seen.end(), [](bool present) { return present; })) {
            throw std::invalid_argument(
                "I-BERT tokenizer.json base vocab plus added_tokens must be contiguous without "
                "gaps");
        }
        if (lookup_id(cls[0].get<std::string>()) != bos_id ||
            lookup_id(sep[0].get<std::string>()) != eos_id) {
            throw std::invalid_argument("I-BERT tokenizer.json cls/sep token mismatch");
        }

        UErrorCode status = U_ZERO_ERROR;
        const icu::UnicodeString expr = icu::UnicodeString::fromUTF8(kGpt2Pattern);
        pattern.reset(icu::RegexPattern::compile(expr, 0, status));
        check_icu(status, "compile GPT-2 regex");
    }

    void encode_bpe_piece(std::string_view bytes, std::vector<std::int32_t>& out,
                          std::size_t max_body_tokens) const {
        if (bytes.empty() || out.size() > max_body_tokens) {
            return;
        }
        // Pigeonhole bound: each ByteLevel BPE token encodes at most max_token_bytes raw bytes.
        // Only short-circuit when the lower bound proves this piece strictly exceeds the remaining
        // budget (max_body_tokens - out.size()); otherwise run full BPE to produce exact token IDs.
        const std::size_t remaining_budget = max_body_tokens - out.size();
        const std::size_t min_tokens_needed = (bytes.size() - 1) / max_token_bytes + 1;
        if (min_tokens_needed > remaining_budget) {
            if (max_body_tokens < std::numeric_limits<std::size_t>::max()) {
                out.resize(max_body_tokens + 1, byte_ids[static_cast<std::uint8_t>(bytes[0])]);
            }
            return;
        }
        const auto length = static_cast<std::int32_t>(bytes.size());
        std::vector<Symbol> symbols;
        symbols.reserve(bytes.size());
        for (std::int32_t i = 0; i < length; ++i) {
            const auto byte = static_cast<std::uint8_t>(bytes[static_cast<std::size_t>(i)]);
            symbols.push_back({byte_ids[byte], i - 1, i + 1 == length ? -1 : i + 1});
        }
        std::priority_queue<CandidateMerge, std::vector<CandidateMerge>,
                            std::greater<CandidateMerge>>
            queue;
        const auto enqueue = [&](std::int32_t left) {
            if (left < 0) {
                return;
            }
            const std::int32_t right = symbols[static_cast<std::size_t>(left)].next;
            if (right < 0) {
                return;
            }
            const auto it = merges.find(pair_key(symbols[static_cast<std::size_t>(left)].id,
                                                 symbols[static_cast<std::size_t>(right)].id));
            if (it != merges.end()) {
                queue.push({it->second.rank, left, right, it->second.result});
            }
        };
        for (std::int32_t i = 0; i + 1 < length; ++i) {
            enqueue(i);
        }
        while (!queue.empty()) {
            const auto best = queue.top();
            queue.pop();
            auto& left = symbols[static_cast<std::size_t>(best.left)];
            auto& right = symbols[static_cast<std::size_t>(best.right)];
            if (left.id < 0 || right.id < 0 || left.next != best.right) {
                continue;
            }
            const auto it = merges.find(pair_key(left.id, right.id));
            if (it == merges.end() || it->second.rank != best.rank) {
                continue;
            }
            left.id = best.result;
            left.next = right.next;
            if (left.next >= 0) {
                symbols[static_cast<std::size_t>(left.next)].prev = best.left;
            }
            right.id = -1;
            enqueue(left.prev);
            enqueue(best.left);
        }
        const std::size_t limit = max_body_tokens < std::numeric_limits<std::size_t>::max()
                                      ? max_body_tokens + 1
                                      : max_body_tokens;
        for (std::int32_t i = 0; i >= 0 && out.size() < limit;
             i = symbols[static_cast<std::size_t>(i)].next) {
            out.push_back(symbols[static_cast<std::size_t>(i)].id);
        }
    }

    void encode_plain_segment(std::string_view segment, std::vector<std::int32_t>& out,
                              std::size_t max_body_tokens) const {
        if (segment.empty() || out.size() > max_body_tokens) {
            return;
        }
        std::string owned;
        if (add_prefix_space && segment.front() != ' ') {
            owned.reserve(segment.size() + 1);
            owned.push_back(' ');
            owned.append(segment.data(), segment.size());
            segment = owned;
        }
        if (!use_regex) {
            encode_bpe_piece(segment, out, max_body_tokens);
            return;
        }
        UErrorCode status = U_ZERO_ERROR;
        const icu::UnicodeString ustr = icu::UnicodeString::fromUTF8(segment);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(ustr, status));
        check_icu(status, "create regex matcher");
        while (out.size() <= max_body_tokens && matcher->find(status)) {
            std::string piece;
            matcher->group(status).toUTF8String(piece);
            check_icu(status, "extract regex match");
            encode_bpe_piece(piece, out, max_body_tokens);
        }
        check_icu(status, "iterate regex matcher");
    }

    struct Match {
        std::size_t match_start = 0;
        std::size_t match_end = 0;
        std::size_t token_index = 0;
    };

    bool find_next_added(std::string_view text, std::size_t cursor, Match& best) const {
        bool found = false;
        for (std::size_t idx = 0; idx < added_tokens.size(); ++idx) {
            const auto& tok = added_tokens[idx];
            std::size_t search_from = cursor;
            while (search_from < text.size()) {
                const auto pos = text.find(tok.content, search_from);
                if (pos == std::string_view::npos) {
                    break;
                }
                const auto raw_end = pos + tok.content.size();
                if (tok.single_word) {
                    bool ok = true;
                    if (pos > 0) {
                        UChar32 prev_cp = 0;
                        prev_utf8_cp(text, pos, prev_cp);
                        if (is_word_char(prev_cp)) {
                            ok = false;
                        }
                    }
                    if (ok && raw_end < text.size()) {
                        UChar32 next_cp = 0;
                        next_utf8_cp(text, raw_end, next_cp);
                        if (is_word_char(next_cp)) {
                            ok = false;
                        }
                    }
                    if (!ok) {
                        search_from = pos + 1;
                        continue;
                    }
                }
                std::size_t start = pos;
                std::size_t end = raw_end;
                if (tok.lstrip) {
                    while (start > cursor) {
                        UChar32 cp = 0;
                        const auto prev = prev_utf8_cp(text, start, cp);
                        if (!is_whitespace_cp(cp)) {
                            break;
                        }
                        start = prev;
                    }
                }
                if (tok.rstrip) {
                    while (end < text.size()) {
                        UChar32 cp = 0;
                        const auto next = next_utf8_cp(text, end, cp);
                        if (!is_whitespace_cp(cp)) {
                            break;
                        }
                        end = next;
                    }
                }
                if (!found || start < best.match_start ||
                    (start == best.match_start && end > best.match_end)) {
                    found = true;
                    best = {start, end, idx};
                }
                break;
            }
        }
        return found;
    }

    std::vector<std::int32_t> encode_body(std::string_view text,
                                          std::size_t max_body_tokens) const {
        validate_utf8(text);
        std::vector<std::int32_t> out;
        std::size_t cursor = 0;
        while (cursor < text.size() && out.size() <= max_body_tokens) {
            Match match;
            if (!find_next_added(text, cursor, match)) {
                encode_plain_segment(text.substr(cursor), out, max_body_tokens);
                break;
            }
            if (match.match_start > cursor) {
                encode_plain_segment(text.substr(cursor, match.match_start - cursor), out,
                                     max_body_tokens);
            }
            if (out.size() <= max_body_tokens) {
                out.push_back(added_tokens[match.token_index].id);
            }
            cursor = match.match_end;
        }
        return out;
    }
};

ByteLevelBpeTokenizer::ByteLevelBpeTokenizer(std::string_view tokenizer_json,
                                             std::int32_t expected_vocab_size,
                                             std::int32_t expected_bos_id,
                                             std::int32_t expected_eos_id,
                                             std::int32_t expected_mask_id)
    : impl_(std::make_unique<Impl>(tokenizer_json, expected_vocab_size, expected_bos_id,
                                   expected_eos_id, expected_mask_id)) {}

ByteLevelBpeTokenizer::~ByteLevelBpeTokenizer() = default;
ByteLevelBpeTokenizer::ByteLevelBpeTokenizer(ByteLevelBpeTokenizer&&) noexcept = default;
ByteLevelBpeTokenizer& ByteLevelBpeTokenizer::operator=(ByteLevelBpeTokenizer&&) noexcept = default;

std::vector<std::int32_t> ByteLevelBpeTokenizer::encode_body(std::string_view text,
                                                             std::size_t max_body_tokens) const {
    return impl_->encode_body(text, max_body_tokens);
}

std::int32_t ByteLevelBpeTokenizer::bos_token_id() const noexcept {
    return impl_->bos_id;
}
std::int32_t ByteLevelBpeTokenizer::eos_token_id() const noexcept {
    return impl_->eos_id;
}

} // namespace trtmc::ibert

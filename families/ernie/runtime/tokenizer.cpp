/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ernie/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/ustring.h>
#include <unicode/utf16.h>
#include <unordered_set>
#include <vector>

namespace trtmc::ernie {
namespace {

constexpr char32_t kUnicodeMax = 0x10FFFF;
constexpr std::int32_t kMaxWordCharsLimit = 1024;

struct UnicodeRange {
    char32_t lo;
    char32_t hi;
};

template <std::size_t N>
bool in_sorted_ranges(char32_t cp, const std::array<UnicodeRange, N>& ranges) {
    const auto it =
        std::lower_bound(ranges.begin(), ranges.end(), cp,
                         [](const UnicodeRange& r, char32_t value) { return r.hi < value; });
    return it != ranges.end() && it->lo <= cp;
}

char32_t next_codepoint(std::string_view text, std::size_t& cursor) {
    const auto first = static_cast<unsigned char>(text[cursor++]);
    if (first < 0x80)
        return static_cast<char32_t>(first);

    char32_t value = 0;
    char32_t minimum = 0;
    std::size_t continuation = 0;
    if (first >= 0xC2 && first <= 0xDF) {
        value = first & 0x1F;
        minimum = 0x80;
        continuation = 1;
    } else if (first >= 0xE0 && first <= 0xEF) {
        value = first & 0x0F;
        minimum = 0x800;
        continuation = 2;
    } else if (first >= 0xF0 && first <= 0xF4) {
        value = first & 0x07;
        minimum = 0x10000;
        continuation = 3;
    } else {
        throw std::invalid_argument("ERNIE text must be valid UTF-8");
    }
    if (continuation > text.size() - cursor)
        throw std::invalid_argument("ERNIE text has an incomplete UTF-8 sequence");
    for (std::size_t i = 0; i < continuation; ++i) {
        const auto byte = static_cast<unsigned char>(text[cursor++]);
        if ((byte & 0xC0) != 0x80)
            throw std::invalid_argument("ERNIE text has an invalid UTF-8 continuation byte");
        value = (value << 6) | (byte & 0x3F);
    }
    if (value < minimum || value > kUnicodeMax || (value >= 0xD800 && value <= 0xDFFF))
        throw std::invalid_argument("ERNIE text has an invalid Unicode scalar");
    return value;
}

void append_utf8(std::string& out, char32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

void validate_utf8(std::string_view text) {
    std::size_t cursor = 0;
    while (cursor < text.size())
        next_codepoint(text, cursor);
}

bool is_control(char32_t cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r')
        return false;
    const auto cat = u_charType(static_cast<UChar32>(cp));
    return cat == U_CONTROL_CHAR || cat == U_FORMAT_CHAR || cat == U_PRIVATE_USE_CHAR;
}

bool is_whitespace(char32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
        cp == 0x0085)
        return true;
    const auto cat = u_charType(static_cast<UChar32>(cp));
    return cat == U_SPACE_SEPARATOR || cat == U_LINE_SEPARATOR || cat == U_PARAGRAPH_SEPARATOR;
}

bool is_punctuation(char32_t cp) {
    if (cp < 0x80) {
        return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
               (cp >= 123 && cp <= 126);
    }
    return (U_GET_GC_MASK(static_cast<UChar32>(cp)) & U_GC_P_MASK) != 0;
}

constexpr std::array<UnicodeRange, 8> kCjkRanges{{
    {0x3400, 0x4DBF},
    {0x4E00, 0x9FFF},
    {0xF900, 0xFAFF},
    {0x20000, 0x2A6DF},
    {0x2A700, 0x2B73F},
    {0x2B740, 0x2B81F},
    {0x2B920, 0x2CEAF},
    {0x2F800, 0x2FA1F},
}};

bool is_cjk(char32_t cp) {
    return in_sorted_ranges(cp, kCjkRanges);
}

const icu::Normalizer2& nfd_normalizer() {
    UErrorCode status = U_ZERO_ERROR;
    const auto* inst = icu::Normalizer2::getNFDInstance(status);
    if (U_FAILURE(status) || inst == nullptr)
        throw std::runtime_error("ICU failed to initialize NFD normalizer");
    return *inst;
}

void append_nfd_codepoints(char32_t cp, const icu::Normalizer2& nfd, std::vector<char32_t>& out) {
    const icu::UnicodeString src(static_cast<UChar32>(cp));
    UErrorCode status = U_ZERO_ERROR;
    const icu::UnicodeString decomposed = nfd.normalize(src, status);
    if (U_FAILURE(status))
        throw std::runtime_error("ICU NFD normalization failed");
    const std::int32_t len = decomposed.length();
    for (std::int32_t i = 0; i < len;) {
        const UChar32 c = decomposed.char32At(i);
        out.push_back(static_cast<char32_t>(c));
        i += U16_LENGTH(c);
    }
}

void append_lowercased_utf8(char32_t cp, bool strip_accents, const icu::Normalizer2& nfd,
                            std::string& out) {
    // Lowercase one codepoint at a time using root locale to match Rust char::to_lowercase.
    UChar src[2];
    std::int32_t src_len = 0;
    UBool is_error = 0;
    U16_APPEND(src, src_len, 2, static_cast<UChar32>(cp), is_error);
    if (is_error)
        throw std::runtime_error("Invalid Unicode scalar during UTF-16 conversion");

    UChar dst[8];
    UErrorCode status = U_ZERO_ERROR;
    const std::int32_t dst_len = u_strToLower(dst, 8, src, src_len, "", &status);
    if (U_FAILURE(status) || dst_len < 0 || dst_len > 8)
        throw std::runtime_error("ICU codepoint lowercasing failed");

    std::vector<char32_t> decomposed;
    for (std::int32_t i = 0; i < dst_len;) {
        UChar32 c = 0;
        U16_NEXT(dst, i, dst_len, c);
        if (strip_accents) {
            decomposed.clear();
            append_nfd_codepoints(static_cast<char32_t>(c), nfd, decomposed);
            for (const char32_t dcp : decomposed) {
                if (u_charType(static_cast<UChar32>(dcp)) != U_NON_SPACING_MARK)
                    append_utf8(out, dcp);
            }
        } else {
            append_utf8(out, static_cast<char32_t>(c));
        }
    }
}

std::size_t shrink_utf8(std::string_view word, std::size_t start, std::size_t end) {
    if (end <= start)
        return start;
    std::size_t pos = end - 1;
    while (pos > start && (static_cast<unsigned char>(word[pos]) & 0xC0) == 0x80)
        --pos;
    return pos;
}

std::int32_t require_int32_range(const nlohmann::json& value, const char* label,
                                 std::int64_t minimum, std::int64_t maximum) {
    if (!value.is_number_integer())
        throw std::invalid_argument(std::string("ERNIE tokenizer requires integer ") + label);
    if (value.is_number_unsigned()) {
        const auto u = value.get<std::uint64_t>();
        if (minimum > 0 && u < static_cast<std::uint64_t>(minimum))
            throw std::invalid_argument(std::string("ERNIE tokenizer out-of-range ") + label);
        if (maximum < 0 || u > static_cast<std::uint64_t>(maximum))
            throw std::invalid_argument(std::string("ERNIE tokenizer out-of-range ") + label);
        return static_cast<std::int32_t>(u);
    }
    const auto s = value.get<std::int64_t>();
    if (s < minimum || s > maximum)
        throw std::invalid_argument(std::string("ERNIE tokenizer out-of-range ") + label);
    return static_cast<std::int32_t>(s);
}

bool require_bool_field(const nlohmann::json& obj, const char* key, const char* context) {
    if (!obj.contains(key) || !obj.at(key).is_boolean())
        throw std::invalid_argument(std::string("ERNIE tokenizer ") + context +
                                    " requires boolean " + key);
    return obj.at(key).get<bool>();
}

std::string require_string_field(const nlohmann::json& obj, const char* key, const char* context,
                                 bool allow_empty = false) {
    if (!obj.contains(key) || !obj.at(key).is_string())
        throw std::invalid_argument(std::string("ERNIE tokenizer ") + context +
                                    " requires string " + key);
    auto value = obj.at(key).get<std::string>();
    if (!allow_empty && value.empty())
        throw std::invalid_argument(std::string("ERNIE tokenizer ") + context + " " + key +
                                    " must be non-empty");
    return value;
}

std::pair<std::int32_t, std::int32_t>
parse_post_processor(const nlohmann::json& root,
                     const std::unordered_map<std::string, std::int32_t>& vocab,
                     std::int32_t vocab_size) {
    if (!root.contains("post_processor") || !root.at("post_processor").is_object())
        throw std::invalid_argument("ERNIE tokenizer requires post_processor object");
    const auto& pp = root.at("post_processor");
    const auto type = require_string_field(pp, "type", "post_processor");

    auto check_pair = [&](const std::string& tok, std::int32_t id, const char* label) {
        const auto it = vocab.find(tok);
        if (it != vocab.end() && it->second != id)
            throw std::invalid_argument(std::string("ERNIE post_processor ") + label +
                                        " id disagrees with vocab");
        return id;
    };

    if (type == "TemplateProcessing") {
        if (!pp.contains("single") || !pp.at("single").is_array() || pp.at("single").size() != 3 ||
            !pp.contains("special_tokens") || !pp.at("special_tokens").is_object())
            throw std::invalid_argument("ERNIE TemplateProcessing requires [CLS] A [SEP]");
        const auto& single = pp.at("single");
        const auto& specials = pp.at("special_tokens");
        if (!single[0].is_object() || single[0].size() != 1 ||
            !single[0].contains("SpecialToken") || !single[0]["SpecialToken"].is_object() ||
            !single[1].is_object() || single[1].size() != 1 || !single[1].contains("Sequence") ||
            !single[1]["Sequence"].is_object() || !single[2].is_object() || single[2].size() != 1 ||
            !single[2].contains("SpecialToken") || !single[2]["SpecialToken"].is_object())
            throw std::invalid_argument("ERNIE TemplateProcessing single template is invalid");
        const auto& cls_spec = single[0]["SpecialToken"];
        const auto& seq_spec = single[1]["Sequence"];
        const auto& sep_spec = single[2]["SpecialToken"];
        if (require_string_field(seq_spec, "id", "TemplateProcessing.Sequence") != "A" ||
            !seq_spec.contains("type_id") || !cls_spec.contains("type_id") ||
            !sep_spec.contains("type_id") ||
            require_int32_range(seq_spec.at("type_id"), "Sequence.type_id", 0, 0) != 0 ||
            require_int32_range(cls_spec.at("type_id"), "CLS.type_id", 0, 0) != 0 ||
            require_int32_range(sep_spec.at("type_id"), "SEP.type_id", 0, 0) != 0)
            throw std::invalid_argument("ERNIE TemplateProcessing single sequence must use type 0");
        auto resolve_key = [&](const std::string& key, const char* label) {
            if (!specials.contains(key) || !specials.at(key).is_object())
                throw std::invalid_argument(std::string("ERNIE TemplateProcessing lacks ") + label);
            const auto& entry = specials.at(key);
            if (!entry.contains("ids") || !entry.at("ids").is_array() ||
                entry.at("ids").size() != 1)
                throw std::invalid_argument(std::string("ERNIE TemplateProcessing invalid ") +
                                            label);
            const auto id = require_int32_range(entry.at("ids")[0], label, 0, vocab_size - 1);
            return check_pair(key, id, label);
        };
        const auto cls_key = require_string_field(cls_spec, "id", "TemplateProcessing.CLS");
        const auto sep_key = require_string_field(sep_spec, "id", "TemplateProcessing.SEP");
        return {resolve_key(cls_key, "cls"), resolve_key(sep_key, "sep")};
    }

    if (type == "BertProcessing") {
        auto resolve_field = [&](const char* field) {
            if (!pp.contains(field) || !pp.at(field).is_array() || pp.at(field).size() != 2 ||
                !pp.at(field)[0].is_string())
                throw std::invalid_argument(std::string("ERNIE BertProcessing invalid ") + field);
            const auto tok = pp.at(field)[0].get<std::string>();
            if (tok.empty())
                throw std::invalid_argument(std::string("ERNIE BertProcessing empty ") + field);
            const auto id = require_int32_range(pp.at(field)[1], field, 0, vocab_size - 1);
            return check_pair(tok, id, field);
        };
        return {resolve_field("cls"), resolve_field("sep")};
    }

    throw std::invalid_argument("ERNIE tokenizer requires TemplateProcessing or BertProcessing");
}

struct DuplicateKeyChecker : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    bool duplicate_found{false};
    std::string duplicate_key;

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
            duplicate_found = true;
            duplicate_key = val;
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
        return false;
    }
};

} // namespace

std::shared_ptr<const WordPieceTokenizer> WordPieceTokenizer::load(const char* json_data,
                                                                   std::size_t json_size,
                                                                   std::int32_t model_vocab_size) {
    if (json_data == nullptr || json_size == 0)
        throw std::invalid_argument("ERNIE tokenizer.json must be non-empty");
    if (model_vocab_size <= 0)
        throw std::invalid_argument("ERNIE model_vocab_size must be positive");

    DuplicateKeyChecker dup_checker;
    if (!nlohmann::json::sax_parse(json_data, json_data + json_size, &dup_checker)) {
        if (dup_checker.duplicate_found)
            throw std::invalid_argument("ERNIE tokenizer.json contains duplicate key: " +
                                        dup_checker.duplicate_key);
        throw std::invalid_argument("Failed to parse ERNIE tokenizer.json");
    }

    nlohmann::json root;
    try {
        root = nlohmann::json::parse(json_data, json_data + json_size);
    } catch (const std::exception& ex) {
        throw std::invalid_argument(std::string("Failed to parse ERNIE tokenizer.json: ") +
                                    ex.what());
    }
    if (!root.is_object())
        throw std::invalid_argument("ERNIE tokenizer.json must be a JSON object");
    if (root.contains("version") && !root.at("version").is_null()) {
        if (!root.at("version").is_string() || root.at("version").get<std::string>() != "1.0")
            throw std::invalid_argument("ERNIE tokenizer.json version must be 1.0");
    }

    auto tok = std::shared_ptr<WordPieceTokenizer>(new WordPieceTokenizer());
    tok->model_vocab_size_ = model_vocab_size;

    if (!root.contains("normalizer") || !root.at("normalizer").is_object())
        throw std::invalid_argument("ERNIE tokenizer requires BertNormalizer");
    const auto& norm = root.at("normalizer");
    if (require_string_field(norm, "type", "normalizer") != "BertNormalizer")
        throw std::invalid_argument("ERNIE tokenizer requires BertNormalizer");
    tok->norm_.clean_text = require_bool_field(norm, "clean_text", "normalizer");
    tok->norm_.handle_chinese_chars =
        require_bool_field(norm, "handle_chinese_chars", "normalizer");
    tok->norm_.lowercase = require_bool_field(norm, "lowercase", "normalizer");
    if (!norm.contains("strip_accents") || norm.at("strip_accents").is_null()) {
        tok->norm_.strip_accents = tok->norm_.lowercase;
    } else if (norm.at("strip_accents").is_boolean()) {
        tok->norm_.strip_accents = norm.at("strip_accents").get<bool>();
    } else {
        throw std::invalid_argument("ERNIE BertNormalizer strip_accents must be bool or null");
    }

    if (!root.contains("pre_tokenizer") || !root.at("pre_tokenizer").is_object() ||
        require_string_field(root.at("pre_tokenizer"), "type", "pre_tokenizer") !=
            "BertPreTokenizer")
        throw std::invalid_argument("ERNIE tokenizer requires BertPreTokenizer");

    if (!root.contains("model") || !root.at("model").is_object())
        throw std::invalid_argument("ERNIE tokenizer requires model object");
    const auto& model = root.at("model");
    if (require_string_field(model, "type", "model") != "WordPiece")
        throw std::invalid_argument("ERNIE tokenizer requires WordPiece model");
    const auto unk_token = require_string_field(model, "unk_token", "model");
    tok->continuing_prefix_ =
        require_string_field(model, "continuing_subword_prefix", "model", true);
    if (!model.contains("max_input_chars_per_word"))
        throw std::invalid_argument("ERNIE WordPiece requires max_input_chars_per_word");
    tok->max_input_chars_per_word_ = require_int32_range(
        model.at("max_input_chars_per_word"), "max_input_chars_per_word", 1, kMaxWordCharsLimit);

    if (!model.contains("vocab") || !model.at("vocab").is_object() || model.at("vocab").empty())
        throw std::invalid_argument("ERNIE WordPiece requires non-empty vocab object");
    const auto& vocab_obj = model.at("vocab");
    tok->token_to_id_.reserve(vocab_obj.size() + 16);
    std::unordered_set<std::int32_t> seen_ids;
    seen_ids.reserve(vocab_obj.size() + 16);
    for (const auto& [token, id_json] : vocab_obj.items()) {
        if (token.empty())
            throw std::invalid_argument("ERNIE WordPiece vocab cannot contain empty tokens");
        const auto id = require_int32_range(id_json, "vocab id", 0, model_vocab_size - 1);
        if (!seen_ids.insert(id).second)
            throw std::invalid_argument("ERNIE WordPiece vocab has duplicate token id");
        tok->token_to_id_.emplace(token, id);
    }

    auto all_tokens = tok->token_to_id_;
    auto next_added_id = static_cast<std::int64_t>(tok->token_to_id_.size());
    if (root.contains("added_tokens") && !root.at("added_tokens").is_null()) {
        if (!root.at("added_tokens").is_array())
            throw std::invalid_argument("ERNIE added_tokens must be an array");
        std::unordered_set<std::string> seen_added;
        for (const auto& entry : root.at("added_tokens")) {
            if (!entry.is_object())
                throw std::invalid_argument("ERNIE added_tokens entries must be objects");
            const auto content = require_string_field(entry, "content", "added_token");
            if (!seen_added.insert(content).second)
                throw std::invalid_argument("ERNIE added_tokens contains duplicate content");
            if (!entry.contains("id"))
                throw std::invalid_argument("ERNIE added_token requires id");
            const auto id =
                require_int32_range(entry.at("id"), "added_token.id", 0, model_vocab_size - 1);
            (void)require_bool_field(entry, "special", "added_token");
            const bool single_word = require_bool_field(entry, "single_word", "added_token");
            const bool lstrip = require_bool_field(entry, "lstrip", "added_token");
            const bool rstrip = require_bool_field(entry, "rstrip", "added_token");
            const bool normalized = require_bool_field(entry, "normalized", "added_token");
            if (single_word || lstrip || rstrip || normalized)
                throw std::invalid_argument("ERNIE added_token uses unsupported "
                                            "single_word/lstrip/rstrip/normalized flags");
            const auto existing = tok->token_to_id_.find(content);
            if (existing != tok->token_to_id_.end()) {
                if (existing->second != id)
                    throw std::invalid_argument("ERNIE added_token id disagrees with vocab");
            } else {
                if (id != next_added_id || !seen_ids.insert(id).second)
                    throw std::invalid_argument(
                        "ERNIE added_token id must continue sequentially from base vocab size");
                all_tokens.emplace(content, id);
                ++next_added_id;
            }
            tok->raw_added_tokens_.push_back({content, id});
        }
    }

    const auto unk_it = tok->token_to_id_.find(unk_token);
    if (unk_it == tok->token_to_id_.end())
        throw std::invalid_argument("ERNIE WordPiece unk_token is missing from vocab");
    tok->unk_id_ = unk_it->second;

    const auto [cls_id, sep_id] = parse_post_processor(root, all_tokens, model_vocab_size);
    tok->cls_id_ = cls_id;
    tok->sep_id_ = sep_id;
    return tok;
}

void WordPieceTokenizer::tokenize_word(std::string_view word, std::size_t max_body_tokens,
                                       std::vector<std::int32_t>& out) const {
    if (word.empty())
        return;

    const std::size_t budget = max_body_tokens - out.size();
    if (budget == 0)
        throw std::invalid_argument("ERNIE input exceeds engine max_sequence_length");

    std::size_t char_count = 0;
    std::size_t cursor = 0;
    while (cursor < word.size()) {
        next_codepoint(word, cursor);
        ++char_count;
        if (char_count > static_cast<std::size_t>(max_input_chars_per_word_)) {
            out.push_back(unk_id_);
            return;
        }
    }

    std::vector<std::int32_t> sub_ids;
    sub_ids.reserve(char_count);
    std::string candidate;
    std::size_t start = 0;
    while (start < word.size()) {
        std::size_t end = word.size();
        bool matched = false;
        while (end > start) {
            candidate.clear();
            if (start > 0)
                candidate.append(continuing_prefix_);
            candidate.append(word.substr(start, end - start));
            const auto it = token_to_id_.find(candidate);
            if (it != token_to_id_.end()) {
                sub_ids.push_back(it->second);
                start = end;
                matched = true;
                break;
            }
            end = shrink_utf8(word, start, end);
        }
        if (!matched) {
            out.push_back(unk_id_);
            return;
        }
    }

    if (sub_ids.size() > budget)
        throw std::invalid_argument("ERNIE input exceeds engine max_sequence_length");
    out.insert(out.end(), sub_ids.begin(), sub_ids.end());
}

void WordPieceTokenizer::encode_segment(std::string_view segment, std::size_t max_body_tokens,
                                        std::vector<std::int32_t>& out) const {
    if (segment.empty())
        return;
    const auto& nfd = nfd_normalizer();
    std::string current;
    std::size_t current_chars = 0;
    bool current_overflow = false;
    std::string piece;
    std::vector<char32_t> decomposed;

    auto flush_word = [&]() {
        if (current_overflow) {
            if (out.size() >= max_body_tokens)
                throw std::invalid_argument("ERNIE input exceeds engine max_sequence_length");
            out.push_back(unk_id_);
            current.clear();
            current_chars = 0;
            current_overflow = false;
            return;
        }
        if (!current.empty()) {
            tokenize_word(current, max_body_tokens, out);
            current.clear();
            current_chars = 0;
        }
    };

    auto process_normalized = [&](std::string_view normalized) {
        std::size_t pos = 0;
        while (pos < normalized.size()) {
            const std::size_t start = pos;
            const char32_t cp = next_codepoint(normalized, pos);
            if (is_whitespace(cp)) {
                flush_word();
                continue;
            }
            if (is_punctuation(cp)) {
                flush_word();
                tokenize_word(normalized.substr(start, pos - start), max_body_tokens, out);
                continue;
            }
            if (!current_overflow) {
                ++current_chars;
                if (current_chars > static_cast<std::size_t>(max_input_chars_per_word_)) {
                    current_overflow = true;
                    current.clear();
                } else {
                    current.append(normalized.data() + start, pos - start);
                }
            }
        }
    };

    std::size_t cursor = 0;
    while (cursor < segment.size()) {
        const char32_t cp = next_codepoint(segment, cursor);
        if (norm_.clean_text) {
            if (cp == 0 || cp == 0xFFFD || is_control(cp))
                continue;
            if (is_whitespace(cp)) {
                flush_word();
                continue;
            }
        }
        if (norm_.handle_chinese_chars && is_cjk(cp)) {
            flush_word();
            piece.clear();
            if (norm_.strip_accents) {
                decomposed.clear();
                append_nfd_codepoints(cp, nfd, decomposed);
                for (const char32_t dcp : decomposed) {
                    if (u_charType(static_cast<UChar32>(dcp)) != U_NON_SPACING_MARK)
                        append_utf8(piece, dcp);
                }
            } else {
                append_utf8(piece, cp);
            }
            process_normalized(piece);
            flush_word();
            continue;
        }

        piece.clear();
        if (cp < 0x80) {
            const char32_t normalized =
                norm_.lowercase && cp >= 'A' && cp <= 'Z' ? cp + ('a' - 'A') : cp;
            piece.push_back(static_cast<char>(normalized));
        } else if (norm_.lowercase) {
            append_lowercased_utf8(cp, norm_.strip_accents, nfd, piece);
        } else if (norm_.strip_accents) {
            decomposed.clear();
            append_nfd_codepoints(cp, nfd, decomposed);
            for (const char32_t dcp : decomposed) {
                if (u_charType(static_cast<UChar32>(dcp)) != U_NON_SPACING_MARK)
                    append_utf8(piece, dcp);
            }
        } else {
            append_utf8(piece, cp);
        }
        process_normalized(piece);
    }
    flush_word();
}

std::vector<std::int32_t> WordPieceTokenizer::encode(std::string_view text,
                                                     std::size_t max_tokens) const {
    if (max_tokens < 2)
        throw std::invalid_argument("ERNIE max_tokens must be at least 2");
    validate_utf8(text);

    const std::size_t max_body_tokens = max_tokens - 1;
    std::vector<std::int32_t> ids;
    ids.reserve(std::min<std::size_t>(max_tokens, text.size() + 2));
    ids.push_back(cls_id_);

    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t next = std::string_view::npos;
        std::int32_t special_id = -1;
        std::size_t special_size = 0;
        for (const auto& token : raw_added_tokens_) {
            const auto pos = text.find(token.content, start);
            if (pos < next || (pos == next && token.content.size() > special_size)) {
                next = pos;
                special_id = token.id;
                special_size = token.content.size();
            }
        }
        const std::size_t segment_len =
            next == std::string_view::npos ? text.size() - start : next - start;
        encode_segment(text.substr(start, segment_len), max_body_tokens, ids);
        if (next == std::string_view::npos)
            break;
        if (ids.size() >= max_body_tokens)
            throw std::invalid_argument("ERNIE input exceeds engine max_sequence_length");
        ids.push_back(special_id);
        start = next + special_size;
    }

    ids.push_back(sep_id_);
    return ids;
}

} // namespace trtmc::ernie

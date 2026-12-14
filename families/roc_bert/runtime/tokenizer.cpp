/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roc_bert/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf16.h>
#include <unicode/uvernum.h>
#include <unordered_set>
#include <utility>
#include <vector>

static_assert(U_ICU_VERSION_MAJOR_NUM >= 72,
              "RoCBert tokenizer requires ICU >= 72 (Unicode >= 15.0)");

namespace trtmc::roc_bert {
namespace {

constexpr char32_t kUnicodeMax = 0x10FFFF;
constexpr std::size_t kMaxInputBytes = 16 * 1024 * 1024;
constexpr std::size_t kMaxSpecialTokenBytes = 64;

struct ByteTrie {
    struct Node {
        std::array<int, 256> next;
        bool terminal{false};
        Node() { next.fill(-1); }
    };
    std::vector<Node> nodes{Node{}};

    void insert(std::string_view word) {
        int cur = 0;
        for (const char ch : word) {
            const auto b = static_cast<unsigned char>(ch);
            if (nodes[static_cast<std::size_t>(cur)].next[b] < 0) {
                nodes[static_cast<std::size_t>(cur)].next[b] = static_cast<int>(nodes.size());
                nodes.emplace_back();
            }
            cur = nodes[static_cast<std::size_t>(cur)].next[b];
        }
        nodes[static_cast<std::size_t>(cur)].terminal = true;
    }
};

struct UnicodeRange {
    char32_t lo;
    char32_t hi;
};

// Exact CJK ranges from transformers RoCBertBasicTokenizer._is_chinese_char.
constexpr std::array<UnicodeRange, 8> kCjkRanges{{
    {0x3400, 0x4DBF},
    {0x4E00, 0x9FFF},
    {0xF900, 0xFAFF},
    {0x20000, 0x2A6DF},
    {0x2A700, 0x2B73F},
    {0x2B740, 0x2B81F},
    {0x2B820, 0x2CEAF},
    {0x2F800, 0x2FA1F},
}};

bool is_cjk(char32_t cp) {
    const auto it =
        std::lower_bound(kCjkRanges.begin(), kCjkRanges.end(), cp,
                         [](const UnicodeRange& r, char32_t val) { return r.hi < val; });
    return it != kCjkRanges.end() && it->lo <= cp;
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
        throw std::invalid_argument("RoCBert input text is not valid UTF-8");
    }
    if (continuation > text.size() - cursor)
        throw std::invalid_argument("RoCBert input text has truncated UTF-8 sequence");
    for (std::size_t i = 0; i < continuation; ++i) {
        const auto byte = static_cast<unsigned char>(text[cursor++]);
        if ((byte & 0xC0) != 0x80)
            throw std::invalid_argument("RoCBert input text has invalid UTF-8 continuation byte");
        value = (value << 6) | (byte & 0x3F);
    }
    if (value < minimum || value > kUnicodeMax || (value >= 0xD800 && value <= 0xDFFF))
        throw std::invalid_argument("RoCBert input text has invalid Unicode scalar");
    return value;
}

void validate_utf8(std::string_view text) {
    std::size_t cursor = 0;
    while (cursor < text.size())
        (void)next_codepoint(text, cursor);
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

std::size_t shrink_utf8(std::string_view word, std::size_t start, std::size_t end) {
    if (end <= start)
        return start;
    std::size_t pos = end - 1;
    while (pos > start && (static_cast<unsigned char>(word[pos]) & 0xC0) == 0x80)
        --pos;
    return pos;
}

// Match Python 3.12 (Unicode 15.0.0) assignment used by the Transformers 5.2.0 reference:
// code points assigned after Unicode 15.0 (such as U+2FFC, added in Unicode 15.1) are Cn there.
bool is_unassigned_in_unicode_15_0(char32_t cp) {
    UVersionInfo age{};
    u_charAge(static_cast<UChar32>(cp), age);
    return age[0] > 15 || (age[0] == 15 && age[1] > 0);
}

// Match transformers.tokenization_python._is_control: category starts with 'C', except \t, \n, \r.
bool is_bert_control(char32_t cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r')
        return false;
    if (is_unassigned_in_unicode_15_0(cp))
        return true;
    const auto cat = u_charType(static_cast<UChar32>(cp));
    return cat == U_CONTROL_CHAR || cat == U_FORMAT_CHAR || cat == U_SURROGATE ||
           cat == U_PRIVATE_USE_CHAR || cat == U_UNASSIGNED;
}

// Match transformers.tokenization_python._is_whitespace: ' ', \t, \n, \r, or category Zs.
bool is_bert_whitespace(char32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r')
        return true;
    if (is_unassigned_in_unicode_15_0(cp))
        return false;
    return u_charType(static_cast<UChar32>(cp)) == U_SPACE_SEPARATOR;
}

// Match Python str.split() whitespace (Unicode White_Space + ASCII 0x1C..0x1F + 0x85).
bool is_python_split_whitespace(char32_t cp) {
    if ((cp >= 0x1C && cp <= 0x1F) || cp == 0x85)
        return true;
    if (is_unassigned_in_unicode_15_0(cp))
        return false;
    return u_isUWhiteSpace(static_cast<UChar32>(cp)) != 0;
}

// Match transformers.tokenization_python._is_punctuation.
bool is_bert_punctuation(char32_t cp) {
    if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
        (cp >= 123 && cp <= 126))
        return true;
    if (is_unassigned_in_unicode_15_0(cp))
        return false;
    return (U_GET_GC_MASK(static_cast<UChar32>(cp)) & U_GC_P_MASK) != 0;
}

std::string nfc_utf8(std::string_view input);
std::string lowercase_utf8(std::string_view input);
std::string strip_accents_utf8(std::string_view input);

// Count guaranteed pieces contributed by one complete NFC normalization unit (`unit`, bounded by
// NFC starter boundaries on both sides) after NFC + configured lowercasing/accent stripping.
std::pair<std::size_t, bool> unit_nfc_piece_counts(std::string_view unit, bool do_lower_case,
                                                   bool strip_accents) {
    if (unit.empty())
        return {0, false};
    if (unit.size() == 1 && static_cast<unsigned char>(unit[0]) < 0x80) {
        const auto cp = static_cast<char32_t>(static_cast<unsigned char>(unit[0]));
        if (is_bert_punctuation(cp))
            return {1, false};
        if (!is_python_split_whitespace(cp))
            return {0, true};
        return {0, false};
    }
    std::string norm = nfc_utf8(unit);
    if (do_lower_case)
        norm = lowercase_utf8(norm);
    if (strip_accents)
        norm = strip_accents_utf8(norm);
    std::size_t cur = 0;
    std::size_t punc_count = 0;
    bool has_word = false;
    while (cur < norm.size()) {
        const char32_t ncp = next_codepoint(norm, cur);
        if (is_bert_punctuation(ncp)) {
            ++punc_count;
        } else if (u_getCombiningClass(static_cast<UChar32>(ncp)) == 0 &&
                   (U_GET_GC_MASK(static_cast<UChar32>(ncp)) & U_GC_M_MASK) == 0 &&
                   !is_python_split_whitespace(ncp)) {
            has_word = true;
        }
    }
    return {punc_count, has_word};
}

template <typename Callback>
void for_each_python_whitespace_token(std::string_view text, Callback&& cb) {
    std::size_t cursor = 0;
    std::size_t token_start = std::string_view::npos;
    while (cursor < text.size()) {
        const std::size_t byte_pos = cursor;
        const char32_t cp = next_codepoint(text, cursor);
        if (is_python_split_whitespace(cp)) {
            if (token_start != std::string_view::npos) {
                cb(text.substr(token_start, byte_pos - token_start));
                token_start = std::string_view::npos;
            }
        } else if (token_start == std::string_view::npos) {
            token_start = byte_pos;
        }
    }
    if (token_start != std::string_view::npos)
        cb(text.substr(token_start));
}

const icu::Normalizer2& nfc_normalizer() {
    UErrorCode status = U_ZERO_ERROR;
    const auto* inst = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status) || inst == nullptr)
        throw std::runtime_error("ICU failed to initialize NFC normalizer");
    return *inst;
}

const icu::Normalizer2& nfd_normalizer() {
    UErrorCode status = U_ZERO_ERROR;
    const auto* inst = icu::Normalizer2::getNFDInstance(status);
    if (U_FAILURE(status) || inst == nullptr)
        throw std::runtime_error("ICU failed to initialize NFD normalizer");
    return *inst;
}

std::string nfc_utf8(std::string_view input) {
    const auto src = icu::UnicodeString::fromUTF8(icu::StringPiece(input.data(), input.size()));
    UErrorCode status = U_ZERO_ERROR;
    const auto dst = nfc_normalizer().normalize(src, status);
    if (U_FAILURE(status))
        throw std::runtime_error("ICU NFC normalization failed");
    std::string out;
    dst.toUTF8String(out);
    return out;
}

std::string lowercase_utf8(std::string_view input) {
    auto ustr = icu::UnicodeString::fromUTF8(icu::StringPiece(input.data(), input.size()));
    ustr.toLower(icu::Locale::getRoot());
    std::string out;
    ustr.toUTF8String(out);
    return out;
}

// Query ICU runtime general category while preserving Unicode 15.0 `Mn` classification for
// U+1171E (Ahom Consonant Sign Medial Ra, reclassified from `Mn` to `Mc` in Unicode 16.0 / ICU 76).
bool is_unicode_15_mn(UChar32 cp) noexcept {
    return u_charType(cp) == U_NON_SPACING_MARK || cp == 0x1171E;
}

std::string strip_accents_utf8(std::string_view input) {
    const auto src = icu::UnicodeString::fromUTF8(icu::StringPiece(input.data(), input.size()));
    UErrorCode status = U_ZERO_ERROR;
    const auto decomposed = nfd_normalizer().normalize(src, status);
    if (U_FAILURE(status))
        throw std::runtime_error("ICU NFD normalization failed");
    std::string out;
    out.reserve(input.size());
    const std::int32_t len = decomposed.length();
    for (std::int32_t i = 0; i < len;) {
        const UChar32 cp = decomposed.char32At(i);
        i += U16_LENGTH(cp);
        if (!is_unicode_15_mn(cp))
            append_utf8(out, static_cast<char32_t>(cp));
    }
    return out;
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

std::int32_t require_int32(const nlohmann::json& val, const char* label, std::int64_t minimum,
                           std::int64_t maximum) {
    if (!val.is_number_integer())
        throw std::invalid_argument(std::string("RoCBert tokenizer requires integer ") + label);
    if (val.is_number_unsigned()) {
        const auto u = val.get<std::uint64_t>();
        if (minimum > 0 && u < static_cast<std::uint64_t>(minimum))
            throw std::invalid_argument(std::string("RoCBert tokenizer out-of-range ") + label);
        if (maximum < 0 || u > static_cast<std::uint64_t>(maximum))
            throw std::invalid_argument(std::string("RoCBert tokenizer out-of-range ") + label);
        return static_cast<std::int32_t>(u);
    }
    const auto s = val.get<std::int64_t>();
    if (s < minimum || s > maximum)
        throw std::invalid_argument(std::string("RoCBert tokenizer out-of-range ") + label);
    return static_cast<std::int32_t>(s);
}

std::int32_t require_int32_field(const nlohmann::json& obj, const char* key, std::int64_t minimum,
                                 std::int64_t maximum) {
    if (!obj.contains(key))
        throw std::invalid_argument(std::string("RoCBert tokenizer missing field ") + key);
    return require_int32(obj.at(key), key, minimum, maximum);
}

bool require_bool_field(const nlohmann::json& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_boolean())
        throw std::invalid_argument(std::string("RoCBert tokenizer requires boolean ") + key);
    return obj.at(key).get<bool>();
}

void parse_id_table(const nlohmann::json& root, const char* key, std::int32_t limit,
                    std::unordered_map<std::string, std::int32_t>& dest) {
    if (!root.contains(key) || !root.at(key).is_object() || root.at(key).empty())
        throw std::invalid_argument(std::string("RoCBert tokenizer requires non-empty object ") +
                                    key);
    const auto& obj = root.at(key);
    dest.reserve(obj.size());
    for (const auto& [token, val] : obj.items()) {
        validate_utf8(token);
        const auto id = require_int32(val, key, 0, limit - 1);
        dest.emplace(token, id);
    }
}

} // namespace

std::shared_ptr<const RoCBertTokenizer>
RoCBertTokenizer::load(const char* json_data, std::size_t json_size,
                       std::int32_t expected_vocab_size, std::int32_t expected_shape_vocab_size,
                       std::int32_t expected_pronunciation_vocab_size) {
    if (json_data == nullptr || json_size == 0)
        throw std::invalid_argument("RoCBert tokenizer.json must be non-empty");
    if (std::memchr(json_data, '\0', json_size) != nullptr)
        throw std::invalid_argument("RoCBert tokenizer.json contains raw NUL byte");
    if (expected_vocab_size < 5 || expected_shape_vocab_size < 1 ||
        expected_pronunciation_vocab_size < 1)
        throw std::invalid_argument("RoCBert expected vocabulary sizes are invalid");

    DuplicateKeyChecker dup_checker;
    if (!nlohmann::json::sax_parse(json_data, json_data + json_size, &dup_checker)) {
        if (dup_checker.duplicate_found)
            throw std::invalid_argument("RoCBert tokenizer.json contains duplicate key: " +
                                        dup_checker.duplicate_key);
        throw std::invalid_argument("Failed to parse RoCBert tokenizer.json");
    }

    const auto root = nlohmann::json::parse(json_data, json_data + json_size);
    if (!root.is_object())
        throw std::invalid_argument("RoCBert tokenizer.json must be a JSON object");
    if (require_int32_field(root, "version", 1, 1) != 1)
        throw std::invalid_argument("RoCBert tokenizer.json version must be 1");

    auto tok = std::shared_ptr<RoCBertTokenizer>(new RoCBertTokenizer());
    tok->vocab_size_ = expected_vocab_size;
    tok->shape_vocab_size_ =
        require_int32_field(root, "shape_vocab_size", 1, std::numeric_limits<std::int32_t>::max());
    tok->pronunciation_vocab_size_ = require_int32_field(root, "pronunciation_vocab_size", 1,
                                                         std::numeric_limits<std::int32_t>::max());
    if (tok->shape_vocab_size_ != expected_shape_vocab_size ||
        tok->pronunciation_vocab_size_ != expected_pronunciation_vocab_size)
        throw std::invalid_argument(
            "RoCBert tokenizer.json vocab sizes disagree with runtime.json");

    if (!root.contains("vocab") || !root.at("vocab").is_array())
        throw std::invalid_argument("RoCBert tokenizer.json requires vocab array");
    const auto& vocab_arr = root.at("vocab");
    if (vocab_arr.size() != static_cast<std::size_t>(expected_vocab_size))
        throw std::invalid_argument(
            "RoCBert tokenizer.json vocab length disagrees with vocab_size");

    tok->vocab_.reserve(vocab_arr.size());
    std::vector<std::string> id_to_token(vocab_arr.size());
    for (std::size_t idx = 0; idx < vocab_arr.size(); ++idx) {
        if (!vocab_arr[idx].is_string())
            throw std::invalid_argument("RoCBert vocab entries must be strings");
        const auto entry = vocab_arr[idx].get<std::string>();
        if (entry.empty())
            throw std::invalid_argument("RoCBert vocab cannot contain empty string");
        validate_utf8(entry);
        if (!tok->vocab_.emplace(entry, static_cast<std::int32_t>(idx)).second)
            throw std::invalid_argument("RoCBert vocab contains duplicate token: " + entry);
        id_to_token[idx] = entry;
    }

    parse_id_table(root, "word_shape", tok->shape_vocab_size_, tok->word_shape_);
    parse_id_table(root, "word_pronunciation", tok->pronunciation_vocab_size_,
                   tok->word_pronunciation_);

    tok->do_basic_tokenize_ = require_bool_field(root, "do_basic_tokenize");
    tok->do_lower_case_ = require_bool_field(root, "do_lower_case");
    tok->tokenize_chinese_chars_ = require_bool_field(root, "tokenize_chinese_chars");
    if (!root.contains("strip_accents") || root.at("strip_accents").is_null()) {
        tok->strip_accents_ = tok->do_lower_case_;
    } else if (root.at("strip_accents").is_boolean()) {
        tok->strip_accents_ = root.at("strip_accents").get<bool>();
    } else {
        throw std::invalid_argument("RoCBert strip_accents must be boolean or null");
    }

    tok->pad_token_id_ = require_int32_field(root, "pad_token_id", 0, expected_vocab_size - 1);
    tok->unk_token_id_ = require_int32_field(root, "unk_token_id", 0, expected_vocab_size - 1);
    tok->cls_token_id_ = require_int32_field(root, "cls_token_id", 0, expected_vocab_size - 1);
    tok->sep_token_id_ = require_int32_field(root, "sep_token_id", 0, expected_vocab_size - 1);
    tok->mask_token_id_ = require_int32_field(root, "mask_token_id", 0, expected_vocab_size - 1);
    const std::unordered_set<std::int32_t> distinct_roles{tok->pad_token_id_, tok->unk_token_id_,
                                                          tok->cls_token_id_, tok->sep_token_id_,
                                                          tok->mask_token_id_};
    if (distinct_roles.size() != 5)
        throw std::invalid_argument("RoCBert special role IDs must be pairwise distinct");

    tok->shape_unk_id_ =
        require_int32_field(root, "shape_unk_id", 0, expected_shape_vocab_size - 1);
    tok->pronunciation_unk_id_ =
        require_int32_field(root, "pronunciation_unk_id", 0, expected_pronunciation_vocab_size - 1);

    const auto shape_unk_it = tok->word_shape_.find("[UNK]");
    const auto pron_unk_it = tok->word_pronunciation_.find("[UNK]");
    const auto vocab_unk_it = tok->vocab_.find("[UNK]");
    if (vocab_unk_it == tok->vocab_.end() || vocab_unk_it->second != tok->unk_token_id_ ||
        shape_unk_it == tok->word_shape_.end() || shape_unk_it->second != tok->shape_unk_id_ ||
        pron_unk_it == tok->word_pronunciation_.end() ||
        pron_unk_it->second != tok->pronunciation_unk_id_) {
        throw std::invalid_argument("RoCBert [UNK] ids disagree with lookup tables");
    }

    const std::vector<std::string> expected_specials{
        id_to_token[static_cast<std::size_t>(tok->unk_token_id_)],
        id_to_token[static_cast<std::size_t>(tok->sep_token_id_)],
        id_to_token[static_cast<std::size_t>(tok->pad_token_id_)],
        id_to_token[static_cast<std::size_t>(tok->cls_token_id_)],
        id_to_token[static_cast<std::size_t>(tok->mask_token_id_)],
    };
    if (!root.contains("special_tokens") || !root.at("special_tokens").is_array())
        throw std::invalid_argument("RoCBert tokenizer.json requires special_tokens array");
    for (const auto& item : root.at("special_tokens")) {
        if (!item.is_string() || item.get<std::string>().empty())
            throw std::invalid_argument("RoCBert special_tokens entries must be non-empty strings");
        const auto s = item.get<std::string>();
        if (s.size() > kMaxSpecialTokenBytes)
            throw std::invalid_argument("RoCBert special token exceeds 64-byte limit");
        tok->special_tokens_.push_back(s);
    }
    if (tok->special_tokens_ != expected_specials) {
        throw std::invalid_argument(
            "RoCBert special_tokens must match [unk, sep, pad, cls, mask] role tokens");
    }

    if (!root.contains("never_split") || !root.at("never_split").is_array())
        throw std::invalid_argument("RoCBert tokenizer.json requires never_split array");
    for (const auto& item : root.at("never_split")) {
        if (!item.is_string() || item.get<std::string>().empty())
            throw std::invalid_argument("RoCBert never_split entries must be non-empty strings");
        const auto s = item.get<std::string>();
        validate_utf8(s);
        tok->basic_never_split_.insert(s);
    }
    tok->all_never_split_ = tok->basic_never_split_;
    tok->all_never_split_.insert(tok->special_tokens_.begin(), tok->special_tokens_.end());
    const auto& load_nfc = nfc_normalizer();
    for (const auto& raw_prot : tok->all_never_split_) {
        for (const auto& form : {raw_prot, nfc_utf8(raw_prot)}) {
            std::size_t pcur = 0;
            std::size_t pcount = 0;
            while (pcur < form.size()) {
                const char32_t pcp = next_codepoint(form, pcur);
                if (is_bert_punctuation(pcp))
                    ++pcount;
            }
            tok->max_protected_punc_count_ = std::max(tok->max_protected_punc_count_, pcount);
        }
        // Also count punctuation produced by `unit_nfc_piece_counts` (NFC + lowercasing + accent
        // stripping per NFC unit) so protected tokens like `≠≠≠a` (where `≠` strips to `=`) raise
        // `max_protected_punc_count_` to match the streaming lower-bound counter.
        std::size_t ucur = 0;
        std::size_t unit_pcount = 0;
        std::string unit_buf;
        while (ucur < raw_prot.size()) {
            const char32_t ucp = next_codepoint(raw_prot, ucur);
            if (ucp == 0 || ucp == 0xFFFD || is_bert_control(ucp))
                continue;
            if (!unit_buf.empty() && load_nfc.hasBoundaryBefore(static_cast<UChar32>(ucp)) != 0) {
                unit_pcount +=
                    unit_nfc_piece_counts(unit_buf, tok->do_lower_case_, tok->strip_accents_).first;
                unit_buf.clear();
            }
            append_utf8(unit_buf, ucp);
        }
        if (!unit_buf.empty()) {
            unit_pcount +=
                unit_nfc_piece_counts(unit_buf, tok->do_lower_case_, tok->strip_accents_).first;
        }
        tok->max_protected_punc_count_ = std::max(tok->max_protected_punc_count_, unit_pcount);
    }
    return tok;
}

void RoCBertTokenizer::append_token(std::string_view token, std::size_t max_body_tokens,
                                    EncodedTriplet& out, std::size_t* processed_pieces) const {
    if (processed_pieces != nullptr)
        ++(*processed_pieces);
    if (out.input_ids.size() - 1 >= max_body_tokens)
        throw std::invalid_argument("RoCBert input exceeds engine max_sequence_length");
    const std::string key(token);
    const auto v_it = vocab_.find(key);
    const auto s_it = word_shape_.find(key);
    const auto p_it = word_pronunciation_.find(key);
    out.input_ids.push_back(v_it != vocab_.end() ? v_it->second : unk_token_id_);
    out.input_shape_ids.push_back(s_it != word_shape_.end() ? s_it->second : shape_unk_id_);
    out.input_pronunciation_ids.push_back(
        p_it != word_pronunciation_.end() ? p_it->second : pronunciation_unk_id_);
    out.attention_mask.push_back(1);
}

void RoCBertTokenizer::emit_basic_piece(std::string_view piece, std::size_t max_body_tokens,
                                        EncodedTriplet& out, std::size_t* processed_pieces) const {
    for_each_python_whitespace_token(piece, [&](std::string_view basic_tok) {
        if (basic_never_split_.find(std::string(basic_tok)) != basic_never_split_.end()) {
            append_token(basic_tok, max_body_tokens, out, processed_pieces);
        } else {
            wordpiece_tokenize(basic_tok, max_body_tokens, out, processed_pieces);
        }
    });
}

void RoCBertTokenizer::wordpiece_tokenize(std::string_view word, std::size_t max_body_tokens,
                                          EncodedTriplet& out,
                                          std::size_t* processed_pieces) const {
    if (word.empty())
        return;
    if (out.input_ids.size() - 1 >= max_body_tokens) {
        if (processed_pieces != nullptr)
            ++(*processed_pieces);
        throw std::invalid_argument("RoCBert input exceeds engine max_sequence_length");
    }

    std::size_t char_count = 0;
    std::size_t cursor = 0;
    while (cursor < word.size()) {
        (void)next_codepoint(word, cursor);
        ++char_count;
        if (char_count > static_cast<std::size_t>(max_input_chars_per_word_)) {
            append_token("[UNK]", max_body_tokens, out, processed_pieces);
            return;
        }
    }

    std::vector<std::string> sub_tokens;
    sub_tokens.reserve(char_count);
    std::string candidate;
    std::size_t start = 0;
    while (start < word.size()) {
        std::size_t end = word.size();
        bool matched = false;
        while (end > start) {
            candidate.clear();
            if (start > 0)
                candidate.append("##");
            candidate.append(word.substr(start, end - start));
            if (vocab_.find(candidate) != vocab_.end()) {
                sub_tokens.push_back(candidate);
                start = end;
                matched = true;
                break;
            }
            end = shrink_utf8(word, start, end);
        }
        if (!matched) {
            append_token("[UNK]", max_body_tokens, out, processed_pieces);
            return;
        }
    }

    for (const auto& sub : sub_tokens)
        append_token(sub, max_body_tokens, out, processed_pieces);
}

void RoCBertTokenizer::basic_tokenize_token(
    const std::string& raw_word, const std::unordered_set<std::string>& active_never_split,
    std::size_t max_body_tokens, EncodedTriplet& out, std::size_t* processed_pieces) const {
    if (raw_word.empty())
        return;

    const std::string normalized_word = nfc_utf8(raw_word);
    for_each_python_whitespace_token(normalized_word, [&](std::string_view raw_tok) {
        std::string token(raw_tok);
        const bool protected_tok = active_never_split.find(token) != active_never_split.end();
        if (!protected_tok) {
            if (do_lower_case_) {
                token = lowercase_utf8(token);
                if (strip_accents_)
                    token = strip_accents_utf8(token);
            } else if (strip_accents_) {
                token = strip_accents_utf8(token);
            }
        }

        if (active_never_split.find(token) != active_never_split.end()) {
            emit_basic_piece(token, max_body_tokens, out, processed_pieces);
            return;
        }

        // Stream punctuation-delimited pieces incrementally so token budget is checked per piece.
        const std::string_view view(token);
        std::size_t cursor = 0;
        std::size_t run_start = std::string_view::npos;
        while (cursor < view.size()) {
            const std::size_t cp_start = cursor;
            const char32_t cp = next_codepoint(view, cursor);
            if (is_bert_punctuation(cp)) {
                if (run_start != std::string_view::npos) {
                    emit_basic_piece(view.substr(run_start, cp_start - run_start), max_body_tokens,
                                     out, processed_pieces);
                    run_start = std::string_view::npos;
                }
                emit_basic_piece(view.substr(cp_start, cursor - cp_start), max_body_tokens, out,
                                 processed_pieces);
            } else if (run_start == std::string_view::npos) {
                run_start = cp_start;
            }
        }
        if (run_start != std::string_view::npos)
            emit_basic_piece(view.substr(run_start), max_body_tokens, out, processed_pieces);
    });
}

void RoCBertTokenizer::encode_segment(std::string_view segment, std::size_t max_body_tokens,
                                      EncodedTriplet& out, std::size_t* processed_pieces) const {
    if (segment.empty())
        return;

    if (!do_basic_tokenize_) {
        for_each_python_whitespace_token(segment, [&](std::string_view word) {
            wordpiece_tokenize(word, max_body_tokens, out, processed_pieces);
        });
        return;
    }

    UErrorCode seg_nfc_status = U_ZERO_ERROR;
    const icu::Normalizer2* seg_nfc = icu::Normalizer2::getNFCInstance(seg_nfc_status);
    if (U_FAILURE(seg_nfc_status) || seg_nfc == nullptr)
        throw std::runtime_error("ICU getNFCInstance failed");

    // Stream _clean_text + _tokenize_chinese_chars flushing ONLY on exact upstream whitespace and
    // assigned-CJK boundaries so every non-whitespace/non-CJK word (`ba..Σ`, `ΟΣ..Σ`, `BA.`,
    // `\u037e\u037e`, `=\u0338`) reaches `basic_tokenize_token` intact; bound work on pathological
    // unspaced punctuation runs by counting ONLY punctuation guaranteed to survive NFC unchanged
    // (`NFC_QC == YES` and followed by an NFC starter boundary).
    std::string current;
    std::string nfc_unit;
    std::size_t word_punc_count = 0;
    bool word_has_non_punc = false;
    auto flush_unit = [&]() {
        if (nfc_unit.empty())
            return;
        const auto [p_inc, w_inc] = unit_nfc_piece_counts(nfc_unit, do_lower_case_, strip_accents_);
        nfc_unit.clear();
        if (w_inc)
            word_has_non_punc = true;
        if (p_inc > 0)
            word_punc_count += p_inc;
        if (p_inc > 0 || w_inc) {
            const std::size_t emitted = out.input_ids.size() - 1;
            const std::size_t min_word_pieces = word_punc_count + (word_has_non_punc ? 1u : 0u);
            if (emitted >= max_body_tokens || (word_punc_count > max_protected_punc_count_ &&
                                               emitted + min_word_pieces > max_body_tokens)) {
                if (processed_pieces != nullptr)
                    *processed_pieces +=
                        (emitted >= max_body_tokens) ? 1u : ((max_body_tokens - emitted) + 1u);
                throw std::invalid_argument("RoCBert input exceeds engine max_sequence_length");
            }
        }
    };
    auto flush_raw = [&]() {
        flush_unit();
        if (!current.empty()) {
            basic_tokenize_token(current, all_never_split_, max_body_tokens, out, processed_pieces);
            current.clear();
        }
        word_punc_count = 0;
        word_has_non_punc = false;
    };

    std::size_t cursor = 0;
    while (cursor < segment.size()) {
        const char32_t cp = next_codepoint(segment, cursor);
        if (cp == 0 || cp == 0xFFFD || is_bert_control(cp))
            continue;
        if (is_bert_whitespace(cp) || cp == 0x2028 || cp == 0x2029) {
            flush_raw();
            continue;
        }
        if (tokenize_chinese_chars_ && is_cjk(cp)) {
            flush_raw();
            std::string cjk;
            append_utf8(cjk, cp);
            basic_tokenize_token(cjk, all_never_split_, max_body_tokens, out, processed_pieces);
            continue;
        }
        if (!nfc_unit.empty() && seg_nfc->hasBoundaryBefore(static_cast<UChar32>(cp)) != 0)
            flush_unit();
        append_utf8(nfc_unit, cp);
        append_utf8(current, cp);
    }
    flush_raw();
}

EncodedTriplet RoCBertTokenizer::encode(std::string_view text, std::size_t max_tokens,
                                        std::size_t* processed_pieces,
                                        std::size_t* scanned_trie_bytes) const {
    if (processed_pieces != nullptr)
        *processed_pieces = 0;
    if (scanned_trie_bytes != nullptr)
        *scanned_trie_bytes = 0;
    if (max_tokens < 2)
        throw std::invalid_argument("RoCBert max_tokens must be at least 2");
    if (text.size() > kMaxInputBytes)
        throw std::invalid_argument("RoCBert input text exceeds 16 MiB byte limit");
    // Validate full UTF-8 structure upfront (bounded to <=16 MiB) so malformed trailing sequences
    // are always rejected; `scanned_codepoints` tracks post-validation Trie + segment scanning work
    // from byte 0 so token-budget aborts happen without scanning the remaining prompt.
    validate_utf8(text);

    const std::size_t max_body_tokens = max_tokens - 2;
    EncodedTriplet out;
    out.has_aux_ids = 1;
    const std::size_t reserve_n = std::min<std::size_t>(max_tokens, text.size() + 2);
    out.input_ids.reserve(reserve_n);
    out.input_shape_ids.reserve(reserve_n);
    out.input_pronunciation_ids.reserve(reserve_n);
    out.attention_mask.reserve(reserve_n);

    // [CLS] framing uses word_shape["[UNK]"] and word_pronunciation["[UNK]"].
    out.input_ids.push_back(cls_token_id_);
    out.input_shape_ids.push_back(shape_unk_id_);
    out.input_pronunciation_ids.push_back(pronunciation_unk_id_);
    out.attention_mask.push_back(1);

    // Exact O(n) Trie.split (matching transformers.tokenization_python.Trie.split):
    // active partial states bounded by kMaxSpecialTokenBytes (<= 64).
    ByteTrie trie;
    for (const auto& special : special_tokens_)
        trie.insert(special);

    struct ActiveState {
        std::size_t start;
        int node;
    };
    UErrorCode trie_nfc_status = U_ZERO_ERROR;
    const icu::Normalizer2* trie_nfc = icu::Normalizer2::getNFCInstance(trie_nfc_status);
    if (U_FAILURE(trie_nfc_status) || trie_nfc == nullptr)
        throw std::runtime_error("ICU getNFCInstance failed");

    std::vector<ActiveState> states;
    states.reserve(kMaxSpecialTokenBytes + 1);
    std::size_t seg_start = 0;
    std::size_t committed_pos = 0;
    std::string trie_nfc_unit;
    std::size_t seg_punc_count = 0;
    bool seg_has_non_punc = false;
    auto flush_trie_unit = [&]() {
        if (trie_nfc_unit.empty())
            return;
        const auto [p_inc, w_inc] =
            unit_nfc_piece_counts(trie_nfc_unit, do_lower_case_, strip_accents_);
        trie_nfc_unit.clear();
        if (w_inc)
            seg_has_non_punc = true;
        if (p_inc > 0)
            seg_punc_count += p_inc;
        if (p_inc > 0 || w_inc) {
            const std::size_t emitted = out.input_ids.size() - 1;
            const std::size_t min_pieces = seg_punc_count + (seg_has_non_punc ? 1u : 0u);
            if (emitted >= max_body_tokens || (seg_punc_count > max_protected_punc_count_ &&
                                               emitted + min_pieces > max_body_tokens)) {
                if (processed_pieces != nullptr)
                    *processed_pieces +=
                        (emitted >= max_body_tokens) ? 1u : ((max_body_tokens - emitted) + 1u);
                throw std::invalid_argument("RoCBert input exceeds engine max_sequence_length");
            }
        }
    };

    for (std::size_t current = 0; current <= text.size(); ++current) {
        if (scanned_trie_bytes != nullptr) {
            *scanned_trie_bytes =
                std::max(*scanned_trie_bytes, std::min<std::size_t>(current + 1, text.size()));
        }
        bool matched = false;
        for (std::size_t idx = 0; idx < states.size(); ++idx) {
            const auto st = states[idx];
            if (trie.nodes[static_cast<std::size_t>(st.node)].terminal) {
                std::size_t best_start = st.start;
                std::size_t best_end = current;
                for (std::size_t j = 0; j <= idx; ++j) {
                    const auto cand = states[j];
                    if (cand.node < 0)
                        continue;
                    // Earlier states (j < idx) were already advanced by text[current] in this
                    // iteration; idx itself has not been advanced yet.
                    std::size_t look = (j < idx) ? (current + 1) : current;
                    int lnode = cand.node;
                    std::size_t cand_end = 0;
                    if (trie.nodes[static_cast<std::size_t>(lnode)].terminal)
                        cand_end = look;
                    while (look < text.size()) {
                        const auto nb = static_cast<unsigned char>(text[look]);
                        const int nxt = trie.nodes[static_cast<std::size_t>(lnode)].next[nb];
                        if (nxt < 0)
                            break;
                        lnode = nxt;
                        ++look;
                        if (trie.nodes[static_cast<std::size_t>(lnode)].terminal)
                            cand_end = look;
                    }
                    if (cand_end > 0) {
                        best_start = cand.start;
                        best_end = cand_end;
                        break;
                    }
                }
                if (scanned_trie_bytes != nullptr)
                    *scanned_trie_bytes = std::max(*scanned_trie_bytes, best_end);
                encode_segment(text.substr(seg_start, best_start - seg_start), max_body_tokens, out,
                               processed_pieces);
                append_token(text.substr(best_start, best_end - best_start), max_body_tokens, out,
                             processed_pieces);
                seg_start = best_end;
                committed_pos = best_end;
                trie_nfc_unit.clear();
                seg_punc_count = 0;
                seg_has_non_punc = false;
                states.clear();
                current = best_end - 1;
                matched = true;
                break;
            }
            if (current < text.size()) {
                const auto b = static_cast<unsigned char>(text[current]);
                states[idx].node = trie.nodes[static_cast<std::size_t>(st.node)].next[b];
            } else {
                states[idx].node = -1;
            }
        }
        if (matched)
            continue;
        states.erase(std::remove_if(states.begin(), states.end(),
                                    [](const ActiveState& s) { return s.node < 0; }),
                     states.end());
        if (current < text.size()) {
            const auto b = static_cast<unsigned char>(text[current]);
            const int root_next = trie.nodes[0].next[b];
            if (root_next >= 0)
                states.push_back({current, root_next});
        }
        // Advance `committed_pos` over full UTF-8 codepoints strictly before the earliest active
        // Trie candidate (`states.front().start`), so even a long run of `[` (which starts fresh
        // Trie states that expire on the next `[`) enforces the token budget immediately.
        const std::size_t safe_limit = states.empty() ? text.size() : states.front().start;
        const std::size_t ready_limit = std::min<std::size_t>(current + 1, safe_limit);
        while (committed_pos < ready_limit) {
            if ((static_cast<unsigned char>(text[committed_pos]) & 0xC0u) == 0x80u) {
                ++committed_pos;
                continue;
            }
            std::size_t next_cp_end = committed_pos + 1;
            while (next_cp_end < text.size() &&
                   (static_cast<unsigned char>(text[next_cp_end]) & 0xC0u) == 0x80u) {
                ++next_cp_end;
            }
            if (next_cp_end > ready_limit)
                break;
            std::size_t tmp_cur = committed_pos;
            const char32_t cp = next_codepoint(text, tmp_cur);
            committed_pos = next_cp_end;
            if (do_basic_tokenize_ && (cp == 0 || cp == 0xFFFD || is_bert_control(cp)))
                continue;
            const bool is_ws = do_basic_tokenize_
                                   ? (is_bert_whitespace(cp) || cp == 0x2028 || cp == 0x2029)
                                   : is_python_split_whitespace(cp);
            const bool is_assigned_cjk =
                do_basic_tokenize_ && tokenize_chinese_chars_ && is_cjk(cp);
            if (is_ws || is_assigned_cjk) {
                trie_nfc_unit.clear();
                encode_segment(text.substr(seg_start, committed_pos - seg_start), max_body_tokens,
                               out, processed_pieces);
                seg_start = committed_pos;
                seg_punc_count = 0;
                seg_has_non_punc = false;
            } else if (do_basic_tokenize_) {
                if (!trie_nfc_unit.empty() &&
                    trie_nfc->hasBoundaryBefore(static_cast<UChar32>(cp)) != 0) {
                    flush_trie_unit();
                }
                append_utf8(trie_nfc_unit, cp);
            }
        }
        if (current == text.size() && do_basic_tokenize_)
            flush_trie_unit();
    }
    encode_segment(text.substr(seg_start), max_body_tokens, out, processed_pieces);

    // [SEP] framing uses word_shape["[UNK]"] and word_pronunciation["[UNK]"].
    out.input_ids.push_back(sep_token_id_);
    out.input_shape_ids.push_back(shape_unk_id_);
    out.input_pronunciation_ids.push_back(pronunciation_unk_id_);
    out.attention_mask.push_back(1);
    return out;
}

} // namespace trtmc::roc_bert

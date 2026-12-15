/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::moss_image {
namespace {

constexpr const char* kQwen3SplitRegex =
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

// Strict UTF-8 decoder: rejects truncated sequences, overlong encodings, and surrogates.
bool decode_utf8_strict(const char*& p, const char* end, char32_t& out) {
    if (p >= end)
        return false;
    const auto b0 = static_cast<unsigned char>(*p);
    if (b0 < 0x80) {
        ++p;
        out = b0;
        return true;
    }
    const auto left = end - p;
    if ((b0 & 0xE0) == 0xC0) {
        if (left < 2)
            return false;
        const auto b1 = static_cast<unsigned char>(p[1]);
        if ((b1 & 0xC0) != 0x80)
            return false;
        const char32_t cp = ((static_cast<char32_t>(b0 & 0x1F) << 6) | (b1 & 0x3F));
        if (cp < 0x80)
            return false;
        p += 2;
        out = cp;
        return true;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (left < 3)
            return false;
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80)
            return false;
        const char32_t cp = (static_cast<char32_t>(b0 & 0x0F) << 12) |
                            (static_cast<char32_t>(b1 & 0x3F) << 6) | (b2 & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
        p += 3;
        out = cp;
        return true;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (left < 4)
            return false;
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        const auto b3 = static_cast<unsigned char>(p[3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80)
            return false;
        const char32_t cp = (static_cast<char32_t>(b0 & 0x07) << 18) |
                            (static_cast<char32_t>(b1 & 0x3F) << 12) |
                            (static_cast<char32_t>(b2 & 0x3F) << 6) | (b3 & 0x3F);
        if (cp < 0x10000 || cp > 0x10FFFF)
            return false;
        p += 4;
        out = cp;
        return true;
    }
    return false;
}

void require_valid_utf8(std::string_view text) {
    const char* p = text.data();
    const char* end = p + text.size();
    char32_t cp = 0;
    while (p < end) {
        if (!decode_utf8_strict(p, end, cp))
            throw std::invalid_argument("MOSS-Image prompt must be valid UTF-8");
    }
}

std::string utf32_to_utf8(char32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// Match Python str.isspace() (used by Jinja2 |trim).
bool is_python_whitespace(char32_t cp) {
    if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F) || cp == 0x85)
        return true;
    const auto u = static_cast<UChar32>(cp);
    const auto gc = u_charType(u);
    if (gc == U_SPACE_SEPARATOR || gc == U_LINE_SEPARATOR || gc == U_PARAGRAPH_SEPARATOR)
        return true;
    return u_isUWhiteSpace(u);
}

std::string strip_python_whitespace(std::string_view text) {
    require_valid_utf8(text);
    const char* p = text.data();
    const char* end = p + text.size();
    const char* first_non_ws = nullptr;
    const char* last_non_ws_end = nullptr;
    while (p < end) {
        const char* start = p;
        char32_t cp = 0;
        decode_utf8_strict(p, end, cp);
        if (!is_python_whitespace(cp)) {
            if (first_non_ws == nullptr)
                first_non_ws = start;
            last_non_ws_end = p;
        }
    }
    if (first_non_ws == nullptr)
        return {};
    return std::string(first_non_ws, last_non_ws_end);
}

struct ByteEncoderTables {
    std::string byte_to_utf8[256];

    // Standard GPT-2 ByteLevel BPE 256-byte bijection (MIT; see NOTICE).
    ByteEncoderTables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b)
            direct[b] = true;
        for (int b = 161; b <= 172; ++b)
            direct[b] = true;
        for (int b = 174; b <= 255; ++b)
            direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const char32_t cp =
                direct[b] ? static_cast<char32_t>(b) : static_cast<char32_t>(256 + extra++);
            byte_to_utf8[b] = utf32_to_utf8(cp);
        }
    }
};

const ByteEncoderTables& byte_tables() {
    static const ByteEncoderTables tables;
    return tables;
}

inline bool is_letter(char32_t cp) {
    return (U_GET_GC_MASK(static_cast<UChar32>(cp)) & U_GC_L_MASK) != 0;
}

inline bool is_digit(char32_t cp) {
    return (U_GET_GC_MASK(static_cast<UChar32>(cp)) & U_GC_N_MASK) != 0;
}

inline bool is_newline(char32_t cp) {
    return cp == '\n' || cp == '\r';
}

inline bool is_regex_whitespace(char32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C ||
           cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline char32_t fold_contraction(char32_t cp) {
    if (cp >= 'A' && cp <= 'Z')
        return cp + ('a' - 'A');
    return cp == 0x17F ? 's' : cp;
}

int match_contraction_suffix(const char* p, const char* end) {
    if (p >= end)
        return 0;
    const char* next = p;
    char32_t c1 = 0;
    if (!decode_utf8_strict(next, end, c1))
        return 0;
    c1 = fold_contraction(c1);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
        return static_cast<int>(next - p);
    if (next < end) {
        const char* after = next;
        char32_t c2 = 0;
        if (decode_utf8_strict(after, end, c2)) {
            c2 = fold_contraction(c2);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                return static_cast<int>(after - p);
        }
    }
    return 0;
}

void scan_letters(const char*& p, const char* end) {
    while (p < end) {
        const char* peek = p;
        char32_t cp = 0;
        if (!decode_utf8_strict(peek, end, cp) || !is_letter(cp))
            break;
        p = peek;
    }
}

void scan_others(const char*& p, const char* end) {
    while (p < end) {
        const char* peek = p;
        char32_t cp = 0;
        if (!decode_utf8_strict(peek, end, cp) || is_regex_whitespace(cp) || is_letter(cp) ||
            is_digit(cp))
            break;
        p = peek;
    }
}

void scan_newlines(const char*& p, const char* end) {
    while (p < end) {
        const char* peek = p;
        char32_t cp = 0;
        if (!decode_utf8_strict(peek, end, cp) || !is_newline(cp))
            break;
        p = peek;
    }
}

bool has_newline_in_ws(char32_t first_cp, const char* p, const char* end) {
    if (is_newline(first_cp))
        return true;
    const char* scan = p;
    while (scan < end) {
        const char* peek = scan;
        char32_t cp = 0;
        if (!decode_utf8_strict(peek, end, cp) || !is_regex_whitespace(cp))
            break;
        if (is_newline(cp))
            return true;
        scan = peek;
    }
    return false;
}

void scan_newline_chunk(char32_t first_cp, const char*& p, const char* end) {
    const char* last_nl = is_newline(first_cp) ? p : nullptr;
    const char* scan = p;
    while (scan < end) {
        char32_t cp = 0;
        if (!decode_utf8_strict(scan, end, cp) || !is_regex_whitespace(cp))
            break;
        if (is_newline(cp))
            last_nl = scan;
    }
    if (last_nl != nullptr)
        p = last_nl;
}

std::vector<std::string> qwen3_pre_tokenize(const std::string& text) {
    std::vector<std::string> pieces;
    const char* p = text.data();
    const char* end = p + text.size();
    while (p < end) {
        const char* start = p;
        char32_t cp = 0;
        decode_utf8_strict(p, end, cp);

        if (cp == '\'') {
            const int suffix = match_contraction_suffix(p, end);
            if (suffix > 0) {
                p += suffix;
                pieces.emplace_back(start, p);
                continue;
            }
        }
        // Optional prefix before letters ([^\r\n\p{L}\p{N}]?\p{L}+) or literal space before punct.
        if (!is_newline(cp) && !is_letter(cp) && !is_digit(cp) && p < end) {
            const char* after_prefix = p;
            char32_t next_cp = 0;
            decode_utf8_strict(p, end, next_cp);
            if (is_letter(next_cp)) {
                scan_letters(p, end);
                pieces.emplace_back(start, p);
                continue;
            }
            if (cp == ' ' && !is_digit(next_cp) && !is_regex_whitespace(next_cp)) {
                scan_others(p, end);
                scan_newlines(p, end);
                pieces.emplace_back(start, p);
                continue;
            }
            p = after_prefix;
        }
        if (is_regex_whitespace(cp)) {
            if (has_newline_in_ws(cp, p, end)) {
                scan_newline_chunk(cp, p, end);
                pieces.emplace_back(start, p);
                continue;
            }
            const char* last_ws_start = start;
            while (p < end) {
                const char* peek = p;
                char32_t nc = 0;
                if (!decode_utf8_strict(peek, end, nc) || !is_regex_whitespace(nc))
                    break;
                last_ws_start = p;
                p = peek;
            }
            if (p < end && last_ws_start > start)
                p = last_ws_start;
            pieces.emplace_back(start, p);
            continue;
        }
        if (is_letter(cp)) {
            scan_letters(p, end);
            pieces.emplace_back(start, p);
            continue;
        }
        if (is_digit(cp)) {
            pieces.emplace_back(start, p);
            continue;
        }
        scan_others(p, end);
        scan_newlines(p, end);
        pieces.emplace_back(start, p);
    }
    return pieces;
}

std::string nfc_normalize(std::string_view input) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status) || normalizer == nullptr)
        throw std::runtime_error("cannot load ICU NFC normalizer");
    const icu::UnicodeString src = icu::UnicodeString::fromUTF8(
        icu::StringPiece(input.data(), static_cast<int32_t>(input.size())));
    if (normalizer->isNormalized(src, status) && U_SUCCESS(status))
        return std::string(input);
    status = U_ZERO_ERROR;
    icu::UnicodeString dst;
    normalizer->normalize(src, dst, status);
    if (U_FAILURE(status))
        throw std::runtime_error("cannot NFC-normalize MOSS-Image prompt");
    std::string result;
    dst.toUTF8String(result);
    return result;
}

struct PairHash {
    std::size_t operator()(const std::pair<int32_t, int32_t>& p) const noexcept {
        return (static_cast<std::size_t>(static_cast<uint32_t>(p.first)) << 32) ^
               static_cast<std::size_t>(static_cast<uint32_t>(p.second));
    }
};

bool json_flag(const nlohmann::json& obj, const char* key, bool fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null())
        return fallback;
    if (!it->is_boolean())
        throw std::invalid_argument(std::string("tokenizer.json invalid boolean field: ") + key);
    return it->get<bool>();
}

bool json_empty_str(const nlohmann::json& obj, const char* key) {
    const auto it = obj.find(key);
    return it == obj.end() || it->is_null() || (it->is_string() && it->get<std::string>().empty());
}

struct DuplicateKeySax final : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    std::string error;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }

    bool start_object(std::size_t) override {
        scopes.emplace_back();
        return true;
    }

    bool key(string_t& val) override {
        if (!scopes.empty() && !scopes.back().insert(val).second) {
            error = "tokenizer.json contains duplicate JSON key: " + val;
            return false;
        }
        return true;
    }

    bool end_object() override {
        if (!scopes.empty())
            scopes.pop_back();
        return true;
    }

    bool parse_error(std::size_t, const std::string&,
                     const nlohmann::detail::exception& ex) override {
        error = ex.what();
        return false;
    }
};

nlohmann::json parse_strict_tokenizer_json(std::string_view text) {
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument("tokenizer.json contains raw NUL byte");
    DuplicateKeySax sax;
    if (!nlohmann::json::sax_parse(text.begin(), text.end(), &sax,
                                   nlohmann::json::input_format_t::json, false)) {
        throw std::invalid_argument(sax.error.empty() ? "invalid tokenizer.json" : sax.error);
    }
    return nlohmann::json::parse(text.begin(), text.end());
}

bool is_byte_level_object(const nlohmann::json& obj) {
    return obj.is_object() && obj.value("type", "") == "ByteLevel" &&
           obj.contains("add_prefix_space") && obj["add_prefix_space"].is_boolean() &&
           obj.contains("trim_offsets") && obj["trim_offsets"].is_boolean() &&
           obj.contains("use_regex") && obj["use_regex"].is_boolean();
}

void validate_tokenizer_layout(const nlohmann::json& root) {
    if (!root.is_object())
        throw std::invalid_argument("tokenizer.json must contain a JSON object");
    if (root.contains("version") &&
        (!root["version"].is_string() || root["version"].get<std::string>() != "1.0"))
        throw std::invalid_argument("unsupported tokenizer.json version");
    if (root.contains("normalizer") && !root["normalizer"].is_null()) {
        const auto& norm = root["normalizer"];
        if (!norm.is_object() || norm.value("type", "") != "NFC")
            throw std::invalid_argument("MOSS-Image tokenizer requires NFC normalizer");
    }
    for (const char* field : {"truncation", "padding"}) {
        if (root.contains(field) && !root[field].is_null())
            throw std::invalid_argument(std::string("unsupported tokenizer.json ") + field);
    }
    const auto post = root.value("post_processor", nlohmann::json());
    if (!post.is_null() && !is_byte_level_object(post))
        throw std::invalid_argument("unsupported tokenizer.json post_processor");
    const auto pre = root.value("pre_tokenizer", nlohmann::json());
    const auto steps = pre.is_object() && pre.value("type", "") == "Sequence"
                           ? pre.value("pretokenizers", nlohmann::json())
                           : nlohmann::json();
    const bool valid_pre =
        steps.is_array() && steps.size() == 2 && steps[0].is_object() &&
        is_byte_level_object(steps[1]) && steps[0].value("type", "") == "Split" &&
        steps[0].contains("pattern") && steps[0]["pattern"].is_object() &&
        steps[0]["pattern"].value("Regex", "") == kQwen3SplitRegex &&
        steps[0].value("behavior", "") == "Isolated" && steps[0].contains("invert") &&
        steps[0]["invert"].is_boolean() && !steps[0]["invert"].get<bool>() &&
        !steps[1]["add_prefix_space"].get<bool>() && !steps[1]["use_regex"].get<bool>();
    if (!valid_pre)
        throw std::invalid_argument("unsupported MOSS-Image tokenizer pre_tokenizer");
    const auto decoder = root.value("decoder", nlohmann::json());
    if (!is_byte_level_object(decoder))
        throw std::invalid_argument("unsupported MOSS-Image tokenizer decoder");
    const auto& model = root.at("model");
    if (!model.is_object() || model.value("type", "BPE") != "BPE" ||
        json_flag(model, "byte_fallback", false) || json_flag(model, "ignore_merges", false) ||
        !model.value("dropout", nlohmann::json()).is_null() ||
        !model.value("unk_token", nlohmann::json()).is_null() ||
        !json_empty_str(model, "continuing_subword_prefix") ||
        !json_empty_str(model, "end_of_word_suffix"))
        throw std::invalid_argument("unsupported MOSS-Image tokenizer BPE settings");
}

} // namespace

std::string format_chat_prompt(std::string_view prompt) {
    const std::string trimmed = strip_python_whitespace(prompt);
    constexpr std::string_view kToolOpen = "<tool_response>";
    constexpr std::string_view kToolClose = "</tool_response>";
    if (trimmed.size() >= kToolOpen.size() + kToolClose.size() &&
        trimmed.compare(0, kToolOpen.size(), kToolOpen) == 0 &&
        trimmed.compare(trimmed.size() - kToolClose.size(), kToolClose.size(), kToolClose) == 0)
        throw std::invalid_argument("No user query found in messages.");
    std::string out;
    out.reserve(trimmed.size() + 64);
    out += "<|im_start|>user\n";
    out += trimmed;
    out += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
    return out;
}

struct Qwen3BpeTokenizer::Impl {
    struct TrieNode {
        std::vector<std::pair<uint8_t, int32_t>> children;
        int32_t token_id{-1};
    };

    struct MergeTarget {
        int32_t rank{0};
        int32_t new_id{0};
    };

    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::pair<int32_t, int32_t>, MergeTarget, PairHash> merges;
    std::vector<TrieNode> added_trie;
    std::array<int32_t, 256> added_root_next{};
    bool has_nfc{false};

    int32_t trie_child(int32_t node_idx, uint8_t byte) const noexcept {
        if (node_idx == 0)
            return added_root_next[byte];
        const auto& kids = added_trie[static_cast<std::size_t>(node_idx)].children;
        for (const auto& [ch, next] : kids) {
            if (ch == byte)
                return next;
        }
        return -1;
    }

    void insert_added_token(std::string_view content, int32_t id) {
        int32_t cur = 0;
        for (std::size_t i = 0; i < content.size(); ++i) {
            const auto byte = static_cast<uint8_t>(content[i]);
            int32_t next = trie_child(cur, byte);
            if (next < 0) {
                next = static_cast<int32_t>(added_trie.size());
                added_trie.emplace_back();
                if (cur == 0)
                    added_root_next[byte] = next;
                else
                    added_trie[static_cast<std::size_t>(cur)].children.emplace_back(byte, next);
            }
            cur = next;
        }
        added_trie[static_cast<std::size_t>(cur)].token_id = id;
    }

    explicit Impl(std::string_view tokenizer_json, int32_t vocab_limit) {
        added_root_next.fill(-1);
        added_trie.emplace_back();
        if (vocab_limit < 1)
            throw std::invalid_argument("vocab_limit must be positive");
        const nlohmann::json root = parse_strict_tokenizer_json(tokenizer_json);
        validate_tokenizer_layout(root);
        has_nfc = root.contains("normalizer") && root["normalizer"].is_object() &&
                  root["normalizer"].value("type", "") == "NFC";

        const auto& model = root.at("model");
        const auto& vocab = model.at("vocab");
        if (!vocab.is_object() || vocab.empty())
            throw std::invalid_argument("tokenizer.json model.vocab must be a non-empty object");
        if (vocab.size() > static_cast<std::size_t>(vocab_limit))
            throw std::invalid_argument("tokenizer.json base vocab exceeds vocab_limit");
        const auto base_vocab_size = static_cast<int64_t>(vocab.size());
        token_to_id.reserve(vocab.size());
        std::unordered_map<int32_t, std::string> base_id_to_piece;
        base_id_to_piece.reserve(vocab.size());
        for (const auto& [piece, id_val] : vocab.items()) {
            if (piece.empty() || !id_val.is_number_integer())
                throw std::invalid_argument("tokenizer.json invalid base vocab entry");
            const int64_t id = id_val.get<int64_t>();
            if (id < 0 || id >= base_vocab_size)
                throw std::invalid_argument("tokenizer.json base vocab id not contiguous");
            const auto id32 = static_cast<int32_t>(id);
            if (!base_id_to_piece.emplace(id32, piece).second)
                throw std::invalid_argument("tokenizer.json duplicate base vocab id");
            token_to_id.emplace(piece, id32);
        }
        const auto& tables = byte_tables();
        for (const auto& sym : tables.byte_to_utf8) {
            if (token_to_id.find(sym) == token_to_id.end())
                throw std::invalid_argument("tokenizer.json vocab missing ByteLevel byte symbol");
        }

        const auto& merges_arr = model.at("merges");
        if (!merges_arr.is_array())
            throw std::invalid_argument("tokenizer.json model.merges must be an array");
        merges.reserve(merges_arr.size());
        int32_t rank = 0;
        int merge_kind = 0; // 1 = string, 2 = pair
        for (const auto& entry : merges_arr) {
            std::string first;
            std::string second;
            if (entry.is_string()) {
                const auto text = entry.get<std::string>();
                if (text.rfind("#version", 0) == 0)
                    continue;
                if (merge_kind == 2)
                    throw std::invalid_argument("tokenizer.json mixes string and pair merges");
                merge_kind = 1;
                const auto space = text.find(' ');
                if (space == std::string::npos || text.find(' ', space + 1) != std::string::npos ||
                    space == 0 || space + 1 == text.size())
                    throw std::invalid_argument("tokenizer.json invalid string merge entry");
                first = text.substr(0, space);
                second = text.substr(space + 1);
            } else if (entry.is_array() && entry.size() == 2 && entry[0].is_string() &&
                       entry[1].is_string()) {
                if (merge_kind == 1)
                    throw std::invalid_argument("tokenizer.json mixes string and pair merges");
                merge_kind = 2;
                first = entry[0].get<std::string>();
                second = entry[1].get<std::string>();
                if (first.empty() || second.empty())
                    throw std::invalid_argument("tokenizer.json empty pair merge entry");
            } else {
                throw std::invalid_argument("tokenizer.json invalid merge entry");
            }
            const auto it_a = token_to_id.find(first);
            const auto it_b = token_to_id.find(second);
            const auto it_ab = token_to_id.find(first + second);
            if (it_a == token_to_id.end() || it_b == token_to_id.end() ||
                it_ab == token_to_id.end())
                throw std::invalid_argument("tokenizer.json merge references unknown token");
            merges[std::make_pair(it_a->second, it_b->second)] = MergeTarget{rank++, it_ab->second};
        }

        if (root.contains("added_tokens")) {
            constexpr std::size_t kMaxAddedTokenBytes = 64;
            const auto& arr = root.at("added_tokens");
            if (!arr.is_array())
                throw std::invalid_argument("tokenizer.json added_tokens must be an array");
            std::unordered_set<std::string> seen_added_content;
            std::unordered_set<int32_t> seen_added_ids;
            int64_t expected_next_added_id = base_vocab_size;
            for (const auto& item : arr) {
                if (!item.is_object() || !item.contains("content") ||
                    !item["content"].is_string() || !item.contains("id") ||
                    !item["id"].is_number_integer() || !item.contains("special") ||
                    !item["special"].is_boolean())
                    throw std::invalid_argument("tokenizer.json invalid added_token");
                for (const char* opt : {"lstrip", "rstrip", "single_word", "normalized"}) {
                    if (!item.contains(opt) || !item[opt].is_boolean() || item[opt].get<bool>())
                        throw std::invalid_argument(
                            std::string("unsupported added_token option: ") + opt);
                }
                const std::string content = item["content"].get<std::string>();
                const int64_t id = item["id"].get<int64_t>();
                if (content.empty() || content.size() > kMaxAddedTokenBytes || id < 0 ||
                    id >= vocab_limit)
                    throw std::invalid_argument("tokenizer.json added_token out of range");
                const auto id32 = static_cast<int32_t>(id);
                if (!seen_added_content.insert(content).second ||
                    !seen_added_ids.insert(id32).second)
                    throw std::invalid_argument("tokenizer.json duplicate added_token");
                const auto base_by_content = token_to_id.find(content);
                if (base_by_content != token_to_id.end() && base_by_content->second != id32)
                    throw std::invalid_argument(
                        "tokenizer.json added_token content collides with vocab");
                const auto base_by_id = base_id_to_piece.find(id32);
                if (base_by_id != base_id_to_piece.end() && base_by_id->second != content)
                    throw std::invalid_argument(
                        "tokenizer.json added_token id collides with vocab");
                if (base_by_content == token_to_id.end()) {
                    if (id != expected_next_added_id)
                        throw std::invalid_argument(
                            "tokenizer.json new added_token ids must be strictly ascending from "
                            "base vocab size");
                    ++expected_next_added_id;
                }
                insert_added_token(content, id32);
            }
            for (const char* req : {"<|im_start|>", "<|im_end|>", "<think>"}) {
                if (seen_added_content.find(req) == seen_added_content.end())
                    throw std::invalid_argument(
                        std::string("tokenizer.json missing required added_token: ") + req);
            }
        } else {
            throw std::invalid_argument("tokenizer.json missing required added_tokens");
        }
    }

    // Min-heap BPE merge in standard lowest-rank, left-to-right order:
    // always merges the lowest-rank pair (breaking ties by leftmost position).
    void encode_word(const std::string& piece, std::vector<int32_t>& out,
                     std::size_t max_tokens) const {
        if (out.size() >= max_tokens)
            return;
        const auto& tables = byte_tables();
        struct Node {
            int32_t id;
            int32_t prev;
            int32_t next;
            bool alive;
        };
        std::vector<Node> nodes;
        nodes.reserve(piece.size());
        for (const unsigned char b : piece) {
            const auto it = token_to_id.find(tables.byte_to_utf8[b]);
            if (it == token_to_id.end())
                throw std::runtime_error("ByteLevel vocabulary missing single-byte token");
            const int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back(Node{it->second, idx - 1, idx + 1, true});
        }
        if (nodes.empty())
            return;
        nodes.back().next = -1;
        if (nodes.size() == 1) {
            out.push_back(nodes[0].id);
            return;
        }

        struct Candidate {
            int32_t rank;
            int32_t pos;
            int32_t right;
            int32_t left_id;
            int32_t right_id;
            int32_t new_id;
            bool operator>(const Candidate& o) const noexcept {
                return rank != o.rank ? rank > o.rank : pos > o.pos;
            }
        };
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;
        auto push_pair = [&](int32_t left_pos) {
            if (left_pos < 0 || !nodes[static_cast<std::size_t>(left_pos)].alive)
                return;
            const int32_t right_pos = nodes[static_cast<std::size_t>(left_pos)].next;
            if (right_pos < 0 || !nodes[static_cast<std::size_t>(right_pos)].alive)
                return;
            const int32_t lid = nodes[static_cast<std::size_t>(left_pos)].id;
            const int32_t rid = nodes[static_cast<std::size_t>(right_pos)].id;
            const auto it = merges.find({lid, rid});
            if (it != merges.end())
                pq.push(
                    Candidate{it->second.rank, left_pos, right_pos, lid, rid, it->second.new_id});
        };

        for (int32_t i = 0; i + 1 < static_cast<int32_t>(nodes.size()); ++i)
            push_pair(i);

        while (!pq.empty()) {
            const Candidate c = pq.top();
            pq.pop();
            auto& left = nodes[static_cast<std::size_t>(c.pos)];
            auto& right = nodes[static_cast<std::size_t>(c.right)];
            if (!left.alive || !right.alive || left.next != c.right || left.id != c.left_id ||
                right.id != c.right_id)
                continue;
            left.id = c.new_id;
            left.next = right.next;
            right.alive = false;
            if (right.next >= 0)
                nodes[static_cast<std::size_t>(right.next)].prev = c.pos;
            if (left.prev >= 0)
                push_pair(left.prev);
            push_pair(c.pos);
        }

        for (int32_t idx = 0; idx >= 0 && out.size() < max_tokens;
             idx = nodes[static_cast<std::size_t>(idx)].next)
            out.push_back(nodes[static_cast<std::size_t>(idx)].id);
    }

    void encode_plain(std::string_view segment, std::vector<int32_t>& out,
                      std::size_t max_tokens) const {
        if (segment.empty() || out.size() >= max_tokens)
            return;
        const std::string normalized = has_nfc ? nfc_normalize(segment) : std::string(segment);
        for (const auto& piece : qwen3_pre_tokenize(normalized)) {
            encode_word(piece, out, max_tokens);
            if (out.size() >= max_tokens)
                return;
        }
    }

    std::vector<int32_t>
    encode(std::string_view text,
           std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) const {
        require_valid_utf8(text);
        std::vector<int32_t> out;
        if (max_tokens == 0)
            return out;
        std::size_t cursor = 0;
        std::size_t plain_start = 0;
        while (cursor < text.size() && out.size() < max_tokens) {
            int32_t node = added_root_next[static_cast<uint8_t>(text[cursor])];
            int32_t matched_id = -1;
            std::size_t matched_len = 0;
            std::size_t depth = 1;
            while (node >= 0) {
                if (added_trie[static_cast<std::size_t>(node)].token_id >= 0) {
                    matched_id = added_trie[static_cast<std::size_t>(node)].token_id;
                    matched_len = depth;
                }
                if (cursor + depth >= text.size())
                    break;
                node = trie_child(node, static_cast<uint8_t>(text[cursor + depth]));
                ++depth;
            }
            if (matched_id >= 0) {
                if (cursor > plain_start)
                    encode_plain(text.substr(plain_start, cursor - plain_start), out, max_tokens);
                if (out.size() >= max_tokens)
                    return out;
                out.push_back(matched_id);
                cursor += matched_len;
                plain_start = cursor;
            } else {
                ++cursor;
            }
        }
        if (plain_start < text.size() && out.size() < max_tokens)
            encode_plain(text.substr(plain_start), out, max_tokens);
        return out;
    }
};

Qwen3BpeTokenizer::Qwen3BpeTokenizer(std::string_view tokenizer_json, int32_t vocab_limit)
    : impl_(std::make_unique<Impl>(tokenizer_json, vocab_limit)) {}

Qwen3BpeTokenizer::~Qwen3BpeTokenizer() = default;
Qwen3BpeTokenizer::Qwen3BpeTokenizer(Qwen3BpeTokenizer&&) noexcept = default;
Qwen3BpeTokenizer& Qwen3BpeTokenizer::operator=(Qwen3BpeTokenizer&&) noexcept = default;

std::vector<int32_t> Qwen3BpeTokenizer::encode(std::string_view text) const {
    return impl_->encode(text);
}

std::vector<int32_t> Qwen3BpeTokenizer::encode_chat_prompt(std::string_view prompt,
                                                           std::size_t max_length) const {
    if (max_length == 0)
        throw std::invalid_argument("MOSS-Image max_length must be positive");
    const std::string formatted = format_chat_prompt(prompt);
    return impl_->encode(formatted, max_length);
}

} // namespace trtmc::moss_image

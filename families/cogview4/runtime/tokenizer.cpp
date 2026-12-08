/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Adapted from Hugging Face tokenizers Split/ByteLevel/BPE/TemplateProcessing semantics; see
// NOTICE.
#include "families/cogview4/runtime/tokenizer.h"

#include "families/cogview4/runtime/unicode_tables.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::cogview4 {
namespace {

using nlohmann::json;

constexpr std::size_t kMaxPieceBytes = 1u << 20;

struct DuplicateKeyChecker : json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    std::string duplicate;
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
    bool key(string_t& k) override {
        if (!scopes.empty() && !scopes.back().insert(k).second) {
            duplicate = k;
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
    bool parse_error(std::size_t, const std::string&, const json::exception&) override {
        return false;
    }
};

json parse_json_no_duplicates(const char* begin, const char* end, const char* ctx) {
    const auto len = static_cast<std::size_t>(end - begin);
    if (std::memchr(begin, '\0', len) != nullptr)
        throw std::runtime_error(std::string(ctx) + " contains raw NUL byte");
    DuplicateKeyChecker checker;
    if (!json::sax_parse(begin, end, &checker)) {
        if (!checker.duplicate.empty()) {
            throw std::runtime_error(std::string(ctx) +
                                     " contains duplicate JSON key: " + checker.duplicate);
        }
        throw std::runtime_error(std::string(ctx) + " is not valid JSON");
    }
    return json::parse(begin, end);
}

std::uint32_t next_codepoint(std::string_view text, std::size_t& pos) {
    const auto b0 = static_cast<unsigned char>(text[pos]);
    if (b0 < 0x80u) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < text.size()) {
        const auto b1 = static_cast<unsigned char>(text[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            const std::uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp >= 0x80u) {
                pos += 2;
                return cp;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < text.size()) {
        const auto b1 = static_cast<unsigned char>(text[pos + 1]);
        const auto b2 = static_cast<unsigned char>(text[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const std::uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                pos += 3;
                return cp;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < text.size()) {
        const auto b1 = static_cast<unsigned char>(text[pos + 1]);
        const auto b2 = static_cast<unsigned char>(text[pos + 2]);
        const auto b3 = static_cast<unsigned char>(text[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const std::uint32_t cp =
                ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                pos += 4;
                return cp;
            }
        }
    }
    ++pos;
    return 0xFFFDu;
}

constexpr std::string_view kExpectedPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

template <std::size_t N>
bool in_ranges(const unicode::Range (&ranges)[N], std::uint32_t cp) {
    const auto* end = ranges + N;
    const auto* it =
        std::upper_bound(ranges, end, cp, [](std::uint32_t value, const unicode::Range& r) {
            return value < r.first;
        });
    return it != ranges && cp <= (it - 1)->last;
}

bool is_letter(std::uint32_t cp) {
    return in_ranges(unicode::kLetters, cp);
}
bool is_number(std::uint32_t cp) {
    return in_ranges(unicode::kNumbers, cp);
}
bool is_newline(std::uint32_t cp) {
    return cp == '\r' || cp == '\n';
}
bool is_space(std::uint32_t cp) {
    return in_ranges(unicode::kSpaces, cp);
}

std::uint32_t ascii_lower(std::uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z')
        return cp + ('a' - 'A');
    // U+017F LATIN SMALL LETTER LONG S folds to 's' under Unicode (?i) simple case folding.
    if (cp == 0x017Fu)
        return 's';
    return cp;
}

std::size_t decode_utf8(std::string_view text, std::size_t pos, std::uint32_t& cp) {
    const auto byte = [&](std::size_t i) { return static_cast<std::uint8_t>(text[i]); };
    const std::uint8_t lead = byte(pos);
    std::size_t len = 0;
    std::uint32_t min_cp = 0;
    if (lead < 0x80u) {
        cp = lead;
        return 1;
    }
    if ((lead & 0xE0u) == 0xC0u) {
        len = 2;
        cp = lead & 0x1Fu;
        min_cp = 0x80u;
    } else if ((lead & 0xF0u) == 0xE0u) {
        len = 3;
        cp = lead & 0x0Fu;
        min_cp = 0x800u;
    } else if ((lead & 0xF8u) == 0xF0u) {
        len = 4;
        cp = lead & 0x07;
        min_cp = 0x10000u;
    } else {
        return 0;
    }
    if (pos + len > text.size())
        return 0;
    for (std::size_t i = 1; i < len; ++i) {
        if ((byte(pos + i) & 0xC0u) != 0x80u)
            return 0;
        cp = (cp << 6) | (byte(pos + i) & 0x3Fu);
    }
    if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))
        return 0;
    return len;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::vector<std::string> build_byte_to_unicode() {
    bool direct[256]{};
    for (int b = 33; b <= 126; ++b)
        direct[b] = true;
    for (int b = 161; b <= 172; ++b)
        direct[b] = true;
    for (int b = 174; b <= 255; ++b)
        direct[b] = true;
    std::vector<std::string> table(256);
    std::uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const std::uint32_t cp = direct[b] ? static_cast<std::uint32_t>(b) : (256u + extra++);
        append_utf8(table[static_cast<std::size_t>(b)], cp);
    }
    return table;
}

std::uint64_t pack_pair(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(right));
}

std::int32_t parse_strict_id(const json& val, std::int32_t vocab_limit, const char* ctx) {
    if (val.is_boolean() || !(val.is_number_integer() || val.is_number_unsigned()))
        throw std::runtime_error(std::string(ctx) + " id must be an integer");
    if (val.is_number_unsigned()) {
        const auto u = val.get<std::uint64_t>();
        if (u >= static_cast<std::uint64_t>(vocab_limit))
            throw std::runtime_error(std::string(ctx) + " id exceeds vocab_limit");
        return static_cast<std::int32_t>(u);
    }
    const auto s = val.get<std::int64_t>();
    if (s < 0 || s >= static_cast<std::int64_t>(vocab_limit))
        throw std::runtime_error(std::string(ctx) + " id out of range");
    return static_cast<std::int32_t>(s);
}

void parse_template_processing(const json& step,
                               const std::unordered_map<std::string, std::int32_t>& all_tokens,
                               std::int32_t vocab_limit, std::vector<std::int32_t>& out_prefix,
                               std::vector<std::int32_t>& out_suffix) {
    if (!step.contains("single") || !step.at("single").is_array() || step.at("single").empty()) {
        throw std::runtime_error("cogview4 TemplateProcessing.single must be a non-empty array");
    }
    if (!step.contains("special_tokens") || !step.at("special_tokens").is_object()) {
        throw std::runtime_error("cogview4 TemplateProcessing.special_tokens must be an object");
    }

    std::unordered_map<std::string, std::vector<std::int32_t>> special_map;
    for (auto it = step.at("special_tokens").begin(); it != step.at("special_tokens").end(); ++it) {
        const auto& entry = it.value();
        if (!entry.is_object() || !entry.contains("id") || !entry.at("id").is_string() ||
            entry.at("id").get<std::string>() != it.key()) {
            throw std::runtime_error(
                "cogview4 TemplateProcessing.special_tokens entry id mismatch");
        }
        if (!entry.contains("ids") || !entry.at("ids").is_array() || entry.at("ids").empty() ||
            !entry.contains("tokens") || !entry.at("tokens").is_array() ||
            entry.at("tokens").size() != entry.at("ids").size()) {
            throw std::runtime_error(
                "cogview4 TemplateProcessing.special_tokens ids/tokens invalid");
        }
        std::vector<std::int32_t> ids;
        ids.reserve(entry.at("ids").size());
        for (std::size_t k = 0; k < entry.at("ids").size(); ++k) {
            const std::int32_t tid =
                parse_strict_id(entry.at("ids").at(k), vocab_limit, "TemplateProcessing.ids");
            if (!entry.at("tokens").at(k).is_string()) {
                throw std::runtime_error(
                    "cogview4 TemplateProcessing.special_tokens token must be string");
            }
            const auto tstr = entry.at("tokens").at(k).get<std::string>();
            const auto found = all_tokens.find(tstr);
            if (found == all_tokens.end() || found->second != tid) {
                throw std::runtime_error(
                    "cogview4 TemplateProcessing.special_tokens disagrees with vocabulary");
            }
            ids.push_back(tid);
        }
        special_map.emplace(it.key(), std::move(ids));
    }

    bool saw_seq = false;
    for (const auto& item : step.at("single")) {
        // Each template item must hold strictly one operation.
        if (!item.is_object() || item.size() != 1) {
            throw std::runtime_error(
                "cogview4 TemplateProcessing.single item must hold exactly one operation");
        }
        if (item.contains("SpecialToken")) {
            const auto& payload = item.at("SpecialToken");
            if (!payload.is_object() || !payload.contains("id") || !payload.at("id").is_string() ||
                !payload.contains("type_id")) {
                throw std::runtime_error(
                    "cogview4 TemplateProcessing SpecialToken item is malformed");
            }
            (void)parse_strict_id(payload.at("type_id"), std::numeric_limits<std::int32_t>::max(),
                                  "TemplateProcessing.type_id");
            const auto sp_id = payload.at("id").get<std::string>();
            const auto found = special_map.find(sp_id);
            if (found == special_map.end()) {
                throw std::runtime_error(
                    "cogview4 TemplateProcessing references undeclared SpecialToken: " + sp_id);
            }
            auto& dst = saw_seq ? out_suffix : out_prefix;
            dst.insert(dst.end(), found->second.begin(), found->second.end());
        } else if (item.contains("Sequence")) {
            if (saw_seq) {
                throw std::runtime_error(
                    "cogview4 TemplateProcessing.single has multiple Sequence items");
            }
            const auto& payload = item.at("Sequence");
            if (!payload.is_object() || !payload.contains("id") || !payload.at("id").is_string() ||
                payload.at("id").get<std::string>() != "A" || !payload.contains("type_id")) {
                throw std::runtime_error(
                    "cogview4 TemplateProcessing Sequence item must target 'A'");
            }
            (void)parse_strict_id(payload.at("type_id"), std::numeric_limits<std::int32_t>::max(),
                                  "TemplateProcessing.type_id");
            saw_seq = true;
        } else {
            throw std::runtime_error(
                "cogview4 TemplateProcessing.single contains unsupported operation");
        }
    }
    if (!saw_seq)
        throw std::runtime_error("cogview4 TemplateProcessing.single is missing Sequence('A')");
}

struct CodePointList {
    std::vector<std::uint32_t> cps;
    std::vector<std::size_t> offsets;
};

CodePointList decode_codepoints(std::string_view text) {
    CodePointList out;
    out.cps.reserve(text.size());
    out.offsets.reserve(text.size() + 1);
    std::size_t pos = 0;
    while (pos < text.size()) {
        out.offsets.push_back(pos);
        std::uint32_t cp = 0;
        const std::size_t len = decode_utf8(text, pos, cp);
        if (len > 0) {
            out.cps.push_back(cp);
            pos += len;
        } else {
            out.cps.push_back(0xFFFDu);
            ++pos;
        }
    }
    out.offsets.push_back(text.size());
    return out;
}

std::size_t match_next_piece(const std::vector<std::uint32_t>& cps, std::size_t i) {
    const std::size_t n = cps.size();
    const std::uint32_t c0 = cps[i];

    if (c0 == '\'' && i + 1 < n) {
        const std::uint32_t c1 = ascii_lower(cps[i + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
            return i + 2;
        if (i + 2 < n) {
            const std::uint32_t c2 = ascii_lower(cps[i + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                return i + 3;
        }
    }

    if (is_letter(c0)) {
        std::size_t j = i + 1;
        while (j < n && is_letter(cps[j]))
            ++j;
        return j;
    }
    if (!is_newline(c0) && !is_number(c0) && i + 1 < n && is_letter(cps[i + 1])) {
        std::size_t j = i + 2;
        while (j < n && is_letter(cps[j]))
            ++j;
        return j;
    }

    if (is_number(c0)) {
        std::size_t j = i + 1;
        while (j < n && j < i + 3 && is_number(cps[j]))
            ++j;
        return j;
    }

    auto is_punct_or_sym = [](std::uint32_t cp) {
        return !is_space(cp) && !is_letter(cp) && !is_number(cp);
    };
    if (is_punct_or_sym(c0) || (c0 == ' ' && i + 1 < n && is_punct_or_sym(cps[i + 1]))) {
        std::size_t j = (c0 == ' ') ? (i + 2) : (i + 1);
        while (j < n && is_punct_or_sym(cps[j]))
            ++j;
        while (j < n && is_newline(cps[j]))
            ++j;
        return j;
    }

    if (is_space(c0)) {
        std::size_t j = i;
        std::size_t last_nl = n;
        while (j < n && is_space(cps[j])) {
            if (is_newline(cps[j]))
                last_nl = j;
            ++j;
        }
        if (last_nl != n)
            return last_nl + 1;

        const std::size_t ws_end = j;
        if (ws_end == n)
            return ws_end;
        if (ws_end > i + 1)
            return ws_end - 1;
        return ws_end;
    }

    return i + 1;
}

} // namespace

std::vector<std::string> GlmBpeTokenizer::pre_tokenize(std::string_view text) {
    std::vector<std::string> pieces;
    if (text.empty())
        return pieces;
    const auto decoded = decode_codepoints(text);
    const std::size_t n = decoded.cps.size();
    std::size_t i = 0;
    while (i < n) {
        const std::size_t next = match_next_piece(decoded.cps, i);
        const std::size_t b0 = decoded.offsets[i];
        const std::size_t b1 = decoded.offsets[next];
        pieces.emplace_back(text.substr(b0, b1 - b0));
        i = next;
    }
    return pieces;
}

GlmBpeTokenizer::GlmBpeTokenizer(const char* json_bytes, std::size_t json_size,
                                 std::int32_t vocab_limit) {
    if (json_bytes == nullptr || json_size == 0)
        throw std::runtime_error("cogview4 tokenizer.json is empty");
    if (vocab_limit <= 0)
        throw std::runtime_error("cogview4 tokenizer vocab_limit must be positive");

    const auto root =
        parse_json_no_duplicates(json_bytes, json_bytes + json_size, "cogview4 tokenizer.json");
    if (!root.is_object())
        throw std::runtime_error("cogview4 tokenizer.json must be a JSON object");
    if (!root.contains("version") || !root.at("version").is_string() ||
        root.at("version").get<std::string>() != "1.0") {
        throw std::runtime_error("cogview4 tokenizer.json version must be 1.0");
    }
    if (root.contains("normalizer") && !root.at("normalizer").is_null())
        throw std::runtime_error("cogview4 tokenizer.json must not have a normalizer");
    if (root.contains("truncation") && !root.at("truncation").is_null())
        throw std::runtime_error("cogview4 tokenizer.json must not bake fixed truncation");
    if (root.contains("padding") && !root.at("padding").is_null())
        throw std::runtime_error("cogview4 tokenizer.json must not bake fixed padding");

    if (!root.contains("pre_tokenizer") || !root.at("pre_tokenizer").is_object())
        throw std::runtime_error("cogview4 tokenizer.json missing pre_tokenizer");
    const auto& pre = root.at("pre_tokenizer");
    if (pre.value("type", std::string{}) != "Sequence" || !pre.contains("pretokenizers") ||
        !pre.at("pretokenizers").is_array() || pre.at("pretokenizers").size() != 2) {
        throw std::runtime_error("cogview4 pre_tokenizer must be Sequence[Split, ByteLevel]");
    }
    const auto& split_step = pre.at("pretokenizers").at(0);
    const auto& byte_step = pre.at("pretokenizers").at(1);
    if (!split_step.is_object() || split_step.value("type", std::string{}) != "Split" ||
        !split_step.contains("pattern") || !split_step.at("pattern").is_object() ||
        split_step.at("pattern").value("Regex", std::string{}) != kExpectedPattern ||
        split_step.value("behavior", std::string{}) != "Isolated" ||
        !split_step.contains("invert") || !split_step.at("invert").is_boolean() ||
        split_step.at("invert").get<bool>() != false) {
        throw std::runtime_error("cogview4 Split pre_tokenizer does not match expected pattern");
    }
    if (!byte_step.is_object() || byte_step.value("type", std::string{}) != "ByteLevel" ||
        !byte_step.contains("add_prefix_space") || !byte_step.at("add_prefix_space").is_boolean() ||
        byte_step.at("add_prefix_space").get<bool>() != false || !byte_step.contains("use_regex") ||
        !byte_step.at("use_regex").is_boolean() || byte_step.at("use_regex").get<bool>() != false) {
        throw std::runtime_error("cogview4 ByteLevel pre_tokenizer has unsupported options");
    }

    if (!root.contains("model") || !root.at("model").is_object())
        throw std::runtime_error("cogview4 tokenizer.json missing model");
    const auto& model = root.at("model");
    if (model.value("type", std::string{}) != "BPE")
        throw std::runtime_error("cogview4 tokenizer model must be BPE");
    for (const char* null_key :
         {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"}) {
        if (model.contains(null_key) && !model.at(null_key).is_null())
            throw std::runtime_error(std::string("cogview4 BPE ") + null_key + " must be null");
    }
    for (const char* false_key : {"fuse_unk", "byte_fallback"}) {
        if (!model.contains(false_key) || !model.at(false_key).is_boolean() ||
            model.at(false_key).get<bool>() != false) {
            throw std::runtime_error(std::string("cogview4 BPE ") + false_key + " must be false");
        }
    }
    if (!model.contains("ignore_merges") || !model.at("ignore_merges").is_boolean())
        throw std::runtime_error("cogview4 BPE ignore_merges must be a boolean");
    ignore_merges_ = model.at("ignore_merges").get<bool>();

    if (!model.contains("vocab") || !model.at("vocab").is_object() || model.at("vocab").empty())
        throw std::runtime_error("cogview4 BPE vocab must be a non-empty object");

    const auto& vocab = model.at("vocab");
    base_vocab_.reserve(vocab.size());
    all_tokens_.reserve(vocab.size() + 64);
    std::unordered_set<std::int32_t> seen_ids;
    seen_ids.reserve(vocab.size() + 64);
    std::int32_t max_base_id = -1;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        if (it.key().empty())
            throw std::runtime_error("cogview4 BPE vocab contains an empty token");
        const std::int32_t id = parse_strict_id(it.value(), vocab_limit, "BPE vocab");
        if (!seen_ids.insert(id).second)
            throw std::runtime_error("cogview4 BPE vocab contains duplicate id");
        base_vocab_.emplace(it.key(), id);
        all_tokens_.emplace(it.key(), id);
        max_base_id = std::max(max_base_id, id);
    }
    if (static_cast<std::size_t>(max_base_id + 1) != base_vocab_.size())
        throw std::runtime_error("cogview4 BPE base vocab ids must be contiguous from 0");

    byte_to_unicode_ = build_byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        const auto found = base_vocab_.find(byte_to_unicode_[static_cast<std::size_t>(b)]);
        if (found == base_vocab_.end())
            throw std::runtime_error("cogview4 BPE vocab is missing a ByteLevel byte token");
        byte_token_ids_[b] = found->second;
    }

    if (!model.contains("merges") || !model.at("merges").is_array())
        throw std::runtime_error("cogview4 BPE merges must be an array");
    const auto& merges = model.at("merges");
    merges_.reserve(merges.size());
    bool saw_str = false;
    bool saw_pair = false;
    std::int32_t rank = 0;
    for (const auto& entry : merges) {
        std::string left, right;
        if (entry.is_string()) {
            const auto line = entry.get<std::string>();
            if (line.rfind("#version", 0) == 0)
                continue;
            saw_str = true;
            const auto sp = line.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size() ||
                line.find(' ', sp + 1) != std::string::npos) {
                throw std::runtime_error("cogview4 invalid string BPE merge rule");
            }
            left = line.substr(0, sp);
            right = line.substr(sp + 1);
        } else if (entry.is_array() && entry.size() == 2 && entry.at(0).is_string() &&
                   entry.at(1).is_string()) {
            saw_pair = true;
            left = entry.at(0).get<std::string>();
            right = entry.at(1).get<std::string>();
            if (left.empty() || right.empty())
                throw std::runtime_error("cogview4 empty pair BPE merge operand");
        } else {
            throw std::runtime_error("cogview4 invalid BPE merge entry");
        }
        if (saw_str && saw_pair)
            throw std::runtime_error("cogview4 BPE merges must not mix string and pair formats");
        const auto it_l = base_vocab_.find(left);
        const auto it_r = base_vocab_.find(right);
        const auto it_m = base_vocab_.find(left + right);
        if (it_l == base_vocab_.end() || it_r == base_vocab_.end() || it_m == base_vocab_.end())
            throw std::runtime_error("cogview4 BPE merge references token outside base vocab");
        const std::uint64_t key = pack_pair(it_l->second, it_r->second);
        merges_[key] = std::make_pair(rank, it_m->second);
        ++rank;
    }

    if (!root.contains("added_tokens") || !root.at("added_tokens").is_array())
        throw std::runtime_error("cogview4 tokenizer.json added_tokens must be an array");
    std::unordered_set<std::string> seen_added_contents;
    for (const auto& entry : root.at("added_tokens")) {
        if (!entry.is_object() || !entry.contains("content") || !entry.at("content").is_string())
            throw std::runtime_error("cogview4 added_tokens entry missing string content");
        const auto content = entry.at("content").get<std::string>();
        if (content.empty())
            throw std::runtime_error("cogview4 added_tokens entry has empty content");
        if (!seen_added_contents.insert(content).second)
            throw std::runtime_error("cogview4 duplicate added token content");
        const std::int32_t id = parse_strict_id(entry.at("id"), vocab_limit, "added_tokens");
        for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
            if (!entry.contains(flag) || !entry.at(flag).is_boolean() ||
                entry.at(flag).get<bool>() != false) {
                throw std::runtime_error(std::string("cogview4 added token flag must be false: ") +
                                         flag);
            }
        }
        if (!entry.contains("special") || !entry.at("special").is_boolean())
            throw std::runtime_error("cogview4 added token special must be boolean");
        const auto existing = all_tokens_.find(content);
        if (existing != all_tokens_.end()) {
            if (existing->second != id)
                throw std::runtime_error("cogview4 added token id conflicts with vocab id");
        } else {
            if (!seen_ids.insert(id).second)
                throw std::runtime_error("cogview4 added token duplicates existing id");
            all_tokens_.emplace(content, id);
        }
        added_tokens_.push_back({content, id});
    }

    std::int32_t max_id = -1;
    for (const auto id : seen_ids)
        max_id = std::max(max_id, id);
    if (static_cast<std::size_t>(max_id + 1) != seen_ids.size())
        throw std::runtime_error("cogview4 combined tokenizer ids must be contiguous from 0");
    total_vocab_size_ = max_id + 1;

    if (root.contains("post_processor") && !root.at("post_processor").is_null()) {
        const auto& pp = root.at("post_processor");
        if (!pp.is_object())
            throw std::runtime_error("cogview4 tokenizer.json post_processor must be an object");
        const auto pp_type = pp.value("type", std::string{});
        if (pp_type == "ByteLevel") {
            // Offset-only post-processor; inserts no special tokens.
        } else if (pp_type == "TemplateProcessing") {
            parse_template_processing(pp, all_tokens_, vocab_limit, prefix_token_ids_,
                                      suffix_token_ids_);
        } else if (pp_type == "Sequence") {
            if (!pp.contains("processors") || !pp.at("processors").is_array() ||
                pp.at("processors").empty()) {
                throw std::runtime_error(
                    "cogview4 tokenizer.json post_processor Sequence missing processors array");
            }
            bool saw_tp = false;
            for (const auto& step : pp.at("processors")) {
                if (!step.is_object())
                    throw std::runtime_error("cogview4 post_processor step must be an object");
                const auto stype = step.value("type", std::string{});
                if (stype == "ByteLevel")
                    continue;
                if (stype == "TemplateProcessing") {
                    if (saw_tp) {
                        throw std::runtime_error(
                            "cogview4 post_processor Sequence has multiple TemplateProcessing");
                    }
                    parse_template_processing(step, all_tokens_, vocab_limit, prefix_token_ids_,
                                              suffix_token_ids_);
                    saw_tp = true;
                } else {
                    throw std::runtime_error(
                        "cogview4 tokenizer.json post_processor has unsupported step: " + stype);
                }
            }
        } else {
            throw std::runtime_error("cogview4 tokenizer.json has unsupported post_processor: " +
                                     pp_type);
        }
    }

    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  return a.content.size() > b.content.size();
              });
}

std::int32_t GlmBpeTokenizer::token_id(std::string_view token) const {
    const auto it = all_tokens_.find(std::string(token));
    if (it == all_tokens_.end())
        throw std::invalid_argument("cogview4 unknown token: " + std::string(token));
    return it->second;
}

void GlmBpeTokenizer::encode_bpe_piece(std::string_view piece, std::vector<std::int32_t>& out,
                                       std::size_t max_tokens) const {
    if (piece.empty() || out.size() >= max_tokens)
        return;
    if (piece.size() > kMaxPieceBytes ||
        piece.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("cogview4 pre-tokenized piece exceeds size limit");
    }

    std::string mapped;
    mapped.reserve(piece.size() * 2);
    std::vector<std::int32_t> sym;
    sym.reserve(piece.size());
    for (const unsigned char ch : piece) {
        mapped.append(byte_to_unicode_[ch]);
        sym.push_back(byte_token_ids_[ch]);
    }

    if (ignore_merges_) {
        const auto direct = base_vocab_.find(mapped);
        if (direct != base_vocab_.end()) {
            out.push_back(direct->second);
            return;
        }
    }

    const std::size_t n = sym.size();
    if (n == 1) {
        out.push_back(sym[0]);
        return;
    }

    std::vector<int> prev(n);
    std::vector<int> next(n);
    std::vector<std::uint8_t> alive(n, 1);
    for (std::size_t i = 0; i < n; ++i) {
        prev[i] = static_cast<int>(i) - 1;
        next[i] = (i + 1 < n) ? static_cast<int>(i + 1) : -1;
    }

    struct Candidate {
        std::int32_t rank;
        int left_idx;
        std::int32_t left_sym;
        std::int32_t right_sym;
        std::int32_t merged_sym;
        bool operator>(const Candidate& o) const noexcept {
            return rank != o.rank ? rank > o.rank : left_idx > o.left_idx;
        }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;

    auto push_pair = [&](int i) {
        if (i < 0 || !alive[static_cast<std::size_t>(i)])
            return;
        const int r = next[static_cast<std::size_t>(i)];
        if (r < 0 || !alive[static_cast<std::size_t>(r)])
            return;
        const auto it = merges_.find(
            pack_pair(sym[static_cast<std::size_t>(i)], sym[static_cast<std::size_t>(r)]));
        if (it != merges_.end()) {
            pq.push({it->second.first, i, sym[static_cast<std::size_t>(i)],
                     sym[static_cast<std::size_t>(r)], it->second.second});
        }
    };

    for (std::size_t i = 0; i + 1 < n; ++i)
        push_pair(static_cast<int>(i));

    while (!pq.empty()) {
        const Candidate top = pq.top();
        pq.pop();
        const int l = top.left_idx;
        if (!alive[static_cast<std::size_t>(l)])
            continue;
        const int r = next[static_cast<std::size_t>(l)];
        if (r < 0 || !alive[static_cast<std::size_t>(r)])
            continue;
        if (sym[static_cast<std::size_t>(l)] != top.left_sym ||
            sym[static_cast<std::size_t>(r)] != top.right_sym) {
            continue;
        }
        sym[static_cast<std::size_t>(l)] = top.merged_sym;
        alive[static_cast<std::size_t>(r)] = 0;
        const int rr = next[static_cast<std::size_t>(r)];
        next[static_cast<std::size_t>(l)] = rr;
        if (rr >= 0)
            prev[static_cast<std::size_t>(rr)] = l;
        push_pair(prev[static_cast<std::size_t>(l)]);
        push_pair(l);
    }

    for (int cur = 0; cur >= 0 && out.size() < max_tokens;
         cur = next[static_cast<std::size_t>(cur)]) {
        out.push_back(sym[static_cast<std::size_t>(cur)]);
    }
}

std::size_t GlmBpeTokenizer::encode_plain(std::string_view text, std::vector<std::int32_t>& out,
                                          std::size_t max_tokens, std::size_t start_limit) const {
    if (text.empty() || out.size() >= max_tokens || start_limit == 0)
        return 0;

    std::size_t byte_pos = 0;
    const std::size_t total = text.size();
    auto peek_cp = [&](std::size_t p, std::size_t& after) -> std::uint32_t {
        after = p;
        return next_codepoint(text, after);
    };
    auto is_punct_or_sym = [](std::uint32_t cp) {
        return !is_space(cp) && !is_letter(cp) && !is_number(cp);
    };

    while (byte_pos < total && byte_pos < start_limit && out.size() < max_tokens) {
        const std::size_t piece_start = byte_pos;
        std::size_t p1 = 0;
        const std::uint32_t c0 = peek_cp(byte_pos, p1);
        std::size_t piece_end = p1;

        auto checked_advance = [&](std::size_t next_p) {
            if (next_p - piece_start > kMaxPieceBytes)
                throw std::invalid_argument("cogview4 pre-tokenized piece exceeds size limit");
            piece_end = next_p;
        };

        bool matched = false;
        if (c0 == '\'' && p1 < total) {
            std::size_t p2 = 0;
            const std::uint32_t f1 = ascii_lower(peek_cp(p1, p2));
            if (p2 < total) {
                std::size_t p3 = 0;
                const std::uint32_t f2 = ascii_lower(peek_cp(p2, p3));
                if ((f1 == 'r' && f2 == 'e') || (f1 == 'v' && f2 == 'e') ||
                    (f1 == 'l' && f2 == 'l')) {
                    checked_advance(p3);
                    matched = true;
                }
            }
            if (!matched && (f1 == 's' || f1 == 't' || f1 == 'm' || f1 == 'd')) {
                checked_advance(p2);
                matched = true;
            }
        }
        if (!matched && is_letter(c0)) {
            std::size_t cur = p1;
            while (cur < total) {
                std::size_t nxt = 0;
                if (!is_letter(peek_cp(cur, nxt)))
                    break;
                checked_advance(nxt);
                cur = nxt;
            }
            matched = true;
        }
        if (!matched && !is_newline(c0) && !is_number(c0) && p1 < total) {
            std::size_t p2 = 0;
            if (is_letter(peek_cp(p1, p2))) {
                checked_advance(p2);
                std::size_t cur = p2;
                while (cur < total) {
                    std::size_t nxt = 0;
                    if (!is_letter(peek_cp(cur, nxt)))
                        break;
                    checked_advance(nxt);
                    cur = nxt;
                }
                matched = true;
            }
        }
        if (!matched && is_number(c0)) {
            std::size_t cur = p1;
            for (int k = 1; k < 3 && cur < total; ++k) {
                std::size_t nxt = 0;
                if (!is_number(peek_cp(cur, nxt)))
                    break;
                checked_advance(nxt);
                cur = nxt;
            }
            matched = true;
        }
        if (!matched) {
            std::size_t start_sym = 0;
            bool ok = false;
            if (is_punct_or_sym(c0)) {
                start_sym = p1;
                ok = true;
            } else if (c0 == ' ' && p1 < total) {
                std::size_t p2 = 0;
                if (is_punct_or_sym(peek_cp(p1, p2))) {
                    checked_advance(p2);
                    start_sym = p2;
                    ok = true;
                }
            }
            if (ok) {
                std::size_t cur = start_sym;
                while (cur < total) {
                    std::size_t nxt = 0;
                    if (!is_punct_or_sym(peek_cp(cur, nxt)))
                        break;
                    checked_advance(nxt);
                    cur = nxt;
                }
                while (cur < total) {
                    std::size_t nxt = 0;
                    if (!is_newline(peek_cp(cur, nxt)))
                        break;
                    checked_advance(nxt);
                    cur = nxt;
                }
                matched = true;
            }
        }
        if (!matched && is_space(c0)) {
            std::size_t cur = piece_start;
            std::size_t prev_end = piece_start;
            std::size_t last_nl_end = std::string_view::npos;
            std::size_t ws_count = 0;
            while (cur < total) {
                std::size_t nxt = 0;
                const std::uint32_t cp = peek_cp(cur, nxt);
                if (!is_space(cp))
                    break;
                if (nxt - piece_start > kMaxPieceBytes)
                    throw std::invalid_argument("cogview4 pre-tokenized piece exceeds size limit");
                if (is_newline(cp))
                    last_nl_end = nxt;
                prev_end = cur;
                cur = nxt;
                ++ws_count;
            }
            if (last_nl_end != std::string_view::npos) {
                piece_end = last_nl_end;
            } else if (cur == total || ws_count <= 1) {
                piece_end = cur;
            } else {
                piece_end = prev_end;
            }
        }

        encode_bpe_piece(text.substr(piece_start, piece_end - piece_start), out, max_tokens);
        byte_pos = piece_end;
    }
    return byte_pos;
}

std::vector<std::int32_t> GlmBpeTokenizer::encode_raw_truncated(std::string_view text,
                                                                std::size_t max_tokens) const {
    std::vector<std::int32_t> ids;
    if (text.empty() || max_tokens == 0)
        return ids;

    const std::size_t max_added_len =
        added_tokens_.empty() ? 0u : added_tokens_.front().content.size();
    const std::size_t safe_horizon = 2u * kMaxPieceBytes;
    const std::size_t window_span = safe_horizon + max_added_len;

    std::size_t pos = 0;
    while (pos < text.size() && ids.size() < max_tokens) {
        const std::size_t rem = text.size() - pos;
        const std::string_view window = text.substr(pos, std::min(rem, window_span));

        std::size_t best_rel = std::string_view::npos;
        const AddedToken* best_tok = nullptr;
        for (const auto& tok : added_tokens_) {
            const std::size_t rel = window.find(tok.content);
            if (rel == std::string_view::npos)
                continue;
            if (rel < best_rel || (rel == best_rel && best_tok != nullptr &&
                                   tok.content.size() > best_tok->content.size())) {
                best_rel = rel;
                best_tok = &tok;
                if (best_rel == 0)
                    break;
            }
        }

        if (best_tok != nullptr && (rem <= window_span || best_rel < safe_horizon)) {
            if (best_rel > 0)
                (void)encode_plain(text.substr(pos, best_rel), ids, max_tokens, best_rel);
            if (ids.size() < max_tokens)
                ids.push_back(best_tok->id);
            pos += best_rel + best_tok->content.size();
            continue;
        }

        if (rem <= window_span) {
            (void)encode_plain(text.substr(pos), ids, max_tokens, rem);
            break;
        }

        // No added token starts in [pos, pos + 2 * kMaxPieceBytes), so every Split piece
        // starting in [pos, pos + kMaxPieceBytes) ends strictly before any added token.
        const std::size_t consumed =
            encode_plain(text.substr(pos), ids, max_tokens, kMaxPieceBytes);
        if (consumed == 0)
            break;
        pos += consumed;
    }
    return ids;
}

std::vector<std::int32_t> GlmBpeTokenizer::encode_prompt_padded(std::string_view text,
                                                                std::size_t max_sequence_length,
                                                                std::int32_t pad_token_id,
                                                                std::size_t pad_multiple) const {
    if (pad_multiple == 0)
        throw std::invalid_argument("cogview4 pad_multiple must be positive");
    const std::size_t fixed_tokens = prefix_token_ids_.size() + suffix_token_ids_.size();
    if (max_sequence_length < fixed_tokens || max_sequence_length == 0) {
        throw std::invalid_argument(
            "cogview4 max_sequence_length is smaller than template special token count");
    }

    const std::size_t body_budget = max_sequence_length - fixed_tokens;
    const auto body = encode_raw_truncated(text, body_budget);

    const std::size_t current_len = fixed_tokens + body.size();
    const std::size_t pad_len =
        (current_len == 0) ? pad_multiple
                           : ((pad_multiple - (current_len % pad_multiple)) % pad_multiple);

    std::vector<std::int32_t> out;
    out.reserve(pad_len + current_len);
    out.insert(out.end(), pad_len, pad_token_id);
    out.insert(out.end(), prefix_token_ids_.begin(), prefix_token_ids_.end());
    out.insert(out.end(), body.begin(), body.end());
    out.insert(out.end(), suffix_token_ids_.begin(), suffix_token_ids_.end());
    return out;
}

} // namespace trtmc::cogview4

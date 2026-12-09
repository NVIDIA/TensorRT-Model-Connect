/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/neomme/runtime/tokenizer.h"

#include "families/neomme/runtime/digits_table.h"
#include "families/neomme/runtime/strict_json.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace trtmc::neomme {

namespace {

std::uint64_t pack_pair(std::int32_t left, std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

void encode_utf8_cp(char32_t cp, std::string& out) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

struct ByteLevelTables {
    std::array<std::string, 256> byte_to_symbol;
    std::unordered_map<char32_t, std::uint8_t> cp_to_byte;
};

const ByteLevelTables& byte_level_tables() {
    static const ByteLevelTables tables = [] {
        ByteLevelTables t;
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b)
            direct[static_cast<std::size_t>(b)] = true;
        for (int b = 0xA1; b <= 0xAC; ++b)
            direct[static_cast<std::size_t>(b)] = true;
        for (int b = 0xAE; b <= 0xFF; ++b)
            direct[static_cast<std::size_t>(b)] = true;

        char32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            const char32_t cp =
                direct[static_cast<std::size_t>(b)] ? static_cast<char32_t>(b) : (256U + extra++);
            std::string sym;
            encode_utf8_cp(cp, sym);
            t.byte_to_symbol[static_cast<std::size_t>(b)] = std::move(sym);
            t.cp_to_byte.emplace(cp, static_cast<std::uint8_t>(b));
        }
        return t;
    }();
    return tables;
}

bool decode_one_utf8_strict(std::string_view s, std::size_t pos, char32_t& out_cp,
                            std::size_t& out_next) {
    if (pos >= s.size())
        return false;
    const auto b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80U) {
        out_cp = b0;
        out_next = pos + 1U;
        return true;
    }
    if (b0 < 0xC2U || b0 > 0xF4U)
        return false;
    const std::size_t len = (b0 < 0xE0U) ? 2U : (b0 < 0xF0U ? 3U : 4U);
    if (pos + len > s.size())
        return false;
    const auto b1 = static_cast<unsigned char>(s[pos + 1U]);
    if ((b1 & 0xC0U) != 0x80U)
        return false;
    if (len == 2U) {
        out_cp = (static_cast<char32_t>(b0 & 0x1FU) << 6U) | static_cast<char32_t>(b1 & 0x3FU);
        out_next = pos + 2U;
        return true;
    }
    const auto b2 = static_cast<unsigned char>(s[pos + 2U]);
    if ((b2 & 0xC0U) != 0x80U)
        return false;
    if (len == 3U) {
        if ((b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 >= 0xA0U))
            return false;
        out_cp = (static_cast<char32_t>(b0 & 0x0FU) << 12U) |
                 (static_cast<char32_t>(b1 & 0x3FU) << 6U) | static_cast<char32_t>(b2 & 0x3FU);
        out_next = pos + 3U;
        return true;
    }
    const auto b3 = static_cast<unsigned char>(s[pos + 3U]);
    if ((b3 & 0xC0U) != 0x80U)
        return false;
    if ((b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 >= 0x90U))
        return false;
    out_cp = (static_cast<char32_t>(b0 & 0x07U) << 18U) |
             (static_cast<char32_t>(b1 & 0x3FU) << 12U) |
             (static_cast<char32_t>(b2 & 0x3FU) << 6U) | static_cast<char32_t>(b3 & 0x3FU);
    out_next = pos + 4U;
    return true;
}

void validate_utf8_strict(std::string_view text) {
    std::size_t pos = 0;
    while (pos < text.size()) {
        char32_t cp = 0;
        std::size_t next = 0;
        if (!decode_one_utf8_strict(text, pos, cp, next))
            throw std::invalid_argument("neomme input text is not valid UTF-8");
        pos = next;
    }
}

// WHATWG / Rust String::from_utf8_lossy replacement decoding for raw ByteLevel byte runs.
void append_utf8_lossy(const std::vector<std::uint8_t>& bytes, std::string& out) {
    static constexpr const char* kReplacement = "\xEF\xBF\xBD";
    std::size_t pos = 0;
    const std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    while (pos < bytes.size()) {
        char32_t cp = 0;
        std::size_t next = 0;
        if (decode_one_utf8_strict(sv, pos, cp, next)) {
            out.append(sv.data() + pos, next - pos);
            pos = next;
            continue;
        }
        // Advance across the maximal valid prefix of an ill-formed subsequence (WHATWG).
        const auto b0 = bytes[pos];
        std::size_t step = 1U;
        if (b0 >= 0xE0U && b0 <= 0xEFU && pos + 1U < bytes.size()) {
            const auto b1 = bytes[pos + 1U];
            const bool ok1 = (b0 == 0xE0U)   ? (b1 >= 0xA0U && b1 <= 0xBFU)
                             : (b0 == 0xEDU) ? (b1 >= 0x80U && b1 <= 0x9FU)
                                             : (b1 >= 0x80U && b1 <= 0xBFU);
            if (ok1)
                step = 2U;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U && pos + 1U < bytes.size()) {
            const auto b1 = bytes[pos + 1U];
            const bool ok1 = (b0 == 0xF0U)   ? (b1 >= 0x90U && b1 <= 0xBFU)
                             : (b0 == 0xF4U) ? (b1 >= 0x80U && b1 <= 0x8FU)
                                             : (b1 >= 0x80U && b1 <= 0xBFU);
            if (ok1) {
                step = 2U;
                if (pos + 2U < bytes.size() && (bytes[pos + 2U] & 0xC0U) == 0x80U)
                    step = 3U;
            }
        }
        out.append(kReplacement);
        pos += step;
    }
}

} // namespace

NeoMMETokenizer NeoMMETokenizer::from_json_bytes(const char* data, std::size_t size) {
    const auto root = parse_strict_json_object(data, size, "neomme tokenizer.json");
    if (require_json_string(root, "version", "neomme tokenizer.json") != "1.0")
        throw std::runtime_error("neomme tokenizer.json version must be 1.0");
    if (root.contains("normalizer") && !root.at("normalizer").is_null())
        throw std::runtime_error("neomme tokenizer.json normalizer must be null");
    if (root.contains("truncation") && !root.at("truncation").is_null())
        throw std::runtime_error("neomme tokenizer.json truncation must be null");
    if (root.contains("padding") && !root.at("padding").is_null())
        throw std::runtime_error("neomme tokenizer.json padding must be null");

    if (!root.contains("pre_tokenizer") || !root.at("pre_tokenizer").is_object())
        throw std::runtime_error("neomme tokenizer.json missing pre_tokenizer");
    const auto& pre = root.at("pre_tokenizer");
    if (require_json_string(pre, "type", "pre_tokenizer") != "Sequence" ||
        !pre.contains("pretokenizers") || !pre.at("pretokenizers").is_array() ||
        pre.at("pretokenizers").size() != 2U) {
        throw std::runtime_error("neomme pre_tokenizer must be Sequence([Digits, ByteLevel])");
    }
    const auto& s0 = pre.at("pretokenizers")[0];
    const auto& s1 = pre.at("pretokenizers")[1];
    if (!s0.is_object() || require_json_string(s0, "type", "pre_tokenizer[0]") != "Digits" ||
        !require_json_bool(s0, "individual_digits", "pre_tokenizer[0]")) {
        throw std::runtime_error("neomme pre_tokenizer[0] must be Digits(individual_digits=true)");
    }
    if (!s1.is_object() || require_json_string(s1, "type", "pre_tokenizer[1]") != "ByteLevel" ||
        require_json_bool(s1, "add_prefix_space", "pre_tokenizer[1]") ||
        require_json_bool(s1, "use_regex", "pre_tokenizer[1]") || !s1.contains("trim_offsets") ||
        !s1.at("trim_offsets").is_boolean()) {
        throw std::runtime_error(
            "neomme pre_tokenizer[1] must be ByteLevel(add_prefix_space=false, use_regex=false)");
    }

    if (!root.contains("decoder") || !root.at("decoder").is_object() ||
        require_json_string(root.at("decoder"), "type", "decoder") != "ByteLevel" ||
        !root.at("decoder").contains("add_prefix_space") ||
        !root.at("decoder").at("add_prefix_space").is_boolean() ||
        !root.at("decoder").contains("trim_offsets") ||
        !root.at("decoder").at("trim_offsets").is_boolean() ||
        !root.at("decoder").contains("use_regex") ||
        !root.at("decoder").at("use_regex").is_boolean()) {
        throw std::runtime_error(
            "neomme tokenizer.json requires ByteLevel decoder with boolean flags");
    }

    if (root.contains("post_processor") && !root.at("post_processor").is_null()) {
        const auto& post = root.at("post_processor");
        const nlohmann::json expected_single =
            nlohmann::json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}});
        if (!post.is_object() ||
            require_json_string(post, "type", "post_processor") != "TemplateProcessing" ||
            !post.contains("single") || post.at("single") != expected_single ||
            !post.contains("pair") || !post.at("pair").is_array() ||
            !post.contains("special_tokens") || !post.at("special_tokens").is_object() ||
            !post.at("special_tokens").empty()) {
            throw std::runtime_error("neomme post_processor must keep single Sequence(A) unframed");
        }
    }

    if (!root.contains("model") || !root.at("model").is_object())
        throw std::runtime_error("neomme tokenizer.json missing model");
    const auto& model = root.at("model");
    if (require_json_string(model, "type", "tokenizer.model") != "BPE")
        throw std::runtime_error("neomme tokenizer.model must be BPE");
    if (model.contains("dropout") && !model.at("dropout").is_null())
        throw std::runtime_error("neomme tokenizer BPE dropout must be null");
    if (model.contains("continuing_subword_prefix") &&
        !model.at("continuing_subword_prefix").is_null() &&
        require_json_string(model, "continuing_subword_prefix", "tokenizer.model", true) != "") {
        throw std::runtime_error("neomme tokenizer continuing_subword_prefix unsupported");
    }
    if (model.contains("end_of_word_suffix") && !model.at("end_of_word_suffix").is_null() &&
        require_json_string(model, "end_of_word_suffix", "tokenizer.model", true) != "") {
        throw std::runtime_error("neomme tokenizer end_of_word_suffix unsupported");
    }
    if (model.contains("fuse_unk") && require_json_bool(model, "fuse_unk", "tokenizer.model"))
        throw std::runtime_error("neomme tokenizer fuse_unk must be false");
    bool byte_fallback = false;
    if (model.contains("byte_fallback")) {
        byte_fallback = require_json_bool(model, "byte_fallback", "tokenizer.model");
    }
    if (model.contains("ignore_merges") &&
        require_json_bool(model, "ignore_merges", "tokenizer.model")) {
        throw std::runtime_error("neomme tokenizer ignore_merges must be false");
    }
    std::string unk_token_str;
    bool has_unk = false;
    if (model.contains("unk_token") && !model.at("unk_token").is_null()) {
        unk_token_str = require_json_string(model, "unk_token", "tokenizer.model");
        has_unk = true;
    }
    if (!model.contains("vocab") || !model.at("vocab").is_object() || model.at("vocab").empty())
        throw std::runtime_error("neomme tokenizer.model.vocab must be non-empty");

    const auto& vocab_json = model.at("vocab");
    if (vocab_json.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::runtime_error("neomme tokenizer vocab overflows int32");
    const auto base_count = static_cast<std::int32_t>(vocab_json.size());

    NeoMMETokenizer tok;
    tok.id_to_piece_.assign(static_cast<std::size_t>(base_count), {});
    std::vector<bool> seen_base(static_cast<std::size_t>(base_count), false);

    for (auto it = vocab_json.begin(); it != vocab_json.end(); ++it) {
        const std::string& piece = it.key();
        if (piece.empty())
            throw std::runtime_error("neomme tokenizer contains empty vocab piece");
        validate_utf8_strict(piece);
        const auto& id_val = it.value();
        if (id_val.is_boolean() || !id_val.is_number_integer())
            throw std::runtime_error("neomme tokenizer vocab id must be integer");
        const auto raw_id = id_val.is_number_unsigned()
                                ? static_cast<std::int64_t>(id_val.get<std::uint64_t>())
                                : id_val.get<std::int64_t>();
        if (raw_id < 0 || raw_id >= base_count)
            throw std::runtime_error("neomme base vocab IDs must be contiguous 0..N-1");
        const auto id = static_cast<std::int32_t>(raw_id);
        if (seen_base[static_cast<std::size_t>(id)])
            throw std::runtime_error("neomme tokenizer has duplicate base vocab id");
        seen_base[static_cast<std::size_t>(id)] = true;
        tok.id_to_piece_[static_cast<std::size_t>(id)] = piece;
        tok.token_to_id_.emplace(piece, id);
    }

    const auto& bl = byte_level_tables();
    tok.byte_to_token_id_.fill(-1);
    for (std::size_t b = 0; b < 256U; ++b) {
        const auto found = tok.token_to_id_.find(bl.byte_to_symbol[b]);
        if (found != tok.token_to_id_.end()) {
            tok.byte_to_token_id_[b] = found->second;
            continue;
        }
        if (byte_fallback) {
            // Hugging Face BPE byte_fallback encodes the UTF-8 bytes of the ByteLevel symbol
            // (e.g. missing 'č' = U+010D -> UTF-8 0xC4 0x8D -> ["<0xC4>", "<0x8D>"]).
            const std::string& sym = bl.byte_to_symbol[b];
            std::vector<std::int32_t> fb_seq;
            bool all_found = !sym.empty();
            for (const char ch : sym) {
                char hex_buf[8];
                std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>",
                              static_cast<unsigned>(static_cast<unsigned char>(ch)));
                const auto fb_it = tok.token_to_id_.find(hex_buf);
                if (fb_it == tok.token_to_id_.end()) {
                    all_found = false;
                    break;
                }
                fb_seq.push_back(fb_it->second);
            }
            if (all_found) {
                tok.byte_to_fallback_ids_[b] = std::move(fb_seq);
                continue;
            }
        }
        const bool required_byte = (b == 0x09U || b == 0x0AU || (b >= 0x20U && b <= 0x7EU) ||
                                    (b >= 0x80U && b <= 0xBFU) || (b >= 0xC2U && b <= 0xF4U));
        if (required_byte)
            throw std::runtime_error(
                "neomme tokenizer is missing a required UTF-8 ByteLevel token");
    }
    if (has_unk) {
        const auto unk_it = tok.token_to_id_.find(unk_token_str);
        if (unk_it == tok.token_to_id_.end())
            throw std::runtime_error("neomme tokenizer unk_token missing from model.vocab");
        tok.unk_token_id_ = unk_it->second;
    }

    tok.id_is_added_.assign(static_cast<std::size_t>(base_count), false);
    tok.id_is_special_.assign(static_cast<std::size_t>(base_count), false);

    std::unordered_set<std::string> added_set;
    if (root.contains("added_tokens")) {
        if (!root.at("added_tokens").is_array())
            throw std::runtime_error("neomme added_tokens must be an array");
        for (const auto& entry : root.at("added_tokens")) {
            if (!entry.is_object())
                throw std::runtime_error("neomme added_tokens entry must be an object");
            const std::string content = require_json_string(entry, "content", "added_token");
            validate_utf8_strict(content);
            const std::int32_t aid = require_json_int32(
                entry, "id", 0, std::numeric_limits<std::int32_t>::max(), "added_token");
            const bool single_word = require_json_bool(entry, "single_word", "added_token");
            const bool lstrip = require_json_bool(entry, "lstrip", "added_token");
            const bool rstrip = require_json_bool(entry, "rstrip", "added_token");
            const bool normalized = require_json_bool(entry, "normalized", "added_token");
            const bool special = require_json_bool(entry, "special", "added_token");
            if (single_word || lstrip || rstrip || normalized)
                throw std::runtime_error(
                    "neomme added_token stripping/normalized flags unsupported");
            if (!added_set.insert(content).second)
                throw std::runtime_error("neomme duplicate added_token: " + content);

            const auto existing = tok.token_to_id_.find(content);
            if (existing != tok.token_to_id_.end()) {
                if (existing->second != aid)
                    throw std::runtime_error("neomme added_token id disagrees with model.vocab");
            } else {
                const auto expected_next = static_cast<std::int32_t>(tok.id_to_piece_.size());
                if (aid != expected_next)
                    throw std::runtime_error("neomme added_token IDs must stay contiguous");
                tok.token_to_id_.emplace(content, aid);
                tok.id_to_piece_.push_back(content);
                tok.id_is_added_.push_back(false);
                tok.id_is_special_.push_back(false);
            }
            tok.id_is_added_[static_cast<std::size_t>(aid)] = true;
            tok.id_is_special_[static_cast<std::size_t>(aid)] = special;
            const auto first_byte = static_cast<unsigned char>(content[0]);
            tok.added_by_first_byte_[first_byte].push_back({content, aid, special});
        }
    }
    for (auto& bucket : tok.added_by_first_byte_) {
        std::sort(bucket.begin(), bucket.end(), [](const AddedEntry& a, const AddedEntry& b) {
            return a.content.size() > b.content.size();
        });
    }

    // Precompute raw ByteLevel byte expansions for non-added tokens.
    tok.id_to_raw_bytes_.resize(tok.id_to_piece_.size());
    tok.max_base_token_bytes_ = 1U;
    tok.max_token_bytes_ = 1U;
    for (std::size_t id = 0; id < tok.id_to_piece_.size(); ++id) {
        if (tok.id_is_added_[id]) {
            tok.max_token_bytes_ = std::max(tok.max_token_bytes_, tok.id_to_piece_[id].size());
            continue;
        }
        const std::string& piece = tok.id_to_piece_[id];
        std::vector<std::uint8_t> raw;
        std::size_t pos = 0;
        while (pos < piece.size()) {
            char32_t cp = 0;
            std::size_t next = 0;
            if (!decode_one_utf8_strict(piece, pos, cp, next))
                throw std::runtime_error("neomme vocab piece has invalid UTF-8");
            const auto b_it = bl.cp_to_byte.find(cp);
            if (b_it == bl.cp_to_byte.end())
                throw std::runtime_error(
                    "neomme non-added vocab piece contains non-ByteLevel char");
            raw.push_back(b_it->second);
            pos = next;
        }
        tok.max_base_token_bytes_ = std::max(tok.max_base_token_bytes_, raw.size());
        tok.max_token_bytes_ = std::max(tok.max_token_bytes_, raw.size());
        tok.id_to_raw_bytes_[id] = std::move(raw);
    }

    if (!model.contains("merges") || !model.at("merges").is_array())
        throw std::runtime_error("neomme tokenizer.model.merges must be an array");
    const auto& merges_json = model.at("merges");
    int format_kind = 0; // 1 = string, 2 = pair
    std::uint32_t rank = 0;
    for (std::size_t idx = 0; idx < merges_json.size(); ++idx) {
        const auto& item = merges_json[idx];
        std::string left;
        std::string right;
        if (item.is_string()) {
            const auto line = item.get<std::string>();
            if (idx == 0 && line.rfind("#version", 0) == 0)
                continue;
            if (format_kind == 2)
                throw std::runtime_error("neomme mixed string and pair merge formats");
            format_kind = 1;
            const auto sp = line.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size() ||
                line.find(' ', sp + 1) != std::string::npos) {
                throw std::runtime_error("neomme invalid string merge rule");
            }
            left = line.substr(0, sp);
            right = line.substr(sp + 1);
        } else if (item.is_array()) {
            if (format_kind == 1)
                throw std::runtime_error("neomme mixed string and pair merge formats");
            format_kind = 2;
            if (item.size() != 2U || !item[0].is_string() || !item[1].is_string())
                throw std::runtime_error("neomme invalid pair merge rule");
            left = item[0].get<std::string>();
            right = item[1].get<std::string>();
            if (left.empty() || right.empty())
                throw std::runtime_error("neomme empty operand in pair merge rule");
        } else {
            throw std::runtime_error("neomme unsupported merge rule element");
        }

        const auto it_l = tok.token_to_id_.find(left);
        const auto it_r = tok.token_to_id_.find(right);
        const std::string merged = left + right;
        const auto it_m = tok.token_to_id_.find(merged);
        if (it_l == tok.token_to_id_.end() || it_r == tok.token_to_id_.end() ||
            it_m == tok.token_to_id_.end() || it_l->second >= base_count ||
            it_r->second >= base_count || it_m->second >= base_count) {
            throw std::runtime_error("neomme merge rule references missing base vocab token");
        }
        if (tok.id_is_added_[static_cast<std::size_t>(it_l->second)] ||
            tok.id_is_added_[static_cast<std::size_t>(it_r->second)] ||
            tok.id_is_added_[static_cast<std::size_t>(it_m->second)]) {
            throw std::runtime_error("neomme merge rule references an added token");
        }
        const auto key = pack_pair(it_l->second, it_r->second);
        if (!tok.merges_.emplace(key, MergeResult{rank, it_m->second}).second)
            throw std::runtime_error("neomme duplicate merge pair in tokenizer.json");
        ++rank;
    }

    return tok;
}

std::int32_t NeoMMETokenizer::token_id(std::string_view token) const {
    const auto it = token_to_id_.find(std::string(token));
    if (it == token_to_id_.end())
        throw std::runtime_error("neomme tokenizer missing token: " + std::string(token));
    return it->second;
}

std::vector<EncodedToken> NeoMMETokenizer::bpe_chunk(std::string_view full_text,
                                                     std::size_t chunk_begin,
                                                     std::size_t chunk_end) const {
    const std::size_t byte_len = chunk_end - chunk_begin;
    if (byte_len == 0)
        return {};

    struct Node {
        std::int32_t id{0};
        std::size_t norm_begin{0};
        std::size_t norm_end{0};
        std::int32_t prev{-1};
        std::int32_t next{-1};
        std::uint32_t version{0};
        bool alive{true};
    };

    const auto& bl = byte_level_tables();
    std::vector<std::pair<std::uint64_t, std::uint64_t>> norm_align;
    norm_align.reserve(byte_len * 2U);
    std::vector<Node> nodes;
    nodes.reserve(byte_len);

    // Build NormalizedString alignment table across all ByteLevel symbols in [chunk_begin,
    // chunk_end), and advance norm_cursor only for symbols retained by BPE so offsets match
    // Hugging Face tokenizers even when an unmapped control byte (e.g. '\r' with unk_token=null)
    // is dropped.
    std::size_t norm_cursor = 0;
    std::size_t pos = chunk_begin;
    while (pos < chunk_end) {
        char32_t cp = 0;
        std::size_t next = 0;
        if (!decode_one_utf8_strict(full_text, pos, cp, next) || next > chunk_end)
            throw std::invalid_argument("neomme internal UTF-8 boundary error");
        for (std::size_t b = pos; b < next; ++b) {
            const auto u8 = static_cast<unsigned char>(full_text[b]);
            const std::string& sym = bl.byte_to_symbol[u8];
            const std::size_t sym_len = sym.size();
            for (std::size_t s = 0; s < sym_len; ++s) {
                norm_align.emplace_back(static_cast<std::uint64_t>(pos),
                                        static_cast<std::uint64_t>(next));
            }
            const std::int32_t direct_id = byte_to_token_id_[u8];
            if (direct_id >= 0) {
                const auto idx = static_cast<std::int32_t>(nodes.size());
                nodes.push_back(
                    Node{direct_id, norm_cursor, norm_cursor + sym_len, idx - 1, idx + 1, 0, true});
                norm_cursor += sym_len;
                continue;
            }
            const auto& fb_seq = byte_to_fallback_ids_[u8];
            if (!fb_seq.empty()) {
                for (const std::int32_t fb_id : fb_seq) {
                    const auto idx = static_cast<std::int32_t>(nodes.size());
                    nodes.push_back(
                        Node{fb_id, norm_cursor, norm_cursor + 1U, idx - 1, idx + 1, 0, true});
                    norm_cursor += 1U;
                }
                continue;
            }
            if (unk_token_id_ >= 0) {
                const auto idx = static_cast<std::int32_t>(nodes.size());
                nodes.push_back(Node{unk_token_id_, norm_cursor, norm_cursor + sym_len, idx - 1,
                                     idx + 1, 0, true});
                norm_cursor += sym_len;
            }
        }
        pos = next;
    }
    if (nodes.empty())
        return {};
    nodes.back().next = -1;

    const auto to_encoded = [&](const Node& n) -> EncodedToken {
        return {n.id, norm_align[n.norm_begin].first, norm_align[n.norm_end - 1U].second};
    };

    if (nodes.size() == 1U || merges_.empty()) {
        std::vector<EncodedToken> unmerged;
        unmerged.reserve(nodes.size());
        for (const auto& n : nodes)
            unmerged.push_back(to_encoded(n));
        return unmerged;
    }

    struct HeapItem {
        std::uint32_t rank;
        std::int32_t left_idx;
        std::int32_t right_idx;
        std::uint32_t left_ver;
        std::uint32_t right_ver;
        std::int32_t merged_id;

        bool operator>(const HeapItem& other) const noexcept {
            if (rank != other.rank)
                return rank > other.rank;
            return left_idx > other.left_idx;
        }
    };

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    const auto push_if_mergeable = [&](std::int32_t l_idx) {
        if (l_idx < 0)
            return;
        const auto& l = nodes[static_cast<std::size_t>(l_idx)];
        if (!l.alive || l.next < 0)
            return;
        const auto r_idx = l.next;
        const auto& r = nodes[static_cast<std::size_t>(r_idx)];
        if (!r.alive)
            return;
        const auto found = merges_.find(pack_pair(l.id, r.id));
        if (found != merges_.end()) {
            pq.push(HeapItem{found->second.rank, l_idx, r_idx, l.version, r.version,
                             found->second.merged_id});
        }
    };

    for (std::size_t i = 0; i + 1U < nodes.size(); ++i)
        push_if_mergeable(static_cast<std::int32_t>(i));

    while (!pq.empty()) {
        const HeapItem item = pq.top();
        pq.pop();
        auto& left = nodes[static_cast<std::size_t>(item.left_idx)];
        auto& right = nodes[static_cast<std::size_t>(item.right_idx)];
        if (!left.alive || !right.alive || left.next != item.right_idx ||
            left.version != item.left_ver || right.version != item.right_ver) {
            continue;
        }
        left.id = item.merged_id;
        left.norm_end = std::max(left.norm_end, right.norm_end);
        left.next = right.next;
        ++left.version;
        right.alive = false;
        if (left.next >= 0)
            nodes[static_cast<std::size_t>(left.next)].prev = item.left_idx;

        push_if_mergeable(left.prev);
        push_if_mergeable(item.left_idx);
    }

    std::vector<EncodedToken> result;
    for (std::int32_t cur = 0; cur >= 0; cur = nodes[static_cast<std::size_t>(cur)].next) {
        const auto& n = nodes[static_cast<std::size_t>(cur)];
        if (n.alive)
            result.push_back(to_encoded(n));
    }
    return result;
}

std::vector<EncodedToken> NeoMMETokenizer::encode_plain_span(std::string_view full_text,
                                                             std::size_t span_begin,
                                                             std::size_t span_end,
                                                             std::size_t remaining_budget) const {
    std::vector<EncodedToken> out;
    std::size_t pos = span_begin;
    while (pos < span_end) {
        char32_t cp = 0;
        std::size_t next = 0;
        if (!decode_one_utf8_strict(full_text, pos, cp, next) || next > span_end)
            throw std::invalid_argument("neomme input text is not valid UTF-8");

        std::size_t chunk_end = next;
        if (!is_unicode_numeric(cp)) {
            // Non-numeric characters stay grouped until the next numeric scalar.
            while (chunk_end < span_end) {
                char32_t cp2 = 0;
                std::size_t next2 = 0;
                if (!decode_one_utf8_strict(full_text, chunk_end, cp2, next2) || next2 > span_end)
                    throw std::invalid_argument("neomme input text is not valid UTF-8");
                if (is_unicode_numeric(cp2))
                    break;
                chunk_end = next2;
            }
        }
        // Bound chunk bytes before allocating BPE nodes: each token consumes <= chunk bytes,
        // and even maximal merges emit >= 1 token per chunk, while an enormous single chunk
        // (> remaining_budget * 64 bytes of worst-case token length) is processed in bounded slices
        // only up to a hard byte cap so malformed multi-megabyte inputs cannot exhaust memory.
        constexpr std::size_t kMaxChunkNodeBytes = 1ULL * 1024ULL * 1024ULL;
        if ((chunk_end - pos) > kMaxChunkNodeBytes)
            throw std::invalid_argument("neomme plain span exceeds working memory cap");
        std::size_t min_emitted_units = 0;
        for (std::size_t b = pos; b < chunk_end; ++b) {
            const auto u8 = static_cast<unsigned char>(full_text[b]);
            if (byte_to_token_id_[u8] >= 0 || unk_token_id_ >= 0)
                ++min_emitted_units;
            else
                min_emitted_units += byte_to_fallback_ids_[u8].size();
        }
        if (min_emitted_units > 0 &&
            (remaining_budget == 0 ||
             min_emitted_units > remaining_budget * max_base_token_bytes_)) {
            throw std::invalid_argument(
                "neomme plain span exceeds max_sequence_length token byte bound");
        }

        auto chunk_tokens = bpe_chunk(full_text, pos, chunk_end);
        if (chunk_tokens.size() > remaining_budget)
            throw std::invalid_argument("neomme text exceeds max_sequence_length token budget");
        remaining_budget -= chunk_tokens.size();
        out.insert(out.end(), chunk_tokens.begin(), chunk_tokens.end());
        pos = chunk_end;
    }
    return out;
}

std::vector<EncodedToken> NeoMMETokenizer::encode(std::string_view text,
                                                  std::size_t max_tokens) const {
    if (text.empty())
        throw std::invalid_argument("neomme text input must not be empty");
    if (max_tokens == 0)
        throw std::invalid_argument("neomme max_tokens must be positive");
    constexpr std::size_t kMaxInputBytes = 4ULL * 1024ULL * 1024ULL;
    if (text.size() > kMaxInputBytes)
        throw std::invalid_argument("neomme text exceeds input byte limit");
    validate_utf8_strict(text);

    std::vector<EncodedToken> result;
    std::size_t plain_start = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const auto first_byte = static_cast<unsigned char>(text[pos]);
        const auto& candidates = added_by_first_byte_[first_byte];
        const AddedEntry* matched = nullptr;
        for (const auto& entry : candidates) {
            if (pos + entry.content.size() <= text.size() &&
                text.substr(pos, entry.content.size()) == entry.content) {
                matched = &entry;
                break; // sorted longest-first
            }
        }
        if (matched != nullptr) {
            if (pos > plain_start) {
                auto plain = encode_plain_span(text, plain_start, pos, max_tokens - result.size());
                result.insert(result.end(), plain.begin(), plain.end());
            }
            if (result.size() >= max_tokens)
                throw std::invalid_argument("neomme text exceeds max_sequence_length token budget");
            result.push_back({matched->id, static_cast<std::uint64_t>(pos),
                              static_cast<std::uint64_t>(pos + matched->content.size())});
            pos += matched->content.size();
            plain_start = pos;
            continue;
        }
        char32_t cp = 0;
        std::size_t next = 0;
        decode_one_utf8_strict(text, pos, cp, next);
        pos = next;
    }

    if (plain_start < text.size()) {
        auto plain = encode_plain_span(text, plain_start, text.size(), max_tokens - result.size());
        result.insert(result.end(), plain.begin(), plain.end());
    }
    if (result.empty())
        throw std::invalid_argument("neomme tokenization produced zero tokens");
    return result;
}

std::string NeoMMETokenizer::decode(Span<const std::int32_t> ids, bool skip_special_tokens) const {
    // Filter special tokens first and map each retained token through ByteLevel (falling back to
    // raw UTF-8 bytes for non-ByteLevel characters in retained added tokens), then decode UTF-8
    // once over the combined byte stream so multi-token UTF-8 sequences stay intact across skipped
    // special tokens, matching Hugging Face tokenizers ByteLevel::decode_chain.
    const auto& bl = byte_level_tables();
    std::vector<std::uint8_t> combined_bytes;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_piece_.size())
            throw std::invalid_argument("neomme decode received out-of-vocabulary token id");
        const auto idx = static_cast<std::size_t>(id);
        if (skip_special_tokens && id_is_special_[idx])
            continue;
        if (!id_is_added_[idx]) {
            const auto& raw = id_to_raw_bytes_[idx];
            combined_bytes.insert(combined_bytes.end(), raw.begin(), raw.end());
            continue;
        }
        const std::string& piece = id_to_piece_[idx];
        bool all_bytelevel = true;
        std::size_t pos = 0;
        while (pos < piece.size()) {
            char32_t cp = 0;
            std::size_t next = 0;
            decode_one_utf8_strict(piece, pos, cp, next);
            if (bl.cp_to_byte.find(cp) == bl.cp_to_byte.end()) {
                all_bytelevel = false;
                break;
            }
            pos = next;
        }
        if (all_bytelevel) {
            pos = 0;
            while (pos < piece.size()) {
                char32_t cp = 0;
                std::size_t next = 0;
                decode_one_utf8_strict(piece, pos, cp, next);
                combined_bytes.push_back(bl.cp_to_byte.at(cp));
                pos = next;
            }
        } else {
            combined_bytes.insert(combined_bytes.end(), piece.begin(), piece.end());
        }
    }
    std::string out;
    append_utf8_lossy(combined_bytes, out);
    return out;
}

} // namespace trtmc::neomme

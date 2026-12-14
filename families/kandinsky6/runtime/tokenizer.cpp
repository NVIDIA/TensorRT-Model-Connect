/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/tokenizer.h"

#include "families/kandinsky6/runtime/json_utils.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::kandinsky6 {
namespace {

constexpr std::size_t kMaxTokenizerJsonBytes = 32U * 1024U * 1024U;
constexpr std::size_t kMaxPromptBytes = 64U * 1024U;
constexpr std::string_view kQwenSplitRegex =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kClipJsonSplitRegex =
    R"(<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+)";
constexpr std::string_view kGpt2ByteLevelRegex =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";

void check_icu(UErrorCode status, const char* context) {
    if (U_FAILURE(status))
        throw std::runtime_error(std::string("ICU error in ") + context + ": " +
                                 u_errorName(status));
}

void validate_utf8(std::string_view text, std::size_t max_bytes) {
    if (text.size() > max_bytes)
        throw std::invalid_argument("Prompt exceeds maximum byte budget");
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto len = static_cast<std::int32_t>(text.size());
    std::int32_t pos = 0;
    while (pos < len) {
        UChar32 cp = 0;
        U8_NEXT(bytes, pos, len, cp);
        if (cp < 0)
            throw std::invalid_argument("Prompt contains malformed UTF-8");
    }
}

std::array<std::string, 256> make_gpt2_byte_symbols() {
    std::array<std::string, 256> out;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        icu::UnicodeString(static_cast<UChar32>(visible ? b : extra++))
            .toUTF8String(out[static_cast<std::size_t>(b)]);
    }
    return out;
}

struct MergeRule {
    int rank;
    std::int32_t merged_id;
};

struct BpeNode {
    std::int32_t id;
    int prev;
    int next;
};

struct MergeCand {
    int rank;
    int left;
    int right;
    std::int32_t merged_id;
    bool operator>(const MergeCand& o) const noexcept {
        return std::tie(rank, left) > std::tie(o.rank, o.left);
    }
};

void bpe_merge_symbols(std::vector<BpeNode>& nodes, std::int32_t vocab_stride,
                       const std::unordered_map<std::uint64_t, MergeRule>& merges,
                       std::vector<std::int32_t>& out, std::size_t max_tokens) {
    if (nodes.empty() || out.size() >= max_tokens)
        return;
    const auto pair_key = [vocab_stride](std::int32_t a, std::int32_t b) noexcept {
        return static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(vocab_stride) +
               static_cast<std::uint64_t>(b);
    };
    std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;
    const auto push_at = [&](int left) {
        if (left < 0)
            return;
        const int right = nodes[static_cast<std::size_t>(left)].next;
        if (right < 0)
            return;
        const auto it = merges.find(pair_key(nodes[static_cast<std::size_t>(left)].id,
                                             nodes[static_cast<std::size_t>(right)].id));
        if (it != merges.end())
            pq.push(MergeCand{it->second.rank, left, right, it->second.merged_id});
    };
    for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i)
        push_at(i);

    while (!pq.empty()) {
        const auto c = pq.top();
        pq.pop();
        auto& ln = nodes[static_cast<std::size_t>(c.left)];
        auto& rn = nodes[static_cast<std::size_t>(c.right)];
        if (ln.id < 0 || rn.id < 0 || ln.next != c.right)
            continue;
        const auto it = merges.find(pair_key(ln.id, rn.id));
        if (it == merges.end() || it->second.rank != c.rank)
            continue;
        ln.id = c.merged_id;
        ln.next = rn.next;
        if (ln.next >= 0)
            nodes[static_cast<std::size_t>(ln.next)].prev = c.left;
        rn.id = -1;
        push_at(ln.prev);
        push_at(c.left);
    }

    for (int idx = 0; idx >= 0 && out.size() < max_tokens;
         idx = nodes[static_cast<std::size_t>(idx)].next) {
        out.push_back(nodes[static_cast<std::size_t>(idx)].id);
    }
}

void parse_merge_list(const nlohmann::json& rules,
                      const std::unordered_map<std::string, std::int32_t>& vocab_map,
                      std::int32_t vocab_stride,
                      std::unordered_map<std::uint64_t, MergeRule>& out_merges) {
    if (!rules.is_array())
        throw std::invalid_argument("BPE merges must be an array");
    out_merges.reserve(rules.size());
    const bool pair_form = !rules.empty() && rules[0].is_array();
    int rank = 0;
    for (const auto& entry : rules) {
        std::string left;
        std::string right;
        if (pair_form) {
            if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string() ||
                !entry[1].is_string()) {
                throw std::invalid_argument("Mixed or invalid pair merge entry");
            }
            left = entry[0].get<std::string>();
            right = entry[1].get<std::string>();
        } else {
            if (!entry.is_string())
                throw std::invalid_argument("Mixed or invalid string merge entry");
            const auto& s = entry.get_ref<const std::string&>();
            if (rank == 0 && s.rfind("#version:", 0) == 0)
                continue;
            const auto sp = s.find(' ');
            if (sp == 0 || sp == std::string::npos || sp + 1 == s.size() ||
                s.find(' ', sp + 1) != std::string::npos) {
                throw std::invalid_argument("Invalid string merge format");
            }
            left = s.substr(0, sp);
            right = s.substr(sp + 1);
        }
        const auto lit = vocab_map.find(left);
        const auto rit = vocab_map.find(right);
        const auto mit = vocab_map.find(left + right);
        if (lit == vocab_map.end() || rit == vocab_map.end() || mit == vocab_map.end())
            throw std::invalid_argument("Merge rule references token outside base vocab");
        const std::uint64_t key =
            static_cast<std::uint64_t>(lit->second) * static_cast<std::uint64_t>(vocab_stride) +
            static_cast<std::uint64_t>(rit->second);
        if (!out_merges.emplace(key, MergeRule{rank++, mit->second}).second)
            throw std::invalid_argument("Duplicate BPE merge rule");
    }
}

// Qwen2.5 pre-tokenizer scanner (`kQwenSplitRegex` with ICU character categories).
namespace qwen_scan {

inline UChar32 next_cp(const char*& p, const char* end) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(p);
    const auto len = static_cast<std::int32_t>(end - p);
    std::int32_t off = 0;
    UChar32 cp = 0;
    U8_NEXT(bytes, off, len, cp);
    p += off;
    return cp < 0 ? 0xFFFD : cp;
}

inline bool is_letter(UChar32 cp) {
    return (U_GET_GC_MASK(cp) & U_GC_L_MASK) != 0;
}
inline bool is_number(UChar32 cp) {
    return (U_GET_GC_MASK(cp) & U_GC_N_MASK) != 0;
}
inline bool is_newline(UChar32 cp) {
    return cp == '\n' || cp == '\r';
}
inline bool is_ws(UChar32 cp) {
    return u_isUWhiteSpace(cp) != 0;
}

inline UChar32 fold_contraction(UChar32 cp) {
    if (cp >= 'A' && cp <= 'Z')
        return cp + ('a' - 'A');
    return cp == 0x017F ? 's' : cp;
}

int contraction_suffix_bytes(const char* p, const char* end) {
    if (p >= end)
        return 0;
    const char* q = p;
    const UChar32 c1 = fold_contraction(next_cp(q, end));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
        return static_cast<int>(q - p);
    if (q < end) {
        const UChar32 c2 = fold_contraction(next_cp(q, end));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
            return static_cast<int>(q - p);
    }
    return 0;
}

std::vector<std::string_view> split_qwen(std::string_view text) {
    std::vector<std::string_view> pieces;
    const char* p = text.data();
    const char* const end = p + text.size();

    while (p < end) {
        const char* const start = p;
        const UChar32 cp = next_cp(p, end);

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cp == '\'') {
            const int suf = contraction_suffix_bytes(p, end);
            if (suf > 0) {
                p += suf;
                pieces.emplace_back(start, static_cast<std::size_t>(p - start));
                continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_letter(cp)) {
            while (p < end) {
                const char* peek = p;
                if (!is_letter(next_cp(peek, end)))
                    break;
                p = peek;
            }
            pieces.emplace_back(start, static_cast<std::size_t>(p - start));
            continue;
        }
        if (!is_newline(cp) && !is_number(cp) && p < end) {
            const char* after_pfx = p;
            const UChar32 c2 = next_cp(p, end);
            if (is_letter(c2)) {
                while (p < end) {
                    const char* peek = p;
                    if (!is_letter(next_cp(peek, end)))
                        break;
                    p = peek;
                }
                pieces.emplace_back(start, static_cast<std::size_t>(p - start));
                continue;
            }
            p = after_pfx;
        }

        // 3. \p{N}
        if (is_number(cp)) {
            pieces.emplace_back(start, static_cast<std::size_t>(p - start));
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (!is_ws(cp) && !is_letter(cp) && !is_number(cp)) {
            while (p < end) {
                const char* peek = p;
                const UChar32 nc = next_cp(peek, end);
                if (is_ws(nc) || is_letter(nc) || is_number(nc))
                    break;
                p = peek;
            }
            while (p < end) {
                const char* peek = p;
                if (!is_newline(next_cp(peek, end)))
                    break;
                p = peek;
            }
            pieces.emplace_back(start, static_cast<std::size_t>(p - start));
            continue;
        }
        if (cp == ' ' && p < end) {
            const char* after_sp = p;
            const UChar32 c2 = next_cp(p, end);
            if (!is_ws(c2) && !is_letter(c2) && !is_number(c2)) {
                while (p < end) {
                    const char* peek = p;
                    const UChar32 nc = next_cp(peek, end);
                    if (is_ws(nc) || is_letter(nc) || is_number(nc))
                        break;
                    p = peek;
                }
                while (p < end) {
                    const char* peek = p;
                    if (!is_newline(next_cp(peek, end)))
                        break;
                    p = peek;
                }
                pieces.emplace_back(start, static_cast<std::size_t>(p - start));
                continue;
            }
            p = after_sp;
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        const char* last_nl_end = is_newline(cp) ? p : nullptr;
        const char* scan = p;
        while (scan < end) {
            const UChar32 wc = next_cp(scan, end);
            if (!is_ws(wc))
                break;
            if (is_newline(wc))
                last_nl_end = scan;
        }
        if (last_nl_end != nullptr) {
            p = last_nl_end;
            pieces.emplace_back(start, static_cast<std::size_t>(p - start));
            continue;
        }
        const char* last_ws_start = start;
        while (p < end) {
            const char* peek = p;
            if (!is_ws(next_cp(peek, end)))
                break;
            last_ws_start = p;
            p = peek;
        }
        if (p < end && last_ws_start > start)
            p = last_ws_start;
        pieces.emplace_back(start, static_cast<std::size_t>(p - start));
    }
    return pieces;
}

} // namespace qwen_scan

struct AddedToken {
    std::string content;
    std::int32_t id;
    bool normalized;
};

struct AddedTrie {
    static constexpr std::size_t kMaxAddedTokenBytes = 256;

    struct Node {
        std::vector<std::pair<std::uint8_t, std::int32_t>> next;
        std::int32_t token_id{-1};
        std::size_t token_len{0};
    };
    std::vector<Node> nodes{Node{}};
    std::size_t max_pat_len{0};

    void insert(std::string_view pat, std::int32_t id) {
        if (pat.empty() || pat.size() > kMaxAddedTokenBytes)
            throw std::invalid_argument("Qwen added_token exceeds 256-byte limit");
        max_pat_len = std::max(max_pat_len, pat.size());
        std::int32_t cur = 0;
        for (const char ch : pat) {
            const auto b = static_cast<std::uint8_t>(ch);
            std::int32_t child = -1;
            for (const auto& kv : nodes[static_cast<std::size_t>(cur)].next) {
                if (kv.first == b) {
                    child = kv.second;
                    break;
                }
            }
            if (child < 0) {
                child = static_cast<std::int32_t>(nodes.size());
                nodes.emplace_back();
                nodes[static_cast<std::size_t>(cur)].next.emplace_back(b, child);
            }
            cur = child;
        }
        if (nodes[static_cast<std::size_t>(cur)].token_id >= 0)
            throw std::invalid_argument("Duplicate or colliding Qwen added_token spelling");
        nodes[static_cast<std::size_t>(cur)].token_id = id;
        nodes[static_cast<std::size_t>(cur)].token_len = pat.size();
    }

    struct Match {
        std::size_t pos{std::string_view::npos};
        std::size_t len{0};
        std::int32_t id{-1};
    };

    Match find_leftmost_longest(std::string_view text, std::size_t start) const noexcept {
        if (nodes.size() <= 1 || max_pat_len == 0)
            return {};
        for (std::size_t pos = start; pos < text.size(); ++pos) {
            std::int32_t cur = 0;
            Match best{};
            const std::size_t end_j = std::min(text.size(), pos + max_pat_len);
            for (std::size_t j = pos; j < end_j; ++j) {
                const auto b = static_cast<std::uint8_t>(text[j]);
                std::int32_t child = -1;
                for (const auto& kv : nodes[static_cast<std::size_t>(cur)].next) {
                    if (kv.first == b) {
                        child = kv.second;
                        break;
                    }
                }
                if (child < 0)
                    break;
                cur = child;
                const auto& nd = nodes[static_cast<std::size_t>(cur)];
                if (nd.token_id >= 0) {
                    best = Match{pos, nd.token_len, nd.token_id};
                }
            }
            if (best.id >= 0)
                return best;
        }
        return {};
    }
};

} // namespace

struct QwenBpeTokenizer::Impl {
    std::int32_t base_vocab_len{0};
    std::array<std::int32_t, 256> byte_ids{};
    std::unordered_map<std::uint64_t, MergeRule> merges;
    AddedTrie unnormalized_trie;
    AddedTrie normalized_trie;
    const icu::Normalizer2* nfc{nullptr};

    Impl(std::string_view payload, std::int32_t vocab_limit) {
        if (payload.empty() || payload.size() > kMaxTokenizerJsonBytes)
            throw std::invalid_argument("Invalid Qwen tokenizer.json byte size");
        const auto root = parse_strict_json(payload, "qwen_tokenizer.json");
        if (root.value("version", "") != "1.0" || !root.contains("normalizer") ||
            root.at("normalizer") != nlohmann::json{{"type", "NFC"}} ||
            !root.value("truncation", nlohmann::json()).is_null() ||
            !root.value("padding", nlohmann::json()).is_null()) {
            throw std::invalid_argument("Unsupported Qwen tokenizer.json top-level layout");
        }
        const auto& pre = root.at("pre_tokenizer");
        if (!pre.is_object() || pre.value("type", "") != "Sequence" ||
            !pre.contains("pretokenizers") || !pre["pretokenizers"].is_array() ||
            pre["pretokenizers"].size() != 2 ||
            pre["pretokenizers"][0].value("type", "") != "Split" ||
            !pre["pretokenizers"][0].contains("pattern") ||
            pre["pretokenizers"][0]["pattern"].value("Regex", "") != kQwenSplitRegex ||
            pre["pretokenizers"][0].value("behavior", "") != "Isolated" ||
            require_bool(pre["pretokenizers"][0], "invert") ||
            pre["pretokenizers"][1].value("type", "") != "ByteLevel" ||
            require_bool(pre["pretokenizers"][1], "add_prefix_space") ||
            require_bool(pre["pretokenizers"][1], "use_regex")) {
            throw std::invalid_argument("Unsupported Qwen pre_tokenizer layout");
        }
        const auto& post = root.at("post_processor");
        const auto& dec = root.at("decoder");
        if (!post.is_object() || post.value("type", "") != "ByteLevel" || !dec.is_object() ||
            dec.value("type", "") != "ByteLevel") {
            throw std::invalid_argument("Unsupported Qwen post_processor or decoder layout");
        }

        auto is_absent_null_or_empty = [](const nlohmann::json& obj, const char* key) {
            if (!obj.contains(key))
                return true;
            const auto& v = obj.at(key);
            return v.is_null() || (v.is_string() && v.get_ref<const std::string&>().empty());
        };
        const auto& model = root.at("model");
        if (!model.is_object() || model.value("type", "") != "BPE" ||
            (model.contains("dropout") && !model.at("dropout").is_null()) ||
            (model.contains("unk_token") && !model.at("unk_token").is_null()) ||
            (model.contains("byte_fallback") && require_bool(model, "byte_fallback")) ||
            (model.contains("ignore_merges") && require_bool(model, "ignore_merges")) ||
            !is_absent_null_or_empty(model, "continuing_subword_prefix") ||
            !is_absent_null_or_empty(model, "end_of_word_suffix")) {
            throw std::invalid_argument("Unsupported Qwen BPE model options");
        }

        const auto& vocab = model.at("vocab");
        if (!vocab.is_object() || vocab.empty() ||
            vocab.size() > static_cast<std::size_t>(vocab_limit)) {
            throw std::invalid_argument("Qwen base vocab size invalid or exceeds embedding table");
        }
        base_vocab_len = static_cast<std::int32_t>(vocab.size());
        std::vector<bool> seen(static_cast<std::size_t>(base_vocab_len), false);
        std::unordered_map<std::string, std::int32_t> vocab_map;
        vocab_map.reserve(vocab.size());
        for (const auto& it : vocab.items()) {
            if (it.key().empty() || !it.value().is_number_unsigned())
                throw std::invalid_argument("Invalid Qwen base vocab entry");
            const auto u = it.value().get<std::uint64_t>();
            if (u >= static_cast<std::uint64_t>(base_vocab_len))
                throw std::invalid_argument("Non-contiguous Qwen base vocab ID");
            const auto id = static_cast<std::int32_t>(u);
            if (seen[static_cast<std::size_t>(id)])
                throw std::invalid_argument("Duplicate Qwen base vocab ID");
            seen[static_cast<std::size_t>(id)] = true;
            vocab_map.emplace(it.key(), id);
        }

        const auto symbols = make_gpt2_byte_symbols();
        for (std::size_t b = 0; b < 256; ++b) {
            const auto found = vocab_map.find(symbols[b]);
            if (found == vocab_map.end())
                throw std::invalid_argument("Qwen vocab missing ByteLevel base byte token");
            byte_ids[b] = found->second;
        }

        parse_merge_list(model.at("merges"), vocab_map, base_vocab_len, merges);

        UErrorCode status = U_ZERO_ERROR;
        nfc = icu::Normalizer2::getNFCInstance(status);
        check_icu(status, "Qwen NFC init");

        if (root.contains("added_tokens")) {
            const auto& added = root.at("added_tokens");
            if (!added.is_array())
                throw std::invalid_argument("Qwen added_tokens must be an array");
            std::int32_t expected_id = base_vocab_len;
            for (const auto& item : added) {
                const auto id = require_i32(item, "id", 0, vocab_limit - 1);
                if (id != expected_id)
                    throw std::invalid_argument(
                        "Qwen added_tokens IDs must follow base vocab contiguously");
                ++expected_id;
                if (!item.contains("content") || !item.at("content").is_string())
                    throw std::invalid_argument("Qwen added_token missing content");
                const std::string content = item.at("content").get<std::string>();
                if (content.empty() || vocab_map.count(content) != 0)
                    throw std::invalid_argument(
                        "Qwen added_token is empty or collides with base vocab");
                (void)require_bool(item, "special");
                const bool norm_flag =
                    item.contains("normalized") ? require_bool(item, "normalized") : false;
                for (const char* f : {"single_word", "lstrip", "rstrip"}) {
                    if (item.contains(f) && require_bool(item, f))
                        throw std::invalid_argument(
                            std::string("Unsupported Qwen added_token flag: ") + f);
                }
                if (norm_flag) {
                    icu::UnicodeString n_str;
                    nfc->normalize(icu::UnicodeString::fromUTF8(content), n_str, status);
                    check_icu(status, "Qwen added_token NFC");
                    std::string norm_utf8;
                    n_str.toUTF8String(norm_utf8);
                    normalized_trie.insert(norm_utf8, id);
                } else {
                    unnormalized_trie.insert(content, id);
                }
            }
        }
    }

    void encode_bpe_piece(std::string_view piece, std::vector<std::int32_t>& out,
                          std::size_t max_tokens) const {
        if (piece.empty() || out.size() >= max_tokens)
            return;
        const int n = static_cast<int>(piece.size());
        std::vector<BpeNode> nodes;
        nodes.reserve(piece.size());
        for (int i = 0; i < n; ++i) {
            const auto b = static_cast<std::uint8_t>(piece[static_cast<std::size_t>(i)]);
            nodes.push_back(BpeNode{byte_ids[b], i - 1, i + 1 == n ? -1 : i + 1});
        }
        bpe_merge_symbols(nodes, base_vocab_len, merges, out, max_tokens);
    }

    void encode_after_unnormalized_split(std::string_view segment, std::vector<std::int32_t>& out,
                                         std::size_t max_tokens) const {
        if (segment.empty() || out.size() >= max_tokens)
            return;
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString norm_u;
        nfc->normalize(icu::UnicodeString::fromUTF8(segment), norm_u, status);
        check_icu(status, "Qwen segment NFC");
        std::string norm;
        norm_u.toUTF8String(norm);

        std::size_t cursor = 0;
        while (cursor < norm.size() && out.size() < max_tokens) {
            const auto m = normalized_trie.find_leftmost_longest(norm, cursor);
            const std::size_t stop = m.id < 0 ? norm.size() : m.pos;
            if (stop > cursor) {
                const std::string_view plain(norm.data() + cursor, stop - cursor);
                for (const auto piece : qwen_scan::split_qwen(plain)) {
                    if (out.size() >= max_tokens)
                        break;
                    encode_bpe_piece(piece, out, max_tokens);
                }
            }
            if (m.id < 0 || out.size() >= max_tokens)
                break;
            out.push_back(m.id);
            cursor = m.pos + m.len;
        }
    }

    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens,
                                     std::size_t max_bytes = kMaxPromptBytes) const {
        validate_utf8(text, max_bytes);
        std::vector<std::int32_t> out;
        if (text.empty() || max_tokens == 0)
            return out;
        out.reserve(std::min<std::size_t>(max_tokens, 512));

        std::size_t cursor = 0;
        while (cursor < text.size() && out.size() < max_tokens) {
            const auto m = unnormalized_trie.find_leftmost_longest(text, cursor);
            const std::size_t stop = m.id < 0 ? text.size() : m.pos;
            if (stop > cursor)
                encode_after_unnormalized_split(text.substr(cursor, stop - cursor), out,
                                                max_tokens);
            if (m.id < 0 || out.size() >= max_tokens)
                break;
            out.push_back(m.id);
            cursor = m.pos + m.len;
        }
        return out;
    }
};

QwenBpeTokenizer::QwenBpeTokenizer(std::string_view json_payload, std::int32_t vocab_limit)
    : impl_(std::make_unique<Impl>(json_payload, vocab_limit)) {}
QwenBpeTokenizer::~QwenBpeTokenizer() = default;
QwenBpeTokenizer::QwenBpeTokenizer(QwenBpeTokenizer&&) noexcept = default;
QwenBpeTokenizer& QwenBpeTokenizer::operator=(QwenBpeTokenizer&&) noexcept = default;

std::vector<std::int32_t> QwenBpeTokenizer::encode_raw(std::string_view text,
                                                       std::size_t max_tokens) const {
    return impl_->encode(text, max_tokens);
}

QwenEncodedPrompt QwenBpeTokenizer::encode_templated(std::string_view prompt,
                                                     std::string_view prompt_template,
                                                     std::int32_t full_seq_len,
                                                     std::int32_t pad_token_id) const {
    constexpr std::size_t kMaxTemplateBytes = 16U * 1024U;
    validate_utf8(prompt, kMaxPromptBytes);
    validate_utf8(prompt_template, kMaxTemplateBytes);
    if (full_seq_len <= 0)
        throw std::invalid_argument("full_seq_len must be positive");
    const std::size_t placeholder = prompt_template.find("{}");
    if (placeholder == std::string_view::npos)
        throw std::invalid_argument("prompt_template missing '{}' placeholder");
    std::string formatted;
    formatted.reserve(prompt_template.size() + prompt.size());
    formatted.append(prompt_template.substr(0, placeholder));
    formatted.append(prompt);
    formatted.append(prompt_template.substr(placeholder + 2));

    auto ids = impl_->encode(formatted, static_cast<std::size_t>(full_seq_len),
                             kMaxPromptBytes + kMaxTemplateBytes);
    QwenEncodedPrompt res;
    res.valid_length = static_cast<std::int32_t>(ids.size());
    res.input_ids.assign(static_cast<std::size_t>(full_seq_len), pad_token_id);
    res.attention_mask.assign(static_cast<std::size_t>(full_seq_len), 0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        res.input_ids[i] = ids[i];
        res.attention_mask[i] = 1;
    }
    return res;
}

// ─── ClipBpeTokenizer ───

struct ClipBpeTokenizer::Impl {
    static constexpr std::string_view kBos = "<|startoftext|>";
    static constexpr std::string_view kEos = "<|endoftext|>";
    static constexpr std::string_view kSuffix = "</w>";

    std::int32_t vocab_len{0};
    std::int32_t max_len{77};
    std::int32_t bos_id{0};
    std::int32_t eos_id{0};
    std::array<std::int32_t, 256> byte_ids{};
    std::array<std::int32_t, 256> last_byte_ids{};
    std::unordered_map<std::uint64_t, MergeRule> merges;
    const icu::Normalizer2* nfc{nullptr};
    std::unique_ptr<icu::RegexPattern> split_re;
    std::unique_ptr<icu::RegexPattern> bytelevel_re;
    std::unique_ptr<icu::RegexPattern> ws_re;

    Impl(std::string_view payload, std::int32_t expected_vocab, std::int32_t max_length)
        : vocab_len(expected_vocab), max_len(max_length) {
        if (payload.empty() || payload.size() > kMaxTokenizerJsonBytes)
            throw std::invalid_argument("Invalid CLIP tokenizer.json size");
        if (max_len < 2 || max_len > 4096)
            throw std::invalid_argument("Invalid CLIP max_length");
        const auto root = parse_strict_json(payload, "clip_tokenizer.json");
        if (root.value("version", "") != "1.0" ||
            (root.contains("truncation") && !root.at("truncation").is_null()) ||
            (root.contains("padding") && !root.at("padding").is_null())) {
            throw std::invalid_argument("Unsupported CLIP tokenizer.json top-level fields");
        }
        const nlohmann::json expected_norm = {
            {"type", "Sequence"},
            {"normalizers",
             nlohmann::json::array(
                 {{{"type", "NFC"}},
                  {{"type", "Replace"}, {"pattern", {{"Regex", "\\s+"}}}, {"content", " "}},
                  {{"type", "Lowercase"}}})},
        };
        if (!root.contains("normalizer") || root.at("normalizer") != expected_norm)
            throw std::invalid_argument("Unsupported CLIP normalizer layout");

        const auto& pre = root.at("pre_tokenizer");
        if (!pre.is_object() || pre.value("type", "") != "Sequence" ||
            !pre.contains("pretokenizers") || !pre["pretokenizers"].is_array() ||
            pre["pretokenizers"].size() != 2 ||
            pre["pretokenizers"][0].value("type", "") != "Split" ||
            !pre["pretokenizers"][0].contains("pattern") ||
            pre["pretokenizers"][0]["pattern"].value("Regex", "") != kClipJsonSplitRegex ||
            pre["pretokenizers"][0].value("behavior", "") != "Removed" ||
            !require_bool(pre["pretokenizers"][0], "invert") ||
            pre["pretokenizers"][1].value("type", "") != "ByteLevel" ||
            require_bool(pre["pretokenizers"][1], "add_prefix_space") ||
            !require_bool(pre["pretokenizers"][1], "use_regex")) {
            throw std::invalid_argument("Unsupported CLIP pre_tokenizer layout");
        }
        const auto& post = root.at("post_processor");
        const nlohmann::json exp_cls = nlohmann::json::array({kBos, vocab_len - 2});
        const nlohmann::json exp_sep = nlohmann::json::array({kEos, vocab_len - 1});
        if (!post.is_object() || post.value("type", "") != "RobertaProcessing" ||
            !post.contains("cls") || post.at("cls") != exp_cls || !post.contains("sep") ||
            post.at("sep") != exp_sep) {
            throw std::invalid_argument("Unsupported CLIP post_processor layout");
        }
        const auto& dec = root.at("decoder");
        if (!dec.is_object() || dec.value("type", "") != "ByteLevel")
            throw std::invalid_argument("Unsupported CLIP decoder layout");

        auto is_absent_null_or_empty = [](const nlohmann::json& obj, const char* key) {
            if (!obj.contains(key))
                return true;
            const auto& v = obj.at(key);
            return v.is_null() || (v.is_string() && v.get_ref<const std::string&>().empty());
        };
        const auto& model = root.at("model");
        if (!model.is_object() || model.value("type", "") != "BPE" ||
            model.value("end_of_word_suffix", "") != kSuffix ||
            model.value("unk_token", "") != kEos ||
            (model.contains("byte_fallback") && require_bool(model, "byte_fallback")) ||
            (model.contains("ignore_merges") && require_bool(model, "ignore_merges")) ||
            !is_absent_null_or_empty(model, "continuing_subword_prefix") ||
            (model.contains("dropout") && !model.at("dropout").is_null())) {
            throw std::invalid_argument("Unsupported CLIP BPE model options");
        }
        const auto& vocab = model.at("vocab");
        if (!vocab.is_object() || static_cast<std::int32_t>(vocab.size()) != vocab_len)
            throw std::invalid_argument("CLIP vocab size mismatch");

        std::vector<bool> seen(static_cast<std::size_t>(vocab_len), false);
        std::unordered_map<std::string, std::int32_t> vocab_map;
        vocab_map.reserve(vocab.size());
        for (const auto& it : vocab.items()) {
            if (it.key().empty() || !it.value().is_number_unsigned())
                throw std::invalid_argument("Invalid CLIP vocab entry");
            const auto u = it.value().get<std::uint64_t>();
            if (u >= static_cast<std::uint64_t>(vocab_len))
                throw std::invalid_argument("CLIP vocab ID out of range");
            const auto id = static_cast<std::int32_t>(u);
            if (seen[static_cast<std::size_t>(id)])
                throw std::invalid_argument("Duplicate CLIP vocab ID");
            seen[static_cast<std::size_t>(id)] = true;
            vocab_map.emplace(it.key(), id);
        }

        const auto id_of = [&](const std::string& tok) -> std::int32_t {
            const auto f = vocab_map.find(tok);
            if (f == vocab_map.end())
                throw std::invalid_argument("CLIP vocab missing token: " + tok);
            return f->second;
        };
        bos_id = id_of(std::string(kBos));
        eos_id = id_of(std::string(kEos));
        if (bos_id != vocab_len - 2 || eos_id != vocab_len - 1)
            throw std::invalid_argument("CLIP BOS/EOS IDs do not match top two vocab entries");
        if (!root.contains("added_tokens") || !root.at("added_tokens").is_array() ||
            root.at("added_tokens").size() != 2) {
            throw std::invalid_argument(
                "CLIP tokenizer.json must define exact BOS and EOS added_tokens");
        }
        bool seen_bos = false, seen_eos = false;
        for (const auto& item : root.at("added_tokens")) {
            if (!item.is_object() || !item.contains("content") || !item.at("content").is_string() ||
                !require_bool(item, "special")) {
                throw std::invalid_argument("Malformed CLIP added_tokens entry");
            }
            const auto id = require_i32(item, "id", vocab_len - 2, vocab_len - 1);
            const std::string c = item.at("content").get<std::string>();
            if (id == bos_id) {
                if (seen_bos || c != kBos || !require_bool(item, "normalized"))
                    throw std::invalid_argument("Invalid or duplicate CLIP BOS added_token");
                seen_bos = true;
            } else if (id == eos_id) {
                if (seen_eos || c != kEos || require_bool(item, "normalized"))
                    throw std::invalid_argument("Invalid or duplicate CLIP EOS added_token");
                seen_eos = true;
            } else {
                throw std::invalid_argument("Unexpected CLIP added_token ID");
            }
            for (const char* f : {"single_word", "lstrip", "rstrip"}) {
                if (!item.contains(f) || require_bool(item, f))
                    throw std::invalid_argument("Unsupported CLIP added_token flag");
            }
        }
        if (!seen_bos || !seen_eos)
            throw std::invalid_argument("CLIP added_tokens missing BOS or EOS");

        const auto symbols = make_gpt2_byte_symbols();
        for (std::size_t b = 0; b < 256; ++b) {
            byte_ids[b] = id_of(symbols[b]);
            last_byte_ids[b] = id_of(symbols[b] + std::string(kSuffix));
        }
        parse_merge_list(model.at("merges"), vocab_map, vocab_len, merges);

        UErrorCode status = U_ZERO_ERROR;
        nfc = icu::Normalizer2::getNFCInstance(status);
        split_re.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kClipJsonSplitRegex),
                                                  0, status));
        bytelevel_re.reset(icu::RegexPattern::compile(
            icu::UnicodeString::fromUTF8(kGpt2ByteLevelRegex), 0, status));
        ws_re.reset(icu::RegexPattern::compile(icu::UnicodeString("\\s+"), 0, status));
        check_icu(status, "CLIP ICU init");
    }

    void encode_word(std::string_view word, std::vector<std::int32_t>& out,
                     std::size_t limit) const {
        if (word.empty() || out.size() >= limit)
            return;
        const int n = static_cast<int>(word.size());
        std::vector<BpeNode> nodes;
        nodes.reserve(word.size());
        for (int i = 0; i < n; ++i) {
            const auto b = static_cast<std::uint8_t>(word[static_cast<std::size_t>(i)]);
            nodes.push_back(BpeNode{i + 1 == n ? last_byte_ids[b] : byte_ids[b], i - 1,
                                    i + 1 == n ? -1 : i + 1});
        }
        bpe_merge_symbols(nodes, vocab_len, merges, out, limit);
    }

    void encode_normalized_span(const icu::UnicodeString& span, std::vector<std::int32_t>& out,
                                std::size_t limit) const {
        if (span.isEmpty() || out.size() >= limit)
            return;
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString norm;
        nfc->normalize(span, norm, status);
        std::unique_ptr<icu::RegexMatcher> ws_m(ws_re->matcher(norm, status));
        check_icu(status, "CLIP ws matcher");
        icu::UnicodeString compact = ws_m->replaceAll(icu::UnicodeString(" "), status);
        check_icu(status, "CLIP ws replace");
        // Rust `tokenizers` CLIP `Lowercase` normalizer lowercases each Unicode scalar value
        // independently via `char::to_lowercase()` (without whole-word contextual Greek final
        // sigma `Σ` -> `ς` substitution).
        icu::UnicodeString lowered;
        for (std::int32_t idx = 0; idx < compact.length();) {
            const UChar32 cp = compact.char32At(idx);
            idx += U16_LENGTH(cp);
            icu::UnicodeString single(cp);
            single.toLower(icu::Locale::getRoot());
            lowered.append(single);
        }

        const icu::UnicodeString bos_u = icu::UnicodeString::fromUTF8(kBos);
        std::int32_t cur = 0;
        while (cur < lowered.length() && out.size() < limit) {
            const std::int32_t bpos = lowered.indexOf(bos_u, cur);
            const std::int32_t stop = bpos < 0 ? lowered.length() : bpos;
            const icu::UnicodeString sub = lowered.tempSubStringBetween(cur, stop);
            // Stage 1: `Split(pattern=kClipJsonSplitRegex, behavior=Removed, invert=true)`
            std::unique_ptr<icu::RegexMatcher> sm(split_re->matcher(sub, status));
            check_icu(status, "CLIP split matcher");
            while (out.size() < limit && sm->find(status)) {
                const icu::UnicodeString piece = sm->group(status);
                check_icu(status, "CLIP split group");
                // Stage 2: `ByteLevel(add_prefix_space=false, use_regex=true)`
                std::unique_ptr<icu::RegexMatcher> bm(bytelevel_re->matcher(piece, status));
                check_icu(status, "CLIP ByteLevel matcher");
                while (out.size() < limit && bm->find(status)) {
                    std::string utf8_word;
                    bm->group(status).toUTF8String(utf8_word);
                    encode_word(utf8_word, out, limit);
                }
                check_icu(status, "CLIP ByteLevel find");
            }
            check_icu(status, "CLIP split find");
            if (bpos < 0 || out.size() >= limit)
                break;
            out.push_back(bos_id);
            cur = bpos + bos_u.length();
        }
    }

    ClipEncodedPrompt encode(std::string_view prompt) const {
        validate_utf8(prompt, kMaxPromptBytes);
        const auto body_limit = static_cast<std::size_t>(max_len - 1);
        const icu::UnicodeString src = icu::UnicodeString::fromUTF8(prompt);
        const icu::UnicodeString eos_u = icu::UnicodeString::fromUTF8(kEos);

        std::vector<std::int32_t> tokens;
        tokens.reserve(static_cast<std::size_t>(max_len));
        tokens.push_back(bos_id);

        // `<|endoftext|>` has `normalized: false` in tokenizer_2/tokenizer.json, so match it before
        // normalization;
        // `<|startoftext|>` has `normalized: true`, so match it after normalization inside
        // encode_normalized_span.
        std::int32_t cur = 0;
        while (cur < src.length() && tokens.size() < body_limit) {
            const std::int32_t epos = src.indexOf(eos_u, cur);
            const std::int32_t stop = epos < 0 ? src.length() : epos;
            encode_normalized_span(src.tempSubStringBetween(cur, stop), tokens, body_limit);
            if (epos < 0 || tokens.size() >= body_limit)
                break;
            tokens.push_back(eos_id);
            cur = epos + eos_u.length();
        }
        tokens.push_back(eos_id);

        ClipEncodedPrompt res;
        const auto valid = tokens.size();
        res.input_ids.assign(static_cast<std::size_t>(max_len), eos_id);
        res.attention_mask.assign(static_cast<std::size_t>(max_len), 0);
        for (std::size_t i = 0; i < valid; ++i) {
            res.input_ids[i] = tokens[i];
            res.attention_mask[i] = 1;
        }
        const auto max_it = std::max_element(res.input_ids.begin(), res.input_ids.end());
        res.eos_index = static_cast<std::int32_t>(std::distance(res.input_ids.begin(), max_it));
        return res;
    }
};

ClipBpeTokenizer::ClipBpeTokenizer(std::string_view json_payload, std::int32_t expected_vocab_size,
                                   std::int32_t max_length)
    : impl_(std::make_unique<Impl>(json_payload, expected_vocab_size, max_length)) {}
ClipBpeTokenizer::~ClipBpeTokenizer() = default;
ClipBpeTokenizer::ClipBpeTokenizer(ClipBpeTokenizer&&) noexcept = default;
ClipBpeTokenizer& ClipBpeTokenizer::operator=(ClipBpeTokenizer&&) noexcept = default;

ClipEncodedPrompt ClipBpeTokenizer::encode(std::string_view prompt) const {
    return impl_->encode(prompt);
}

} // namespace trtmc::kandinsky6

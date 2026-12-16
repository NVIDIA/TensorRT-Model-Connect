/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json_util.h"

#include <array>
#include <deque>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::inkling2_loop {
namespace {

constexpr auto kInkling2Pattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr auto kIcuInkling2Pattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\p{White_Space}\p{L}\p{N}]+[\r\n/]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)";

std::string to_utf8(const icu::UnicodeString& text) {
    std::string out;
    text.toUTF8String(out);
    return out;
}

std::uint64_t id_pair(std::int32_t left, std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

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

std::string sanitize_utf8_bytes(std::string_view raw) {
    // Unicode / WHATWG / Rust String::from_utf8_lossy maximal-subpart replacement.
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
        auto is_cont = [](unsigned char b) { return (b & 0xC0U) == 0x80U; };
        if (c >= 0xC2U && c <= 0xDFU) {
            if (i + 1U < n && is_cont(static_cast<unsigned char>(raw[i + 1U]))) {
                out.append(raw.data() + i, 2U);
                i += 2U;
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
            continue;
        }
        if (c >= 0xE0U && c <= 0xEFU) {
            const auto b1_ok = [&](unsigned char b1) {
                if (c == 0xE0U)
                    return b1 >= 0xA0U && b1 <= 0xBFU;
                if (c == 0xEDU)
                    return b1 >= 0x80U && b1 <= 0x9FU;
                return is_cont(b1);
            };
            if (i + 1U < n && b1_ok(static_cast<unsigned char>(raw[i + 1U]))) {
                if (i + 2U < n && is_cont(static_cast<unsigned char>(raw[i + 2U]))) {
                    out.append(raw.data() + i, 3U);
                    i += 3U;
                } else {
                    out.append("\xEF\xBF\xBD");
                    i += 2U;
                }
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
            continue;
        }
        if (c >= 0xF0U && c <= 0xF4U) {
            const auto b1_ok = [&](unsigned char b1) {
                if (c == 0xF0U)
                    return b1 >= 0x90U && b1 <= 0xBFU;
                if (c == 0xF4U)
                    return b1 >= 0x80U && b1 <= 0x8FU;
                return is_cont(b1);
            };
            if (i + 1U < n && b1_ok(static_cast<unsigned char>(raw[i + 1U]))) {
                if (i + 2U < n && is_cont(static_cast<unsigned char>(raw[i + 2U]))) {
                    if (i + 3U < n && is_cont(static_cast<unsigned char>(raw[i + 3U]))) {
                        out.append(raw.data() + i, 4U);
                        i += 4U;
                    } else {
                        out.append("\xEF\xBF\xBD");
                        i += 3U;
                    }
                } else {
                    out.append("\xEF\xBF\xBD");
                    i += 2U;
                }
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
            continue;
        }
        out.append("\xEF\xBF\xBD");
        ++i;
    }
    return out;
}

void build_byte_level_maps(std::array<std::string, 256>& byte_to_tok,
                           std::unordered_map<std::string, unsigned char>& tok_to_byte) {
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const int cp = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) ? b : extra++;
        icu::UnicodeString u(static_cast<UChar32>(cp));
        std::string utf8 = to_utf8(u);
        byte_to_tok[static_cast<std::size_t>(b)] = utf8;
        tok_to_byte.emplace(std::move(utf8), static_cast<unsigned char>(b));
    }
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
    std::unordered_map<std::string, std::int32_t> added_by_content;
    std::unordered_set<std::int32_t> special_ids;
    std::array<std::string, 256> byte_to_tok{};
    std::array<std::int32_t, 256> byte_to_id{};
    std::unordered_map<std::string, unsigned char> tok_to_byte;
    bool ignore_merges{false};
    std::int32_t vocab_size{0};
    std::size_t max_token_bytes{1};
    struct TrieNode {
        std::vector<std::pair<unsigned char, std::int32_t>> edges;
        std::vector<std::int32_t> dict_jump;
        std::int32_t token_id{-1};
        std::int32_t fail{0};
        std::int32_t dict_link{-1};
        std::size_t depth{0};
    };
    struct AddedTrie {
        std::vector<TrieNode> nodes;
        bool empty{true};

        void reset() {
            nodes.clear();
            nodes.emplace_back();
            empty = true;
        }

        std::int32_t child(std::int32_t node, unsigned char byte) const noexcept {
            for (const auto& [edge_byte, next] : nodes[static_cast<std::size_t>(node)].edges) {
                if (edge_byte == byte)
                    return next;
            }
            return -1;
        }

        void insert(std::string_view literal, std::int32_t tid) {
            if (literal.empty())
                return;
            empty = false;
            std::int32_t node = 0;
            std::size_t d = 0;
            for (const char ch : literal) {
                const auto byte = static_cast<unsigned char>(ch);
                std::int32_t next = child(node, byte);
                if (next < 0) {
                    next = static_cast<std::int32_t>(nodes.size());
                    nodes[static_cast<std::size_t>(node)].edges.emplace_back(byte, next);
                    TrieNode created;
                    created.depth = d + 1U;
                    nodes.push_back(std::move(created));
                }
                node = next;
                ++d;
            }
            nodes[static_cast<std::size_t>(node)].token_id = tid;
        }

        void finalize() {
            std::queue<std::int32_t> q;
            for (const auto& [edge_byte, next] : nodes[0].edges) {
                (void)edge_byte;
                nodes[static_cast<std::size_t>(next)].fail = 0;
                nodes[static_cast<std::size_t>(next)].dict_link = -1;
                q.push(next);
            }
            while (!q.empty()) {
                const std::int32_t u = q.front();
                q.pop();
                for (const auto& [byte, v] : nodes[static_cast<std::size_t>(u)].edges) {
                    std::int32_t f = nodes[static_cast<std::size_t>(u)].fail;
                    while (f != 0 && child(f, byte) < 0)
                        f = nodes[static_cast<std::size_t>(f)].fail;
                    const std::int32_t fn = child(f, byte);
                    const std::int32_t fail_state = (fn >= 0 && fn != v) ? fn : 0;
                    nodes[static_cast<std::size_t>(v)].fail = fail_state;
                    const std::int32_t dl =
                        (nodes[static_cast<std::size_t>(fail_state)].token_id >= 0)
                            ? fail_state
                            : nodes[static_cast<std::size_t>(fail_state)].dict_link;
                    nodes[static_cast<std::size_t>(v)].dict_link = dl;
                    if (dl >= 0) {
                        auto& jump = nodes[static_cast<std::size_t>(v)].dict_jump;
                        jump.push_back(dl);
                        for (std::size_t k = 0;; ++k) {
                            const std::int32_t mid = jump[k];
                            const auto& mid_jump = nodes[static_cast<std::size_t>(mid)].dict_jump;
                            if (k >= mid_jump.size())
                                break;
                            jump.push_back(mid_jump[k]);
                        }
                    }
                    q.push(v);
                }
            }
        }

        std::int32_t longest_match_within(std::int32_t node, std::size_t max_depth) const noexcept {
            if (node < 0 || nodes[static_cast<std::size_t>(node)].depth <= max_depth)
                return node;
            for (std::size_t k = nodes[static_cast<std::size_t>(node)].dict_jump.size(); k > 0U;
                 --k) {
                const auto& jump = nodes[static_cast<std::size_t>(node)].dict_jump;
                if (k - 1U < jump.size() &&
                    nodes[static_cast<std::size_t>(jump[k - 1U])].depth > max_depth)
                    node = jump[k - 1U];
            }
            return nodes[static_cast<std::size_t>(node)].dict_link;
        }

        std::int32_t step(std::int32_t state, unsigned char byte) const noexcept {
            while (state != 0 && child(state, byte) < 0)
                state = nodes[static_cast<std::size_t>(state)].fail;
            const std::int32_t next = child(state, byte);
            return (next >= 0) ? next : 0;
        }
    };
    AddedTrie all_added_trie;
    AddedTrie non_special_trie;

    std::vector<std::int32_t> encode_piece(std::string_view bytes) const {
        if (bytes.empty())
            return {};
        if (ignore_merges) {
            std::string mapped;
            mapped.reserve(bytes.size() * 2U);
            for (const char ch : bytes)
                mapped.append(byte_to_tok[static_cast<unsigned char>(ch)]);
            const auto direct = vocab.find(mapped);
            if (direct != vocab.end())
                return {direct->second};
        }

        const std::size_t n = bytes.size();
        if (n == 1U)
            return {byte_to_id[static_cast<unsigned char>(bytes[0])]};

        struct Node {
            std::int32_t id;
            std::int32_t prev;
            std::int32_t next;
            bool alive;
        };
        std::vector<Node> nodes(n);
        for (std::size_t i = 0; i < n; ++i) {
            nodes[i] = Node{
                byte_to_id[static_cast<unsigned char>(bytes[i])],
                i == 0 ? -1 : static_cast<std::int32_t>(i - 1),
                i + 1 == n ? -1 : static_cast<std::int32_t>(i + 1),
                true,
            };
        }

        using Entry = std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;
        auto push_pair = [&](std::int32_t left) {
            if (left < 0)
                return;
            const std::int32_t right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0)
                return;
            const auto it = merges.find(id_pair(nodes[static_cast<std::size_t>(left)].id,
                                                nodes[static_cast<std::size_t>(right)].id));
            if (it != merges.end())
                pq.emplace(it->second.rank, left, nodes[static_cast<std::size_t>(left)].id,
                           nodes[static_cast<std::size_t>(right)].id);
        };
        for (std::size_t i = 0; i + 1 < n; ++i)
            push_pair(static_cast<std::int32_t>(i));

        while (!pq.empty()) {
            const auto [rank, left, left_id, right_id] = pq.top();
            pq.pop();
            auto& lnode = nodes[static_cast<std::size_t>(left)];
            if (!lnode.alive || lnode.next < 0 || lnode.id != left_id)
                continue;
            const std::int32_t right = lnode.next;
            auto& rnode = nodes[static_cast<std::size_t>(right)];
            if (!rnode.alive || rnode.id != right_id)
                continue;
            const auto it = merges.find(id_pair(left_id, right_id));
            if (it == merges.end() || it->second.rank != rank)
                continue;
            lnode.id = it->second.id;
            lnode.next = rnode.next;
            rnode.alive = false;
            if (rnode.next >= 0)
                nodes[static_cast<std::size_t>(rnode.next)].prev = left;
            push_pair(lnode.prev);
            push_pair(left);
        }

        std::vector<std::int32_t> out;
        for (std::int32_t cur = 0; cur >= 0; cur = nodes[static_cast<std::size_t>(cur)].next) {
            if (nodes[static_cast<std::size_t>(cur)].alive)
                out.push_back(nodes[static_cast<std::size_t>(cur)].id);
        }
        return out;
    }
};

Tokenizer::Tokenizer(std::string_view serialized_json, std::int32_t vocab_limit)
    : impl_(std::make_unique<Impl>()) {
    if (vocab_limit <= 0)
        throw std::invalid_argument("Inkling2-Loop tokenizer vocab_limit must be positive");
    const auto doc = parse_json_strict(serialized_json);
    if (!doc.is_object() || !doc.contains("version") || doc.at("version") != "1.0")
        throw std::invalid_argument("Unsupported Inkling2-Loop tokenizer.json version");
    for (const char* field : {"truncation", "padding", "normalizer"}) {
        if (!doc.contains(field) || !doc.at(field).is_null())
            throw std::invalid_argument(std::string("Inkling2-Loop tokenizer requires null ") +
                                        field);
    }

    const auto& pre = doc.at("pre_tokenizer");
    if (!pre.is_object() || pre.value("type", "") != "Sequence" || !pre.contains("pretokenizers") ||
        !pre.at("pretokenizers").is_array() || pre.at("pretokenizers").size() != 2U)
        throw std::invalid_argument("Unsupported Inkling2-Loop pre_tokenizer layout");
    const auto& split_cfg = pre.at("pretokenizers")[0];
    const auto& byte_cfg = pre.at("pretokenizers")[1];
    if (!split_cfg.is_object() || split_cfg.value("type", "") != "Split" ||
        split_cfg.value("behavior", "") != "Isolated" || !split_cfg.contains("invert") ||
        !split_cfg.at("invert").is_boolean() || split_cfg.at("invert").get<bool>() ||
        !split_cfg.contains("pattern") || !split_cfg.at("pattern").is_object() ||
        split_cfg.at("pattern").value("Regex", "") != kInkling2Pattern)
        throw std::invalid_argument("Unsupported Inkling2-Loop Split pre_tokenizer pattern");
    if (!byte_cfg.is_object() || byte_cfg.value("type", "") != "ByteLevel" ||
        !byte_cfg.contains("add_prefix_space") || !byte_cfg.at("add_prefix_space").is_boolean() ||
        byte_cfg.at("add_prefix_space").get<bool>() || !byte_cfg.contains("trim_offsets") ||
        !byte_cfg.at("trim_offsets").is_boolean() || !byte_cfg.contains("use_regex") ||
        !byte_cfg.at("use_regex").is_boolean() || byte_cfg.at("use_regex").get<bool>())
        throw std::invalid_argument("Unsupported Inkling2-Loop ByteLevel pre_tokenizer");
    if (!doc.contains("decoder") || !doc.at("decoder").is_object() ||
        doc.at("decoder").value("type", "") != "ByteLevel")
        throw std::invalid_argument("Unsupported Inkling2-Loop decoder");
    for (const char* req_flag : {"add_prefix_space", "trim_offsets"}) {
        if (!doc.at("decoder").contains(req_flag) || !doc.at("decoder").at(req_flag).is_boolean())
            throw std::invalid_argument("Unsupported Inkling2-Loop decoder flag");
    }
    if (doc.at("decoder").contains("use_regex") && !doc.at("decoder").at("use_regex").is_boolean())
        throw std::invalid_argument("Unsupported Inkling2-Loop decoder flag");
    if (doc.contains("post_processor") && !doc.at("post_processor").is_null()) {
        const auto& post = doc.at("post_processor");
        if (!post.is_object() || post.value("type", "") != "ByteLevel")
            throw std::invalid_argument("Unsupported Inkling2-Loop tokenizer post_processor");
        for (const char* req_flag : {"add_prefix_space", "trim_offsets"}) {
            if (!post.contains(req_flag) || !post.at(req_flag).is_boolean())
                throw std::invalid_argument(
                    "Unsupported Inkling2-Loop tokenizer post_processor flag");
        }
        if (post.contains("use_regex") && !post.at("use_regex").is_boolean())
            throw std::invalid_argument("Unsupported Inkling2-Loop tokenizer post_processor flag");
    }

    UErrorCode status = U_ZERO_ERROR;
    UParseError parse_err{};
    impl_->pattern.reset(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(kIcuInkling2Pattern), parse_err, status));
    if (U_FAILURE(status) || !impl_->pattern)
        throw std::runtime_error("Failed to compile ICU regex for Inkling2-Loop tokenizer");

    build_byte_level_maps(impl_->byte_to_tok, impl_->tok_to_byte);

    const auto& model = doc.at("model");
    if (!model.is_object() || model.value("type", "") != "BPE" || !model.contains("dropout") ||
        !model.at("dropout").is_null() || !model.contains("unk_token") ||
        !model.at("unk_token").is_null() || !model.contains("byte_fallback") ||
        !model.at("byte_fallback").is_boolean() || model.at("byte_fallback").get<bool>() ||
        !model.contains("fuse_unk") || !model.at("fuse_unk").is_boolean() ||
        model.at("fuse_unk").get<bool>() || !model.contains("ignore_merges") ||
        !model.at("ignore_merges").is_boolean())
        throw std::invalid_argument("Unsupported Inkling2-Loop BPE model section");
    for (const char* affix : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        if (model.contains(affix) && !model.at(affix).is_null() &&
            (!model.at(affix).is_string() || !model.at(affix).get<std::string>().empty()))
            throw std::invalid_argument(std::string("Unsupported Inkling2-Loop BPE ") + affix);
    }
    impl_->ignore_merges = model.at("ignore_merges").get<bool>();

    const auto& vocab_obj = model.at("vocab");
    if (!vocab_obj.is_object() || vocab_obj.empty() ||
        vocab_obj.size() > static_cast<std::size_t>(vocab_limit))
        throw std::invalid_argument("Inkling2-Loop tokenizer vocab must be a non-empty object");
    const auto base_vocab_limit = static_cast<std::int64_t>(vocab_obj.size());
    impl_->vocab.reserve(vocab_obj.size());
    impl_->inverse.reserve(vocab_obj.size() + 64U);
    std::int32_t max_id = -1;
    for (const auto& [tok, val] : vocab_obj.items()) {
        if (tok.empty() || !val.is_number_integer())
            throw std::invalid_argument("Invalid Inkling2-Loop base vocab entry");
        const auto tid = val.get<std::int64_t>();
        if (tid < 0 || tid >= base_vocab_limit)
            throw std::invalid_argument("Inkling2-Loop base vocab ID out of contiguous range");
        const auto id32 = static_cast<std::int32_t>(tid);
        if (!impl_->inverse.emplace(id32, tok).second)
            throw std::invalid_argument("Duplicate ID in Inkling2-Loop base vocab");
        std::size_t codepoints = 0;
        for (const char ch : tok) {
            if ((static_cast<unsigned char>(ch) & 0xC0U) != 0x80U)
                ++codepoints;
        }
        impl_->max_token_bytes =
            std::max(impl_->max_token_bytes, std::max<std::size_t>(1U, codepoints));
        impl_->vocab.emplace(tok, id32);
        max_id = std::max(max_id, id32);
    }
    for (int b = 0; b < 256; ++b) {
        const auto it = impl_->vocab.find(impl_->byte_to_tok[static_cast<std::size_t>(b)]);
        if (it == impl_->vocab.end())
            throw std::invalid_argument("Inkling2-Loop vocab missing ByteLevel symbol");
        impl_->byte_to_id[static_cast<std::size_t>(b)] = it->second;
    }

    const auto& merges = model.at("merges");
    if (!merges.is_array())
        throw std::invalid_argument("Inkling2-Loop tokenizer merges must be an array");
    impl_->merges.reserve(merges.size());
    std::int32_t rank = 0;
    int merge_kind = 0; // 0 = unset, 1 = string, 2 = array pair
    for (const auto& entry : merges) {
        std::string a;
        std::string b;
        if (entry.is_string()) {
            if (merge_kind == 2)
                throw std::invalid_argument("Mixed Inkling2-Loop BPE merge formats");
            merge_kind = 1;
            const auto s = entry.get<std::string>();
            if (s.rfind("#version", 0) == 0)
                continue;
            const auto sp = s.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= s.size() ||
                s.find(' ', sp + 1) != std::string::npos)
                throw std::invalid_argument("Invalid Inkling2-Loop BPE merge string");
            a = s.substr(0, sp);
            b = s.substr(sp + 1);
        } else if (entry.is_array() && entry.size() == 2U && entry[0].is_string() &&
                   entry[1].is_string()) {
            if (merge_kind == 1)
                throw std::invalid_argument("Mixed Inkling2-Loop BPE merge formats");
            merge_kind = 2;
            a = entry[0].get<std::string>();
            b = entry[1].get<std::string>();
            if (a.empty() || b.empty())
                throw std::invalid_argument("Empty Inkling2-Loop BPE merge operand");
        } else {
            throw std::invalid_argument("Invalid Inkling2-Loop BPE merge entry");
        }
        const auto ia = impl_->vocab.find(a);
        const auto ib = impl_->vocab.find(b);
        const auto im = impl_->vocab.find(a + b);
        if (ia == impl_->vocab.end() || ib == impl_->vocab.end() || im == impl_->vocab.end())
            throw std::invalid_argument("Inkling2-Loop BPE merge references unknown token");
        if (!impl_->merges.emplace(id_pair(ia->second, ib->second), Impl::Merge{rank, im->second})
                 .second)
            throw std::invalid_argument("Duplicate Inkling2-Loop BPE merge pair");
        ++rank;
    }

    const auto& added = doc.at("added_tokens");
    if (!added.is_array())
        throw std::invalid_argument("Inkling2-Loop added_tokens must be an array");
    std::unordered_set<std::int32_t> seen_added_ids;
    std::int64_t next_added_id = base_vocab_limit;
    for (const auto& item : added) {
        if (!item.is_object() || !item.contains("id") || !item.at("id").is_number_integer() ||
            !item.contains("content") || !item.at("content").is_string() ||
            !item.contains("special") || !item.at("special").is_boolean())
            throw std::invalid_argument("Invalid Inkling2-Loop added_token entry");
        for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
            if (!item.contains(flag) || !item.at(flag).is_boolean() || item.at(flag).get<bool>())
                throw std::invalid_argument(
                    std::string("Unsupported Inkling2-Loop added_token flag: ") + flag);
        }
        const auto tid = item.at("id").get<std::int64_t>();
        if (tid < 0 || tid >= vocab_limit)
            throw std::invalid_argument("Inkling2-Loop added_token ID out of range");
        const auto id32 = static_cast<std::int32_t>(tid);
        const auto content = item.at("content").get<std::string>();
        if (content.empty())
            throw std::invalid_argument("Empty Inkling2-Loop added_token content");
        if (!seen_added_ids.insert(id32).second ||
            impl_->added_by_content.find(content) != impl_->added_by_content.end())
            throw std::invalid_argument("Duplicate entry in Inkling2-Loop added_tokens");
        const auto existing = impl_->inverse.find(id32);
        if (existing != impl_->inverse.end() && existing->second != content)
            throw std::invalid_argument("Conflicting ID in Inkling2-Loop added_tokens");
        const auto base_it = impl_->vocab.find(content);
        if (base_it != impl_->vocab.end() && base_it->second != id32)
            throw std::invalid_argument("Conflicting content in Inkling2-Loop added_tokens");
        if (base_it == impl_->vocab.end()) {
            if (tid != next_added_id)
                throw std::invalid_argument("Out-of-order Inkling2-Loop added_token ID");
            ++next_added_id;
        }
        impl_->inverse[id32] = content;
        impl_->added_by_content.emplace(content, id32);
        if (item.at("special").get<bool>())
            impl_->special_ids.insert(id32);
        max_id = std::max(max_id, id32);
    }
    if (impl_->inverse.size() != static_cast<std::size_t>(vocab_limit))
        throw std::invalid_argument(
            "Inkling2-Loop tokenizer vocabulary has holes in [0, vocab_size)");
    impl_->all_added_trie.reset();
    impl_->non_special_trie.reset();
    for (const auto& [literal, tid] : impl_->added_by_content) {
        impl_->all_added_trie.insert(literal, tid);
        if (impl_->special_ids.count(tid) == 0U)
            impl_->non_special_trie.insert(literal, tid);
    }
    impl_->all_added_trie.finalize();
    impl_->non_special_trie.finalize();
    impl_->vocab_size = vocab_limit;
}

Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode_ordinary(std::string_view text,
                                                     std::size_t max_tokens) const {
    if (text.empty())
        return {};
    constexpr std::size_t kMaxTokenizerInputBytes = 16U * 1024U * 1024U;
    if (text.size() > kMaxTokenizerInputBytes ||
        text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("Inkling2-Loop tokenizer input exceeds maximum byte length");
    if (!is_valid_utf8(text))
        throw std::invalid_argument("Inkling2-Loop tokenizer input is not valid UTF-8");
    const icu::UnicodeString ustr = icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(impl_->pattern->matcher(ustr, status));
    if (U_FAILURE(status) || !matcher)
        throw std::runtime_error("Failed to create ICU regex matcher");

    std::vector<std::int32_t> ids;
    while (matcher->find(status) && U_SUCCESS(status)) {
        const std::int32_t start = matcher->start(status);
        const std::int32_t end = matcher->end(status);
        if (U_FAILURE(status))
            break;
        icu::UnicodeString piece;
        ustr.extractBetween(start, end, piece);
        const std::string utf8_piece = to_utf8(piece);
        const std::size_t remaining = max_tokens - ids.size();
        if (remaining == 0U ||
            (remaining <= std::numeric_limits<std::size_t>::max() / impl_->max_token_bytes &&
             utf8_piece.size() > remaining * impl_->max_token_bytes))
            throw std::invalid_argument("Inkling2-Loop prompt exceeds max_input_length");
        auto sub = impl_->encode_piece(utf8_piece);
        if (sub.size() > remaining)
            throw std::invalid_argument("Inkling2-Loop prompt exceeds max_input_length");
        ids.insert(ids.end(), sub.begin(), sub.end());
    }
    if (U_FAILURE(status))
        throw std::runtime_error("ICU regex pre-tokenization failed");
    return ids;
}

namespace {

template <typename EncodeOrdinaryFn, typename AddedTrieT>
std::vector<std::int32_t> encode_with_trie(const AddedTrieT& trie, std::size_t max_token_bytes,
                                           std::string_view text, std::size_t max_tokens,
                                           const EncodeOrdinaryFn& encode_ord) {
    if (text.empty())
        return {};
    constexpr std::size_t kMaxTokenizerInputBytes = 16U * 1024U * 1024U;
    if (text.size() > kMaxTokenizerInputBytes ||
        text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("Inkling2-Loop tokenizer input exceeds maximum byte length");
    if (!is_valid_utf8(text))
        throw std::invalid_argument("Inkling2-Loop tokenizer input is not valid UTF-8");
    if (trie.empty)
        return encode_ord(text, max_tokens);

    // Single-pass streaming Aho-Corasick scan preserving lookahead across emissions for exact
    // leftmost-longest matching without rescanning repeated prefixes.
    struct EndRef {
        std::size_t end_idx;
        std::int32_t node;
    };
    struct Slot {
        std::size_t best_end{0};
        std::int32_t best_id{-1};
        std::vector<EndRef> refs;
    };
    std::vector<std::int32_t> ids;
    std::deque<Slot> window;
    std::size_t pos = 0;
    std::size_t plain_start = 0;
    std::int32_t state = 0;

    auto record_match = [&](std::size_t end_idx, std::int32_t node) {
        if (end_idx < pos)
            return;
        node = trie.longest_match_within(node, end_idx + 1U - pos);
        if (node < 0)
            return;
        const auto& mn = trie.nodes[static_cast<std::size_t>(node)];
        const std::size_t m_start = end_idx + 1U - mn.depth;
        const std::size_t offset = m_start - pos;
        if (offset >= window.size())
            window.resize(offset + 1U);
        auto& slot = window[offset];
        if (end_idx + 1U > slot.best_end) {
            slot.best_end = end_idx + 1U;
            slot.best_id = mn.token_id;
        }
        slot.refs.push_back(EndRef{end_idx, node});
    };

    auto finalize_before = [&](std::size_t limit) {
        while (pos < limit) {
            if (!window.empty() && window.front().best_id >= 0) {
                const std::size_t match_end = window.front().best_end;
                const std::int32_t match_id = window.front().best_id;
                if (pos > plain_start) {
                    const auto span = encode_ord(text.substr(plain_start, pos - plain_start),
                                                 max_tokens - ids.size());
                    ids.insert(ids.end(), span.begin(), span.end());
                }
                if (ids.size() >= max_tokens)
                    throw std::invalid_argument("Inkling2-Loop prompt exceeds max_input_length");
                ids.push_back(match_id);
                const std::size_t old_pos = pos;
                const std::size_t new_pos = match_end;
                const std::size_t pop_count = std::min(new_pos - old_pos, window.size());
                std::vector<EndRef> deferred;
                for (std::size_t k = 0; k < pop_count; ++k) {
                    for (const auto& ref : window.front().refs) {
                        if (ref.end_idx >= new_pos)
                            deferred.push_back(ref);
                    }
                    window.pop_front();
                }
                pos = new_pos;
                plain_start = new_pos;
                for (const auto& ref : deferred) {
                    record_match(ref.end_idx,
                                 trie.nodes[static_cast<std::size_t>(ref.node)].dict_link);
                }
            } else {
                if (!window.empty())
                    window.pop_front();
                ++pos;
                const std::size_t remaining = max_tokens - ids.size();
                if (remaining == 0U ||
                    (remaining <= std::numeric_limits<std::size_t>::max() / max_token_bytes &&
                     (pos - plain_start) > remaining * max_token_bytes))
                    throw std::invalid_argument("Inkling2-Loop prompt exceeds max_input_length");
            }
        }
    };

    for (std::size_t i = 0; i < text.size(); ++i) {
        state = trie.step(state, static_cast<unsigned char>(text[i]));
        const std::int32_t match_node = (trie.nodes[static_cast<std::size_t>(state)].token_id >= 0)
                                            ? state
                                            : trie.nodes[static_cast<std::size_t>(state)].dict_link;
        if (match_node >= 0)
            record_match(i, match_node);
        const std::size_t active_start = i + 1U - trie.nodes[static_cast<std::size_t>(state)].depth;
        finalize_before(active_start);
    }
    finalize_before(text.size());
    if (plain_start < text.size()) {
        const auto tail = encode_ord(text.substr(plain_start), max_tokens - ids.size());
        ids.insert(ids.end(), tail.begin(), tail.end());
    }
    return ids;
}

} // namespace

std::vector<std::int32_t> Tokenizer::encode_chat_text(std::string_view text,
                                                      std::size_t max_tokens) const {
    auto ids = encode_with_trie(
        impl_->non_special_trie, impl_->max_token_bytes, text, max_tokens,
        [this](std::string_view s, std::size_t lim) { return encode_ordinary(s, lim); });
    for (const std::int32_t id : ids) {
        if (impl_->special_ids.count(id) != 0U)
            throw std::invalid_argument(
                "Inkling2-Loop chat text produced a reserved special token ID");
    }
    return ids;
}

std::vector<std::int32_t> Tokenizer::encode_with_special(std::string_view text,
                                                         std::size_t max_tokens) const {
    return encode_with_trie(
        impl_->all_added_trie, impl_->max_token_bytes, text, max_tokens,
        [this](std::string_view s, std::size_t lim) { return encode_ordinary(s, lim); });
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids,
                              bool skip_special_tokens) const {
    std::string raw_bytes;
    raw_bytes.reserve(ids.size() * 4U);
    for (const std::int32_t id : ids) {
        if (skip_special_tokens && impl_->special_ids.count(id) != 0)
            continue;
        const auto it = impl_->inverse.find(id);
        if (it == impl_->inverse.end())
            throw std::invalid_argument("Unknown Inkling2-Loop token ID during decode");
        // ByteLevel decode with whole-token fallback when any character is unmapped (applies to
        // retained special tokens too, matching Hugging Face ByteLevel decoder).
        const std::string& tok = it->second;
        std::string mapped;
        mapped.reserve(tok.size());
        bool all_mapped = true;
        std::size_t pos = 0;
        while (pos < tok.size()) {
            const auto lead = static_cast<unsigned char>(tok[pos]);
            std::size_t len = 1;
            if ((lead & 0xE0U) == 0xC0U)
                len = 2;
            else if ((lead & 0xF0U) == 0xE0U)
                len = 3;
            else if ((lead & 0xF8U) == 0xF0U)
                len = 4;
            if (pos + len > tok.size()) {
                all_mapped = false;
                break;
            }
            const std::string sym = tok.substr(pos, len);
            const auto bit = impl_->tok_to_byte.find(sym);
            if (bit == impl_->tok_to_byte.end()) {
                all_mapped = false;
                break;
            }
            mapped.push_back(static_cast<char>(bit->second));
            pos += len;
        }
        raw_bytes.append(all_mapped ? mapped : tok);
    }
    return sanitize_utf8_bytes(raw_bytes);
}

std::int32_t Tokenizer::vocab_size() const {
    return impl_->vocab_size;
}

std::int32_t Tokenizer::added_token_id(std::string_view content) const {
    const auto it = impl_->added_by_content.find(std::string(content));
    if (it == impl_->added_by_content.end())
        throw std::invalid_argument("Missing Inkling2-Loop added token: " + std::string(content));
    return it->second;
}

std::int32_t Tokenizer::special_token_id(std::string_view content) const {
    const auto tid = added_token_id(content);
    if (impl_->special_ids.count(tid) == 0U)
        throw std::invalid_argument("Inkling2-Loop control token is not marked special: " +
                                    std::string(content));
    return tid;
}

bool Tokenizer::is_special_token_id(std::int32_t id) const noexcept {
    return impl_->special_ids.count(id) != 0U;
}

} // namespace trtmc::inkling2_loop

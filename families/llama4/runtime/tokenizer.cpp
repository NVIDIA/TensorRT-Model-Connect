/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama4/runtime/tokenizer.h"

#include "families/llama4/runtime/json.h"
#include "families/llama4/runtime/unicode_classes.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::llama4 {
namespace {

using Id = std::int32_t;
using Json = nlohmann::json;

// o200k_base split regex from OpenAI tiktoken (MIT License; see families/llama4/NOTICE).
constexpr std::string_view kO200kPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

enum CodePointClass : std::uint8_t {
    kOther = 0,
    kUpper = 1,
    kLower = 2,
    kLetter = 3,
    kMark = 4,
    kNumber = 5,
    kSpace = 6,
};

std::uint8_t class_of(char32_t cp) {
    const auto& runs = unicode_classes::kRuns;
    const auto it = std::upper_bound(
        runs.begin(), runs.end(), cp,
        [](char32_t value, const unicode_classes::Run& run) { return value < run.first; });
    return std::prev(it)->cls;
}

[[noreturn]] void invalid_utf8() {
    throw std::invalid_argument("Llama 4 text is not valid UTF-8");
}

void decode_utf8(std::string_view text, std::vector<char32_t>& cps,
                 std::vector<std::size_t>& offsets) {
    cps.clear();
    offsets.clear();
    std::size_t i = 0;
    while (i < text.size()) {
        const auto b0 = static_cast<unsigned char>(text[i]);
        std::size_t length = 0;
        char32_t cp = 0;
        char32_t minimum = 0;
        if (b0 < 0x80) {
            length = 1;
            cp = b0;
        } else if ((b0 & 0xE0) == 0xC0) {
            length = 2;
            cp = b0 & 0x1F;
            minimum = 0x80;
        } else if ((b0 & 0xF0) == 0xE0) {
            length = 3;
            cp = b0 & 0x0F;
            minimum = 0x800;
        } else if ((b0 & 0xF8) == 0xF0) {
            length = 4;
            cp = b0 & 0x07;
            minimum = 0x10000;
        } else {
            invalid_utf8();
        }
        if (i + length > text.size())
            invalid_utf8();
        for (std::size_t k = 1; k < length; ++k) {
            const auto b = static_cast<unsigned char>(text[i + k]);
            if ((b & 0xC0) != 0x80)
                invalid_utf8();
            cp = (cp << 6) | (b & 0x3F);
        }
        if (cp < minimum || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
            invalid_utf8();
        cps.push_back(cp);
        offsets.push_back(i);
        i += length;
    }
    offsets.push_back(text.size());
}

// Rust String::from_utf8_lossy replacement grouping for ByteLevel decoding.
std::string utf8_lossy(std::string_view bytes) {
    constexpr std::string_view kReplacement = "\xEF\xBF\xBD";
    const auto is_cont = [](unsigned char b) { return (b & 0xC0U) == 0x80U; };
    std::string out;
    out.reserve(bytes.size());
    std::size_t i = 0;
    while (i < bytes.size()) {
        const auto b0 = static_cast<unsigned char>(bytes[i]);
        if (b0 < 0x80U) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 1 < bytes.size() && is_cont(static_cast<unsigned char>(bytes[i + 1]))) {
                out.append(bytes.substr(i, 2));
                i += 2;
            } else {
                out.append(kReplacement);
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0U && b0 <= 0xEFU) {
            const bool valid_b1 =
                i + 1 < bytes.size() && is_cont(static_cast<unsigned char>(bytes[i + 1])) &&
                !(b0 == 0xE0U && static_cast<unsigned char>(bytes[i + 1]) < 0xA0U) &&
                !(b0 == 0xEDU && static_cast<unsigned char>(bytes[i + 1]) >= 0xA0U);
            if (valid_b1 && i + 2 < bytes.size() &&
                is_cont(static_cast<unsigned char>(bytes[i + 2]))) {
                out.append(bytes.substr(i, 3));
                i += 3;
            } else {
                out.append(kReplacement);
                i += valid_b1 ? 2 : 1;
            }
            continue;
        }
        if (b0 >= 0xF0U && b0 <= 0xF4U) {
            const bool valid_b1 =
                i + 1 < bytes.size() && is_cont(static_cast<unsigned char>(bytes[i + 1])) &&
                !(b0 == 0xF0U && static_cast<unsigned char>(bytes[i + 1]) < 0x90U) &&
                !(b0 == 0xF4U && static_cast<unsigned char>(bytes[i + 1]) >= 0x90U);
            const bool valid_b2 = valid_b1 && i + 2 < bytes.size() &&
                                  is_cont(static_cast<unsigned char>(bytes[i + 2]));
            if (valid_b2 && i + 3 < bytes.size() &&
                is_cont(static_cast<unsigned char>(bytes[i + 3]))) {
                out.append(bytes.substr(i, 4));
                i += 4;
            } else {
                out.append(kReplacement);
                i += valid_b2 ? 3 : (valid_b1 ? 2 : 1);
            }
            continue;
        }
        out.append(kReplacement);
        ++i;
    }
    return out;
}

class O200kMatcher {
  public:
    explicit O200kMatcher(const std::vector<char32_t>& cps) : cps_(cps), classes_(cps.size()) {
        for (std::size_t i = 0; i < cps.size(); ++i)
            classes_[i] = class_of(cps[i]);
    }

    std::size_t match(std::size_t p) const {
        for (const auto alt : {&O200kMatcher::lower_tail_word, &O200kMatcher::upper_word}) {
            if (const auto end = (this->*alt)(p); end != kNoMatch)
                return end;
        }
        if (is_number(p)) {
            std::size_t end = p + 1;
            while (end < size() && end < p + 3 && is_number(end))
                ++end;
            return end;
        }
        if (const auto end = punctuation(p); end != kNoMatch)
            return end;
        std::size_t run_end = p;
        while (run_end < size() && is_space(run_end))
            ++run_end;
        for (std::size_t r = run_end; r > p; --r) {
            if (is_newline(r - 1))
                return r;
        }
        if (run_end == size())
            return run_end;
        if (run_end - p >= 2)
            return run_end - 1;
        return run_end;
    }

    std::size_t size() const noexcept { return cps_.size(); }

  private:
    static constexpr std::size_t kNoMatch = std::numeric_limits<std::size_t>::max();

    bool is_letter(std::size_t i) const {
        return classes_[i] == kUpper || classes_[i] == kLower || classes_[i] == kLetter;
    }
    bool is_number(std::size_t i) const { return classes_[i] == kNumber; }
    bool is_space(std::size_t i) const { return classes_[i] == kSpace; }
    bool is_newline(std::size_t i) const { return cps_[i] == U'\r' || cps_[i] == U'\n'; }
    bool in_upper(std::size_t i) const {
        return classes_[i] == kUpper || classes_[i] == kLetter || classes_[i] == kMark;
    }
    bool in_lower(std::size_t i) const {
        return classes_[i] == kLower || classes_[i] == kLetter || classes_[i] == kMark;
    }
    bool in_prefix(std::size_t i) const { return !is_newline(i) && !is_letter(i) && !is_number(i); }
    bool in_symbol(std::size_t i) const { return !is_space(i) && !is_letter(i) && !is_number(i); }

    static char32_t fold(char32_t cp) {
        if (cp >= U'A' && cp <= U'Z')
            return cp - U'A' + U'a';
        if (cp == 0x017F)
            return U's';
        return cp;
    }

    std::size_t contraction(std::size_t end) const {
        if (end + 1 >= size() || cps_[end] != U'\'')
            return 0;
        const char32_t first = fold(cps_[end + 1]);
        if (first == U's' || first == U't' || first == U'm' || first == U'd')
            return 2;
        if (end + 2 >= size())
            return 0;
        const char32_t second = fold(cps_[end + 2]);
        if ((first == U'r' && second == U'e') || (first == U'v' && second == U'e') ||
            (first == U'l' && second == U'l'))
            return 3;
        return 0;
    }

    std::size_t lower_tail_from(std::size_t q) const {
        std::size_t upper_end = q;
        while (upper_end < size() && in_upper(upper_end))
            ++upper_end;
        for (std::size_t s = upper_end + 1; s-- > q;) {
            if (s < size() && in_lower(s)) {
                std::size_t end = s + 1;
                while (end < size() && in_lower(end))
                    ++end;
                return end + contraction(end);
            }
        }
        return kNoMatch;
    }

    std::size_t upper_from(std::size_t q) const {
        std::size_t end = q;
        while (end < size() && in_upper(end))
            ++end;
        if (end == q)
            return kNoMatch;
        while (end < size() && in_lower(end))
            ++end;
        return end + contraction(end);
    }

    std::size_t lower_tail_word(std::size_t p) const {
        if (in_prefix(p)) {
            if (const auto end = lower_tail_from(p + 1); end != kNoMatch)
                return end;
        }
        return lower_tail_from(p);
    }

    std::size_t upper_word(std::size_t p) const {
        if (in_prefix(p)) {
            if (const auto end = upper_from(p + 1); end != kNoMatch)
                return end;
        }
        return upper_from(p);
    }

    std::size_t punctuation(std::size_t p) const {
        std::size_t q = p;
        if (cps_[p] == U' ' && p + 1 < size() && in_symbol(p + 1))
            q = p + 1;
        if (!in_symbol(q))
            return kNoMatch;
        std::size_t end = q + 1;
        while (end < size() && in_symbol(end))
            ++end;
        while (end < size() && (is_newline(end) || cps_[end] == U'/'))
            ++end;
        return end;
    }

    const std::vector<char32_t>& cps_;
    std::vector<std::uint8_t> classes_;
};

struct ByteTables {
    std::array<std::string, 256> byte_to_sym;
    std::unordered_map<char32_t, unsigned char> sym_to_byte;

    ByteTables() {
        std::array<bool, 256> printable{};
        for (int b = '!'; b <= '~'; ++b)
            printable[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b)
            printable[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b)
            printable[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const char32_t cp =
                printable[b] ? static_cast<char32_t>(b) : static_cast<char32_t>(256 + extra++);
            std::string utf8;
            if (cp < 0x80) {
                utf8.push_back(static_cast<char>(cp));
            } else {
                utf8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            byte_to_sym[b] = std::move(utf8);
            sym_to_byte.emplace(cp, static_cast<unsigned char>(b));
        }
    }
};

const ByteTables& byte_tables() {
    static const ByteTables tables;
    return tables;
}

std::uint64_t pair_key(Id left, Id right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
           static_cast<std::uint32_t>(right);
}

void require_field(const Json& obj, const char* key, const Json& expected) {
    if (!obj.contains(key) || obj.at(key) != expected)
        throw std::invalid_argument(std::string("Unsupported Llama 4 tokenizer field: ") + key);
}

Id read_id(const Json& value, Id limit) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() >= static_cast<std::uint64_t>(limit))
        throw std::invalid_argument("Llama 4 tokenizer ID is outside model vocabulary");
    return value.get<Id>();
}

void append_id(std::vector<Id>& out, Id id, std::size_t budget) {
    if (out.size() >= budget)
        throw std::invalid_argument("Llama 4 prompt exceeds token budget");
    out.push_back(id);
}

} // namespace

std::vector<std::pair<std::size_t, std::size_t>> o200k_split(std::string_view text) {
    std::vector<char32_t> cps;
    std::vector<std::size_t> offsets;
    decode_utf8(text, cps, offsets);
    const O200kMatcher matcher(cps);
    std::vector<std::pair<std::size_t, std::size_t>> pieces;
    std::size_t p = 0;
    while (p < matcher.size()) {
        const std::size_t end = matcher.match(p);
        pieces.emplace_back(offsets[p], offsets[end]);
        p = end;
    }
    return pieces;
}

struct Tokenizer::State {
    struct Merge {
        std::size_t rank;
        Id token;
    };

    Id bos{};
    Id vocab_size{};
    std::size_t max_token_bytes{1};
    std::unordered_map<std::string, Id> vocab;
    std::vector<std::string> inverse;
    std::array<Id, 256> byte_to_id{};
    std::unordered_map<std::uint64_t, Merge> merges;
    std::array<std::vector<std::pair<std::string, Id>>, 256> added_by_first;
    std::unordered_set<Id> special;

    State(std::string_view serialized, Id model_vocab_size) {
        if (model_vocab_size <= 0)
            throw std::invalid_argument("Llama 4 model_vocab_size must be positive");
        const auto root = parse_no_duplicates(serialized);
        require_field(root, "version", "1.0");
        require_field(root, "normalizer", nullptr);
        require_field(root, "truncation", nullptr);
        require_field(root, "padding", nullptr);

        const auto& pre = root.at("pre_tokenizer");
        require_field(pre, "type", "Sequence");
        const auto& pre_parts = pre.at("pretokenizers");
        if (!pre_parts.is_array() || pre_parts.size() != 2)
            throw std::invalid_argument("Llama 4 requires Split + ByteLevel pre_tokenizer");
        require_field(pre_parts[0], "type", "Split");
        require_field(pre_parts[0], "behavior", "Isolated");
        require_field(pre_parts[0], "invert", false);
        require_field(pre_parts[0].at("pattern"), "Regex", std::string(kO200kPattern));
        require_field(pre_parts[1], "type", "ByteLevel");
        require_field(pre_parts[1], "add_prefix_space", false);
        require_field(pre_parts[1], "use_regex", false);
        require_field(root.at("decoder"), "type", "ByteLevel");

        const auto& model = root.at("model");
        require_field(model, "type", "BPE");
        for (const char* key :
             {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"})
            require_field(model, key, nullptr);
        require_field(model, "byte_fallback", false);
        require_field(model, "fuse_unk", false);
        require_field(model, "ignore_merges", true);

        const auto& raw_vocab = model.at("vocab");
        if (!raw_vocab.is_object() || raw_vocab.empty() ||
            raw_vocab.size() > static_cast<std::size_t>(model_vocab_size))
            throw std::invalid_argument("Invalid Llama 4 base vocabulary");
        inverse.resize(static_cast<std::size_t>(model_vocab_size));
        vocab.reserve(raw_vocab.size());
        for (const auto& [word, val] : raw_vocab.items()) {
            const Id id = read_id(val, model_vocab_size);
            if (word.empty() || !inverse[id].empty() ||
                static_cast<std::size_t>(id) >= raw_vocab.size())
                throw std::invalid_argument("Llama 4 base vocabulary IDs must be contiguous");
            inverse[id] = word;
            max_token_bytes = std::max(max_token_bytes, word.size());
            vocab.emplace(word, id);
        }

        const auto& bt = byte_tables();
        for (int b = 0; b < 256; ++b) {
            const auto it = vocab.find(bt.byte_to_sym[b]);
            if (it == vocab.end())
                throw std::invalid_argument("Llama 4 vocabulary missing ByteLevel byte symbol");
            byte_to_id[b] = it->second;
        }

        const auto& raw_merges = model.at("merges");
        if (!raw_merges.is_array())
            throw std::invalid_argument("Llama 4 merges must be an array");
        merges.reserve(raw_merges.size());
        for (std::size_t rank = 0; rank < raw_merges.size(); ++rank) {
            const auto& rule = raw_merges[rank];
            if (!rule.is_array() || rule.size() != 2 || !rule[0].is_string() ||
                !rule[1].is_string())
                throw std::invalid_argument("Llama 4 merge rule must be a pair of strings");
            const auto& a = rule[0].get_ref<const std::string&>();
            const auto& b = rule[1].get_ref<const std::string&>();
            const auto left = vocab.find(a);
            const auto right = vocab.find(b);
            const auto merged = vocab.find(a + b);
            if (left == vocab.end() || right == vocab.end() || merged == vocab.end() ||
                !merges.emplace(pair_key(left->second, right->second), Merge{rank, merged->second})
                     .second)
                throw std::invalid_argument("Invalid or duplicate Llama 4 BPE merge");
        }

        const auto& added = root.at("added_tokens");
        if (!added.is_array())
            throw std::invalid_argument("Llama 4 added_tokens must be an array");
        std::unordered_set<std::string> seen_added;
        std::size_t next_id = raw_vocab.size();
        for (const auto& item : added) {
            for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"})
                require_field(item, flag, false);
            if (!item.contains("special") || !item.at("special").is_boolean())
                throw std::invalid_argument("Llama 4 added token special must be boolean");
            const Id id = read_id(item.at("id"), model_vocab_size);
            if (!item.at("content").is_string())
                throw std::invalid_argument("Llama 4 added token content must be string");
            const auto& word = item.at("content").get_ref<const std::string&>();
            if (word.empty() || !seen_added.insert(word).second ||
                (!inverse[id].empty() && inverse[id] != word))
                throw std::invalid_argument("Invalid Llama 4 added token identity");
            if (inverse[id].empty()) {
                if (static_cast<std::size_t>(id) != next_id || vocab.count(word) != 0)
                    throw std::invalid_argument("Llama 4 added token IDs must be contiguous");
                ++next_id;
                inverse[id] = word;
            }
            max_token_bytes = std::max(max_token_bytes, word.size());
            added_by_first[static_cast<unsigned char>(word[0])].emplace_back(word, id);
            if (item.at("special").get<bool>())
                special.insert(id);
        }
        for (auto& bucket : added_by_first) {
            std::sort(bucket.begin(), bucket.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        }
        vocab_size = static_cast<Id>(next_id);

        const auto& post = root.at("post_processor");
        require_field(post, "type", "Sequence");
        const auto& processors = post.at("processors");
        if (!processors.is_array() || processors.size() != 2)
            throw std::invalid_argument("Llama 4 post_processor requires ByteLevel + Template");
        require_field(processors[0], "type", "ByteLevel");
        const auto& tmpl = processors[1];
        require_field(tmpl, "type", "TemplateProcessing");
        const auto& specials = tmpl.at("special_tokens");
        if (!specials.is_object() || specials.size() != 1)
            throw std::invalid_argument("Invalid Llama 4 template special_tokens");
        const auto first = specials.begin();
        const auto& sym = first.key();
        const auto& ids = first.value().at("ids");
        if (!ids.is_array() || ids.size() != 1)
            throw std::invalid_argument("Invalid Llama 4 template BOS ID");
        bos = read_id(ids[0], vocab_size);
        require_field(first.value(), "id", sym);
        require_field(first.value(), "tokens", Json::array({sym}));
        require_field(tmpl, "single",
                      Json::array({{{"SpecialToken", {{"id", sym}, {"type_id", 0}}}},
                                   {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}}));
        if (inverse[bos] != sym || special.count(bos) == 0)
            throw std::invalid_argument("Llama 4 template BOS must be an added special token");
    }

    void encode_piece(std::string_view piece, std::vector<Id>& out, std::size_t budget) const {
        if (piece.empty())
            return;
        const auto& bt = byte_tables();
        std::string whole;
        whole.reserve(piece.size() * 2);
        for (const char c : piece)
            whole += bt.byte_to_sym[static_cast<unsigned char>(c)];
        if (const auto it = vocab.find(whole); it != vocab.end()) {
            append_id(out, it->second, budget);
            return;
        }
        const std::size_t n = piece.size();
        struct Node {
            std::size_t prev;
            std::size_t next;
            Id token;
        };
        std::vector<Node> nodes;
        nodes.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            nodes.push_back(
                {i == 0 ? n : i - 1, i + 1, byte_to_id[static_cast<unsigned char>(piece[i])]});
        }
        using Candidate = std::tuple<std::size_t, std::size_t, Id, Id>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> pq;
        const auto push = [&](std::size_t idx) {
            if (idx == n || nodes[idx].next == n)
                return;
            const Id a = nodes[idx].token;
            const Id b = nodes[nodes[idx].next].token;
            const auto it = merges.find(pair_key(a, b));
            if (it != merges.end())
                pq.emplace(it->second.rank, idx, a, b);
        };
        for (std::size_t i = 0; i + 1 < n; ++i)
            push(i);
        while (!pq.empty()) {
            const auto [rank, left, a, b] = pq.top();
            pq.pop();
            auto& cur = nodes[left];
            const std::size_t right = cur.next;
            if (cur.token != a || right == n || nodes[right].token != b)
                continue;
            cur.token = merges.at(pair_key(a, b)).token;
            cur.next = nodes[right].next;
            nodes[right].token = -1;
            if (cur.next != n)
                nodes[cur.next].prev = left;
            push(cur.prev);
            push(left);
        }
        for (std::size_t i = 0; i != n; i = nodes[i].next)
            append_id(out, nodes[i].token, budget);
    }

    void encode_ordinary(std::string_view text, std::vector<Id>& out, std::size_t budget) const {
        if (text.empty())
            return;
        for (const auto& [begin, end] : o200k_split(text))
            encode_piece(text.substr(begin, end - begin), out, budget);
    }
};

Tokenizer::Tokenizer(std::string_view serialized_json, std::int32_t model_vocab_size)
    : state_(std::make_unique<State>(serialized_json, model_vocab_size)) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Id Tokenizer::vocab_size() const noexcept {
    return state_->vocab_size;
}

Id Tokenizer::bos_id() const noexcept {
    return state_->bos;
}

std::size_t Tokenizer::max_token_bytes() const noexcept {
    return state_->max_token_bytes;
}

std::size_t Tokenizer::max_added_token_bytes() const noexcept {
    std::size_t best = 0;
    for (const auto& bucket : state_->added_by_first) {
        for (const auto& [word, id] : bucket) {
            (void)id;
            best = std::max(best, word.size());
        }
    }
    return best;
}

bool Tokenizer::is_special(Id id) const noexcept {
    return state_->special.count(id) != 0;
}

std::optional<Id> Tokenizer::special_token_id(std::string_view literal) const {
    if (literal.empty())
        return std::nullopt;
    const auto& bucket = state_->added_by_first[static_cast<unsigned char>(literal[0])];
    for (const auto& [word, id] : bucket) {
        if (word == literal && state_->special.count(id) != 0)
            return id;
    }
    return std::nullopt;
}

bool Tokenizer::contains_added_token(std::string_view text) const {
    for (std::size_t pos = 0; pos < text.size(); ++pos) {
        const auto& bucket = state_->added_by_first[static_cast<unsigned char>(text[pos])];
        for (const auto& [word, id] : bucket) {
            if (text.compare(pos, word.size(), word) == 0)
                return true;
        }
    }
    return false;
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<Id>& out,
                                std::size_t budget) const {
    if (text.empty())
        return;
    if (out.size() >= budget || (text.size() - 1) / state_->max_token_bytes >= budget - out.size())
        throw std::invalid_argument("Llama 4 text exceeds token budget");
    state_->encode_ordinary(text, out, budget);
}

std::vector<Id> Tokenizer::encode(std::string_view text, std::size_t budget, bool add_bos) const {
    std::vector<char32_t> cps;
    std::vector<std::size_t> offsets;
    decode_utf8(text, cps, offsets);
    std::vector<Id> ids;
    if (add_bos)
        append_id(ids, state_->bos, budget);
    std::size_t seg_start = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const auto& bucket = state_->added_by_first[static_cast<unsigned char>(text[pos])];
        Id matched_id = -1;
        std::size_t matched_len = 0;
        for (const auto& [word, id] : bucket) {
            if (text.compare(pos, word.size(), word) == 0) {
                matched_id = id;
                matched_len = word.size();
                break; // sorted longest first
            }
        }
        if (matched_id < 0) {
            ++pos;
            continue;
        }
        if (pos > seg_start)
            state_->encode_ordinary(text.substr(seg_start, pos - seg_start), ids, budget);
        append_id(ids, matched_id, budget);
        pos += matched_len;
        seg_start = pos;
    }
    if (seg_start < text.size())
        state_->encode_ordinary(text.substr(seg_start), ids, budget);
    return ids;
}

std::string Tokenizer::decode(const std::vector<Id>& ids, bool skip_special_tokens) const {
    const auto& bt = byte_tables();
    std::string raw_bytes;
    for (const Id id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= state_->inverse.size())
            throw std::invalid_argument("Llama 4 token ID out of range");
        if (state_->inverse[id].empty())
            continue;
        if (skip_special_tokens && state_->special.count(id) != 0)
            continue;
        const std::string& token_str = state_->inverse[id];
        std::vector<char32_t> cps;
        std::vector<std::size_t> offsets;
        decode_utf8(token_str, cps, offsets);
        const std::size_t start = raw_bytes.size();
        bool all_mapped = true;
        for (const char32_t cp : cps) {
            const auto it = bt.sym_to_byte.find(cp);
            if (it == bt.sym_to_byte.end()) {
                all_mapped = false;
                break;
            }
            raw_bytes.push_back(static_cast<char>(it->second));
        }
        if (!all_mapped) {
            raw_bytes.resize(start);
            raw_bytes.append(token_str);
        }
    }
    return utf8_lossy(raw_bytes);
}

} // namespace trtmc::llama4

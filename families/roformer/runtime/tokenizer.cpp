/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roformer/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace trtmc::roformer {

namespace {

constexpr std::size_t kMaxMerges = 65536;
constexpr std::size_t kMaxVocabSectionBytes = 16U * 1024U * 1024U;
constexpr std::size_t kMaxSplitsSectionBytes = 8U * 1024U * 1024U;
constexpr std::array<std::string_view, 5> kSpecialTokens = {"[PAD]", "[UNK]", "[CLS]", "[SEP]",
                                                            "[MASK]"};

bool is_disallowed_token_codepoint(std::uint32_t cp) noexcept {
    if (cp <= 0x20U || cp == 0x7FU || (cp >= 0x80U && cp <= 0x9FU))
        return true;
    return cp == 0x00A0U || cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) || cp == 0x2028U ||
           cp == 0x2029U || cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

bool contains_disallowed_token_char(std::string_view s) {
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80U) {
            if (is_disallowed_token_codepoint(b0))
                return true;
            ++i;
            continue;
        }
        std::size_t width = (b0 & 0xE0U) == 0xC0U ? 2 : ((b0 & 0xF0U) == 0xE0U ? 3 : 4);
        std::uint32_t cp = b0 & (width == 2 ? 0x1FU : (width == 3 ? 0x0FU : 0x07U));
        for (std::size_t k = 1; k < width; ++k)
            cp = (cp << 6U) | (static_cast<unsigned char>(s[i + k]) & 0x3FU);
        if (is_disallowed_token_codepoint(cp))
            return true;
        i += width;
    }
    return false;
}

bool is_ascii_digit(unsigned char byte) noexcept {
    return byte >= '0' && byte <= '9';
}

bool is_single_atom_char(unsigned char byte) noexcept {
    switch (byte) {
    case 'N':
    case 'O':
    case 'S':
    case 'P':
    case 'F':
    case 'I':
    case 'b':
    case 'c':
    case 'n':
    case 'o':
    case 's':
    case 'p':
    case '(':
    case ')':
    case '.':
    case '=':
    case '#':
    case '-':
    case '+':
    case '\\':
    case '/':
    case ':':
    case '~':
    case '@':
    case '?':
    case '>':
    case '*':
    case '$':
        return true;
    default:
        return is_ascii_digit(byte);
    }
}

// Validate strict UTF-8 (rejecting NUL bytes, overlong encodings, surrogates, > U+10FFFF)
// and return the number of Unicode scalar values.
std::size_t validate_utf8_count_codepoints(std::string_view text, const char* label) {
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument(std::string("RoFormer ") + label + " contains a raw NUL byte");

    std::size_t count = 0;
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        const auto b0 = static_cast<unsigned char>(text[i]);
        if (b0 < 0x80U) {
            ++i;
            ++count;
            continue;
        }
        std::size_t width = 0;
        std::uint32_t cp = 0;
        std::uint32_t min_cp = 0;
        if ((b0 & 0xE0U) == 0xC0U) {
            width = 2;
            cp = b0 & 0x1FU;
            min_cp = 0x80U;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            width = 3;
            cp = b0 & 0x0FU;
            min_cp = 0x800U;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            width = 4;
            cp = b0 & 0x07U;
            min_cp = 0x10000U;
        } else {
            throw std::invalid_argument(std::string("RoFormer ") + label + " is not valid UTF-8");
        }
        if (i + width > n)
            throw std::invalid_argument(std::string("RoFormer ") + label + " has truncated UTF-8");
        for (std::size_t k = 1; k < width; ++k) {
            const auto bk = static_cast<unsigned char>(text[i + k]);
            if ((bk & 0xC0U) != 0x80U)
                throw std::invalid_argument(std::string("RoFormer ") + label +
                                            " has invalid UTF-8 continuation byte");
            cp = (cp << 6U) | (bk & 0x3FU);
        }
        if (cp < min_cp || cp > 0x10FFFFU || (cp >= 0xD800U && cp <= 0xDFFFU))
            throw std::invalid_argument(std::string("RoFormer ") + label +
                                        " has invalid Unicode scalar value");
        i += width;
        ++count;
    }
    return count;
}

std::string pair_key(std::string_view left, std::string_view right) {
    std::string key;
    key.reserve(left.size() + 1 + right.size());
    key.append(left);
    key.push_back('\x1f');
    key.append(right);
    return key;
}

std::vector<std::string> atomwise_tokenize(std::string_view s, std::size_t max_atoms) {
    std::vector<std::string> tokens;
    const std::size_t n = s.size();
    std::size_t i = 0;
    std::size_t cached_close = std::string_view::npos;
    bool no_more_close = false;
    const auto push_atom = [&](std::string_view atom) {
        if (tokens.size() >= max_atoms)
            throw std::invalid_argument("RoFormer tokenized input exceeds sequence_length");
        tokens.emplace_back(atom);
    };
    while (i < n) {
        const auto ch = static_cast<unsigned char>(s[i]);
        if (ch == '[') {
            if (!no_more_close) {
                if (cached_close == std::string_view::npos || cached_close <= i)
                    cached_close = s.find(']', i + 1);
                if (cached_close == std::string_view::npos) {
                    no_more_close = true;
                } else if (cached_close > i + 1) {
                    push_atom(s.substr(i, cached_close - i + 1));
                    i = cached_close + 1;
                    continue;
                }
            }
            ++i;
        } else if (ch == 'B') {
            if (i + 1 < n && s[i + 1] == 'r') {
                push_atom("Br");
                i += 2;
            } else {
                push_atom("B");
                ++i;
            }
        } else if (ch == 'C') {
            if (i + 1 < n && s[i + 1] == 'l') {
                push_atom("Cl");
                i += 2;
            } else {
                push_atom("C");
                ++i;
            }
        } else if (ch == '%') {
            if (i + 2 < n && is_ascii_digit(static_cast<unsigned char>(s[i + 1])) &&
                is_ascii_digit(static_cast<unsigned char>(s[i + 2]))) {
                push_atom(s.substr(i, 3));
                i += 3;
            } else {
                ++i;
            }
        } else if (is_single_atom_char(ch)) {
            push_atom(s.substr(i, 1));
            ++i;
        } else {
            ++i;
        }
    }
    return tokens;
}

template <typename EmitFn>
void for_each_space_piece(std::string_view s, EmitFn&& emit) {
    std::size_t start = 0;
    while (true) {
        const auto pos = s.find(' ', start);
        if (pos == std::string_view::npos) {
            emit(s.substr(start));
            break;
        }
        emit(s.substr(start, pos - start));
        start = pos + 1;
    }
}

template <typename SegmentFn>
void for_each_special_or_plain_segment(std::string_view text, SegmentFn&& on_segment) {
    const std::size_t n = text.size();
    std::size_t plain_start = 0;
    std::size_t cur = 0;
    while (cur < n) {
        std::string_view matched{};
        for (const auto sp : kSpecialTokens) {
            if (cur + sp.size() <= n && text.substr(cur, sp.size()) == sp) {
                if (sp.size() > matched.size())
                    matched = sp;
            }
        }
        if (!matched.empty()) {
            if (cur > plain_start)
                on_segment(text.substr(plain_start, cur - plain_start), false);
            on_segment(matched, true);
            cur += matched.size();
            plain_start = cur;
        } else {
            ++cur;
        }
    }
    if (plain_start < n)
        on_segment(text.substr(plain_start), false);
}

} // namespace

SmilesSpeTokenizer::SmilesSpeTokenizer(std::vector<std::string> id_to_token,
                                       std::unordered_map<std::string, std::int32_t> token_to_id,
                                       std::unordered_map<std::string, int> pair_ranks,
                                       std::size_t max_merge_span, RuntimeConfig config)
    : id_to_token_(std::move(id_to_token)), token_to_id_(std::move(token_to_id)),
      pair_ranks_(std::move(pair_ranks)), max_merge_span_(max_merge_span),
      config_(std::move(config)) {}

std::unique_ptr<SmilesSpeTokenizer> SmilesSpeTokenizer::create(std::string_view vocab_data,
                                                               std::string_view splits_data,
                                                               const RuntimeConfig& config) {
    if (config.vocab_size < 5 || config.vocab_size > 262144)
        throw std::invalid_argument("RoFormer vocab_size is outside supported bounds");
    if (vocab_data.empty())
        throw std::invalid_argument("RoFormer vocab.txt is empty");
    if (vocab_data.size() > kMaxVocabSectionBytes)
        throw std::invalid_argument("RoFormer vocab.txt exceeds byte bounds");
    if (splits_data.empty())
        throw std::invalid_argument("RoFormer splits.txt contains no merge rules");
    if (splits_data.size() > kMaxSplitsSectionBytes)
        throw std::invalid_argument("RoFormer splits.txt exceeds byte bounds");
    validate_utf8_count_codepoints(vocab_data, "vocab.txt");
    validate_utf8_count_codepoints(splits_data, "splits.txt");
    if (vocab_data.find('\r') != std::string_view::npos)
        throw std::invalid_argument("RoFormer vocab.txt must not contain CR");

    const auto expected_vocab = static_cast<std::size_t>(config.vocab_size);
    std::vector<std::string> id_to_token;
    id_to_token.reserve(expected_vocab);
    std::unordered_map<std::string, std::int32_t> token_to_id;
    token_to_id.reserve(expected_vocab);
    std::size_t pos = 0;
    while (pos < vocab_data.size()) {
        const auto nl = vocab_data.find('\n', pos);
        const auto line = nl == std::string_view::npos ? vocab_data.substr(pos)
                                                       : vocab_data.substr(pos, nl - pos);
        pos = nl == std::string_view::npos ? vocab_data.size() : nl + 1;
        if (line.empty())
            throw std::invalid_argument("RoFormer vocab.txt contains an empty token line");
        if (id_to_token.size() >= expected_vocab)
            throw std::invalid_argument("RoFormer vocab.txt size disagrees with runtime.json");
        if (contains_disallowed_token_char(line))
            throw std::invalid_argument(
                "RoFormer vocab.txt token contains whitespace or control character");
        const auto next_id = static_cast<std::int32_t>(id_to_token.size());
        if (!token_to_id.emplace(std::string(line), next_id).second)
            throw std::invalid_argument("Duplicate token in RoFormer vocab.txt: " +
                                        std::string(line));
        id_to_token.emplace_back(line);
    }

    if (id_to_token.size() != expected_vocab)
        throw std::invalid_argument("RoFormer vocab.txt size disagrees with runtime.json");

    const std::array<std::pair<std::string_view, std::int32_t>, 5> expected_specials = {{
        {"[PAD]", config.pad_token_id},
        {"[UNK]", config.unk_token_id},
        {"[CLS]", config.cls_token_id},
        {"[SEP]", config.sep_token_id},
        {"[MASK]", config.mask_token_id},
    }};
    for (const auto& [literal, expected_id] : expected_specials) {
        const auto it = token_to_id.find(std::string(literal));
        if (it == token_to_id.end() || it->second != expected_id)
            throw std::invalid_argument("RoFormer vocab.txt special token mismatch for " +
                                        std::string(literal));
    }

    const std::size_t splits_end = (!splits_data.empty() && splits_data.back() == '\n')
                                       ? splits_data.size() - 1
                                       : splits_data.size();
    std::vector<std::pair<std::string, std::string>> raw_rules;
    std::size_t spos = 0;
    while (true) {
        const auto nl = splits_data.find('\n', spos);
        const bool at_last = (nl == std::string_view::npos || nl >= splits_end);
        auto line = at_last ? splits_data.substr(spos, splits_end - spos)
                            : splits_data.substr(spos, nl - spos);
        while (!line.empty() && (line.front() == ' ' || line.front() == '\r'))
            line.remove_prefix(1);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\r'))
            line.remove_suffix(1);
        const auto sp = line.find(' ');
        if (sp == std::string_view::npos || sp == 0 || sp + 1 >= line.size() ||
            line.find(' ', sp + 1) != std::string_view::npos) {
            throw std::invalid_argument("Invalid RoFormer splits.txt merge rule");
        }
        const auto left = line.substr(0, sp);
        const auto right = line.substr(sp + 1);
        for (const auto part : {left, right}) {
            if (contains_disallowed_token_char(part))
                throw std::invalid_argument("Invalid character in RoFormer splits.txt merge rule");
        }
        raw_rules.emplace_back(std::string(left), std::string(right));
        if (raw_rules.size() > kMaxMerges)
            throw std::invalid_argument("RoFormer splits.txt exceeds merge limit");
        if (at_last)
            break;
        spos = nl + 1;
    }
    if (raw_rules.empty())
        throw std::invalid_argument("RoFormer splits.txt contains no merge rules");

    std::unordered_map<std::string, int> pair_ranks;
    pair_ranks.reserve(raw_rules.size());
    std::vector<std::pair<std::string, std::string>> unique_rules;
    unique_rules.reserve(raw_rules.size());
    for (std::size_t i = 0; i < raw_rules.size(); ++i) {
        const auto& [left, right] = raw_rules[i];
        if (pair_ranks.emplace(pair_key(left, right), static_cast<int>(i)).second)
            unique_rules.emplace_back(left, right);
    }

    // Sort unique rules by merged byte length ascending so operands formed by later-ranked rules
    // are evaluated before rules that consume them.
    std::sort(unique_rules.begin(), unique_rules.end(), [](const auto& a, const auto& b) {
        return (a.first.size() + a.second.size()) < (b.first.size() + b.second.size());
    });
    std::unordered_map<std::string, std::size_t> span_of;
    std::size_t max_merge_span = 1;
    for (const auto& [left, right] : unique_rules) {
        const std::size_t lspan = span_of.count(left) ? span_of[left] : 1U;
        const std::size_t rspan = span_of.count(right) ? span_of[right] : 1U;
        const std::size_t combined = lspan + rspan;
        const std::string merged = left + right;
        span_of[merged] = std::max(span_of[merged], combined);
        max_merge_span = std::max(max_merge_span, combined);
    }

    return std::unique_ptr<SmilesSpeTokenizer>(
        new SmilesSpeTokenizer(std::move(id_to_token), std::move(token_to_id),
                               std::move(pair_ranks), max_merge_span, config));
}

void SmilesSpeTokenizer::append_spe_segment_ids(std::string_view segment,
                                                std::size_t max_sequence_length,
                                                std::vector<std::int32_t>& ids) const {
    const auto emit_piece = [&](std::string_view piece) {
        if (ids.size() + 1 >= max_sequence_length)
            throw std::invalid_argument("RoFormer tokenized input exceeds sequence_length");
        const auto it = token_to_id_.find(std::string(piece));
        ids.push_back(it != token_to_id_.end() ? it->second : config_.unk_token_id);
    };

    const std::size_t cp_count = validate_utf8_count_codepoints(segment, "input text");
    if (cp_count == 1) {
        for_each_space_piece(segment, emit_piece);
        return;
    }

    if (ids.size() + 1 >= max_sequence_length)
        throw std::invalid_argument("RoFormer tokenized input exceeds sequence_length");
    const std::size_t remaining_tokens = (max_sequence_length - 1) - ids.size();
    const std::size_t max_atoms = (remaining_tokens > (std::size_t(-1) / max_merge_span_))
                                      ? std::size_t(-1)
                                      : remaining_tokens * max_merge_span_;
    auto word = atomwise_tokenize(segment, max_atoms);
    const std::size_t n = word.size();
    if (n == 0) {
        emit_piece("");
        return;
    }
    if (n == 1) {
        for_each_space_piece(word[0], emit_piece);
        return;
    }

    std::vector<int> prev(n);
    std::vector<int> next(n);
    std::vector<std::uint32_t> ver(n, 0);
    std::vector<bool> alive(n, true);
    for (std::size_t i = 0; i < n; ++i) {
        prev[i] = static_cast<int>(i) - 1;
        next[i] = (i + 1 < n) ? static_cast<int>(i + 1) : -1;
    }

    using Entry = std::tuple<int, int, int, std::uint32_t, std::uint32_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;

    const auto maybe_push = [&](int l) {
        if (l < 0 || !alive[static_cast<std::size_t>(l)])
            return;
        const int r = next[static_cast<std::size_t>(l)];
        if (r < 0 || !alive[static_cast<std::size_t>(r)])
            return;
        const auto it = pair_ranks_.find(
            pair_key(word[static_cast<std::size_t>(l)], word[static_cast<std::size_t>(r)]));
        if (it != pair_ranks_.end()) {
            heap.emplace(it->second, l, r, ver[static_cast<std::size_t>(l)],
                         ver[static_cast<std::size_t>(r)]);
        }
    };

    for (std::size_t i = 0; i + 1 < n; ++i)
        maybe_push(static_cast<int>(i));

    const auto is_valid = [&](const Entry& e) {
        const auto [rk, l, r, vl, vr] = e;
        (void)rk;
        const auto ul = static_cast<std::size_t>(l);
        const auto ur = static_cast<std::size_t>(r);
        return alive[ul] && alive[ur] && next[ul] == r && ver[ul] == vl && ver[ur] == vr;
    };

    while (!heap.empty()) {
        while (!heap.empty() && !is_valid(heap.top()))
            heap.pop();
        if (heap.empty())
            break;
        const int cur_rank = std::get<0>(heap.top());
        std::vector<std::pair<int, int>> batch;
        while (!heap.empty() && std::get<0>(heap.top()) == cur_rank) {
            const Entry e = heap.top();
            heap.pop();
            if (is_valid(e))
                batch.emplace_back(std::get<1>(e), std::get<2>(e));
        }

        std::vector<int> touched;
        int last_merged_right = -1;
        for (const auto& [l, r] : batch) {
            const auto ul = static_cast<std::size_t>(l);
            const auto ur = static_cast<std::size_t>(r);
            if (l == last_merged_right || !alive[ul] || !alive[ur] || next[ul] != r)
                continue;
            word[ul] += word[ur];
            std::string{}.swap(word[ur]);
            ++ver[ul];
            alive[ur] = false;
            const int nr = next[ur];
            next[ul] = nr;
            if (nr >= 0)
                prev[static_cast<std::size_t>(nr)] = l;
            last_merged_right = r;
            touched.push_back(l);
        }
        for (const int l : touched) {
            const auto ul = static_cast<std::size_t>(l);
            if (alive[ul]) {
                if (prev[ul] >= 0)
                    maybe_push(prev[ul]);
                maybe_push(l);
            }
        }
    }

    int cur = 0;
    while (cur >= 0) {
        const auto ucur = static_cast<std::size_t>(cur);
        if (alive[ucur])
            for_each_space_piece(word[ucur], emit_piece);
        cur = next[ucur];
    }
}

std::vector<std::int32_t> SmilesSpeTokenizer::encode_framed(std::string_view text,
                                                            std::size_t max_sequence_length) const {
    if (max_sequence_length < 2)
        throw std::invalid_argument("RoFormer max_sequence_length must be at least 2");
    const std::size_t max_input_bytes =
        std::max<std::size_t>(4096U, max_sequence_length * std::size_t{64});
    if (text.size() > max_input_bytes)
        throw std::invalid_argument("RoFormer input text exceeds maximum byte budget");
    validate_utf8_count_codepoints(text, "input text");

    std::vector<std::int32_t> ids;
    ids.reserve(std::min<std::size_t>(max_sequence_length, text.size() + 2));
    ids.push_back(config_.cls_token_id);

    for_each_special_or_plain_segment(text, [&](std::string_view seg_text, bool is_special) {
        if (seg_text.empty())
            return;
        if (is_special) {
            if (ids.size() + 1 >= max_sequence_length)
                throw std::invalid_argument("RoFormer tokenized input exceeds sequence_length");
            ids.push_back(token_to_id_.at(std::string(seg_text)));
            return;
        }
        append_spe_segment_ids(seg_text, max_sequence_length, ids);
    });

    if (ids.size() + 1 > max_sequence_length)
        throw std::invalid_argument("RoFormer tokenized input exceeds sequence_length");
    ids.push_back(config_.sep_token_id);
    return ids;
}

} // namespace trtmc::roformer

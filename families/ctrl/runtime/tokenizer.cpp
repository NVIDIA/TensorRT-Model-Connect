/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ctrl/runtime/tokenizer.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::ctrl {
namespace {

constexpr std::string_view kUnknown = "<unk>";
constexpr std::string_view kEndOfWord = "</w>";
constexpr std::size_t kMaxTextBytes = 1024 * 1024;
constexpr std::size_t kNoSymbol = std::numeric_limits<std::size_t>::max();

std::uint32_t read_codepoint(std::string_view text, std::size_t& cursor) {
    const auto first = static_cast<unsigned char>(text[cursor++]);
    if (first < 0x80)
        return first;

    std::uint32_t value = 0;
    std::uint32_t minimum = 0;
    std::size_t remaining = 0;
    if (first >= 0xC2 && first <= 0xDF) {
        value = first & 0x1F;
        minimum = 0x80;
        remaining = 1;
    } else if (first >= 0xE0 && first <= 0xEF) {
        value = first & 0x0F;
        minimum = 0x800;
        remaining = 2;
    } else if (first >= 0xF0 && first <= 0xF4) {
        value = first & 0x07;
        minimum = 0x10000;
        remaining = 3;
    } else {
        throw std::invalid_argument("CTRL prompt contains invalid UTF-8");
    }
    if (remaining > text.size() - cursor)
        throw std::invalid_argument("CTRL prompt contains truncated UTF-8");
    while (remaining-- > 0) {
        const auto next = static_cast<unsigned char>(text[cursor++]);
        if ((next & 0xC0) != 0x80)
            throw std::invalid_argument("CTRL prompt contains invalid UTF-8");
        value = (value << 6) | (next & 0x3F);
    }
    if (value < minimum || value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF))
        throw std::invalid_argument("CTRL prompt contains invalid UTF-8");
    return value;
}

bool is_space(std::uint32_t value) {
    // Unicode White_Space, used by the reference tokenizer's regex.
    return (value >= 0x09 && value <= 0x0D) || value == 0x20 || value == 0x85 || value == 0xA0 ||
           value == 0x1680 || (value >= 0x2000 && value <= 0x200A) || value == 0x2028 ||
           value == 0x2029 || value == 0x202F || value == 0x205F || value == 0x3000;
}

bool is_strip_space(std::uint32_t value) {
    // Python str.strip also treats the four ASCII information separators as whitespace.
    return is_space(value) || (value >= 0x1C && value <= 0x1F);
}

std::string pair_key(std::string_view left, std::string_view right) {
    std::string key(left);
    key.push_back('\0');
    key.append(right);
    return key;
}

bool valid_symbol(const std::string& value) {
    return !value.empty() && value.find('\0') == std::string::npos;
}

void emit(std::vector<std::int32_t>& ids, std::int32_t id, std::size_t max_tokens) {
    if (ids.size() == max_tokens)
        throw std::invalid_argument("CTRL prompt exceeds the available token budget");
    ids.push_back(id);
}

struct Symbol {
    std::string text;
    std::size_t previous{kNoSymbol};
    std::size_t next{kNoSymbol};
    bool alive{true};
};

struct Candidate {
    std::size_t rank;
    std::size_t left;
    std::size_t right;

    bool operator<(const Candidate& other) const {
        return rank > other.rank || (rank == other.rank && left > other.left);
    }
};

} // namespace

struct Tokenizer::Impl {
    std::unordered_map<std::string, std::int32_t> vocab;
    std::vector<std::string> tokens;
    std::unordered_map<std::string, std::size_t> ranks;
    std::int32_t unknown{};

    explicit Impl(std::string_view data) {
        std::vector<std::unordered_set<std::string>> keys;
        const auto unique_keys = [&](int, nlohmann::json::parse_event_t event,
                                     nlohmann::json& parsed) {
            if (event == nlohmann::json::parse_event_t::object_start)
                keys.emplace_back();
            else if (event == nlohmann::json::parse_event_t::object_end)
                keys.pop_back();
            else if (event == nlohmann::json::parse_event_t::key &&
                     !keys.back().insert(parsed.get<std::string>()).second)
                throw std::invalid_argument("CTRL tokenizer JSON repeats a key");
            return true;
        };
        const auto json = nlohmann::json::parse(data, unique_keys);
        if (!json.is_object() || json.size() != 3 || json.value("format", "") != "ctrl-bpe-v1")
            throw std::invalid_argument("CTRL tokenizer has an unexpected format");
        const auto& entries = json.at("vocab");
        if (!entries.is_object() || entries.empty() ||
            entries.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
            throw std::invalid_argument("CTRL tokenizer has an invalid vocabulary");
        tokens.resize(entries.size());
        std::vector<bool> seen(entries.size());
        for (auto item = entries.begin(); item != entries.end(); ++item) {
            if (!item->is_number_unsigned() || item->get<std::uint64_t>() >= tokens.size() ||
                item.key().find('\0') != std::string::npos)
                throw std::invalid_argument("CTRL tokenizer has an invalid vocabulary entry");
            const auto id = item->get<std::int32_t>();
            if (seen[id])
                throw std::invalid_argument("CTRL tokenizer repeats a vocabulary ID");
            seen[id] = true;
            tokens[id] = item.key();
            vocab.emplace(item.key(), id);
        }
        const auto unknown_it = vocab.find(std::string(kUnknown));
        if (unknown_it == vocab.end())
            throw std::invalid_argument("CTRL tokenizer vocabulary has no <unk>");
        unknown = unknown_it->second;

        const auto& pairs = json.at("merges");
        if (!pairs.is_array())
            throw std::invalid_argument("CTRL tokenizer merges must be an array");
        for (std::size_t index = 0; index < pairs.size(); ++index) {
            const auto& pair = pairs[index];
            if (!pair.is_array() || pair.size() != 2 || !pair[0].is_string() ||
                !pair[1].is_string())
                throw std::invalid_argument("CTRL tokenizer merge must be a pair of strings");
            const auto& left = pair[0].get_ref<const std::string&>();
            const auto& right = pair[1].get_ref<const std::string&>();
            if (!valid_symbol(left) || !valid_symbol(right) ||
                !ranks.emplace(pair_key(left, right), index).second)
                throw std::invalid_argument("CTRL tokenizer merge is empty or repeated");
        }
    }

    void word(std::string_view input, std::vector<std::int32_t>& ids,
              std::size_t max_tokens) const {
        std::vector<Symbol> symbols;
        for (std::size_t cursor = 0; cursor < input.size();) {
            const auto offset = cursor;
            read_codepoint(input, cursor);
            const auto index = symbols.size();
            symbols.push_back(Symbol{
                std::string(input.substr(offset, cursor - offset)),
                index == 0 ? kNoSymbol : index - 1,
                cursor == input.size() ? kNoSymbol : index + 1,
            });
        }
        symbols.back().text += kEndOfWord;

        std::priority_queue<Candidate> queue;
        const auto find_rank = [&](std::size_t left, std::size_t right) {
            return ranks.find(pair_key(symbols[left].text, symbols[right].text));
        };
        const auto enqueue = [&](std::size_t left, std::size_t right) {
            if (left == kNoSymbol || right == kNoSymbol)
                return;
            const auto rule = find_rank(left, right);
            if (rule != ranks.end())
                queue.push(Candidate{rule->second, left, right});
        };
        for (std::size_t index = 1; index < symbols.size(); ++index)
            enqueue(index - 1, index);

        while (!queue.empty()) {
            const auto rank = queue.top().rank;
            std::vector<std::size_t> changed;
            // The reference applies the selected pair everywhere, left to right,
            // before a newly formed pair can compete for the next selected rank.
            while (!queue.empty() && queue.top().rank == rank) {
                const auto best = queue.top();
                queue.pop();
                auto& left = symbols[best.left];
                auto& right = symbols[best.right];
                if (!left.alive || !right.alive || left.next != best.right)
                    continue;
                const auto rule = find_rank(best.left, best.right);
                if (rule == ranks.end() || rule->second != rank)
                    continue;
                left.text += right.text;
                left.next = right.next;
                right.alive = false;
                if (left.next != kNoSymbol)
                    symbols[left.next].previous = best.left;
                changed.push_back(best.left);
            }
            for (const auto index : changed) {
                const auto& symbol = symbols[index];
                enqueue(symbol.previous, index);
                enqueue(index, symbol.next);
            }
        }

        for (auto index = std::size_t{0}; index != kNoSymbol; index = symbols[index].next) {
            auto& symbol = symbols[index];
            if (symbol.next == kNoSymbol)
                symbol.text.resize(symbol.text.size() - kEndOfWord.size());
            else
                symbol.text += "@@";
            const auto id = vocab.find(symbol.text);
            emit(ids, id == vocab.end() ? unknown : id->second, max_tokens);
        }
    }
};

Tokenizer::Tokenizer(std::string_view json) : impl_(std::make_unique<Impl>(json)) {}
Tokenizer::~Tokenizer() = default;

std::int32_t Tokenizer::vocab_size() const {
    return static_cast<std::int32_t>(impl_->tokens.size());
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
    if (text.size() > kMaxTextBytes)
        throw std::invalid_argument("CTRL prompt exceeds the 1 MiB text limit");
    std::vector<std::int32_t> ids;
    while (!text.empty()) {
        const auto special = text.find(kUnknown);
        const auto plain = text.substr(0, special);
        for (std::size_t cursor = 0; cursor < plain.size();) {
            const auto start = cursor;
            if (is_space(read_codepoint(plain, cursor)))
                continue;
            while (cursor < plain.size()) {
                auto next = cursor;
                const auto codepoint = read_codepoint(plain, next);
                if (is_space(codepoint)) {
                    // Hugging Face splits with the regex \S+\n?.
                    if (codepoint == '\n')
                        cursor = next;
                    break;
                }
                cursor = next;
            }
            impl_->word(plain.substr(start, cursor - start), ids, max_tokens);
        }
        if (special == std::string_view::npos)
            break;
        emit(ids, impl_->unknown, max_tokens);
        text.remove_prefix(special + kUnknown.size());
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string result;
    bool first = true;
    for (const auto id : ids) {
        if (id < 0 || id >= vocab_size())
            throw std::invalid_argument("CTRL cannot decode a token outside the vocabulary");
        if (id == impl_->unknown)
            continue;
        if (!first)
            result.push_back(' ');
        result += impl_->tokens[id];
        first = false;
    }
    // Match str.replace("@@ ", "") without repeatedly shifting the suffix.
    std::string merged;
    for (std::size_t cursor = 0; cursor < result.size();) {
        if (result.compare(cursor, 3, "@@ ") == 0)
            cursor += 3;
        else
            merged.push_back(result[cursor++]);
    }

    auto first_nonspace = merged.size();
    std::size_t after_last_nonspace = 0;
    for (std::size_t cursor = 0; cursor < merged.size();) {
        const auto start = cursor;
        if (!is_strip_space(read_codepoint(merged, cursor))) {
            if (first_nonspace == merged.size())
                first_nonspace = start;
            after_last_nonspace = cursor;
        }
    }
    if (after_last_nonspace == 0)
        return {};
    return merged.substr(first_nonspace, after_last_nonspace - first_nonspace);
}

} // namespace trtmc::ctrl

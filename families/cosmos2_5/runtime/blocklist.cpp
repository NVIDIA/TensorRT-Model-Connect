/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "blocklist.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

namespace trtmc::cosmos2_5 {
namespace {

std::vector<std::string> words(std::string_view text, bool keep_substitutions) {
    std::vector<std::string> output;
    bool boundary = true;
    for (char symbol : text) {
        if (symbol >= 'A' && symbol <= 'Z') {
            symbol += 'a' - 'A';
        }
        const bool word = (symbol >= 'a' && symbol <= 'z') || (symbol >= '0' && symbol <= '9') ||
                          symbol == '_' ||
                          (keep_substitutions && (symbol == '@' || symbol == '$' || symbol == '*'));
        if (!word) {
            boundary = true;
            continue;
        }
        if (boundary) {
            output.emplace_back();
            boundary = false;
        }
        output.back().push_back(symbol);
    }
    return output;
}

bool known_substitution(char rule, char observed) {
    using Rule = std::pair<char, std::string_view>;
    constexpr std::array records{Rule{'a', "@*4"}, Rule{'i', "*l1"}, Rule{'o', "*0@"},
                                 Rule{'u', "*v"},  Rule{'v', "*u"},  Rule{'l', "1"},
                                 Rule{'e', "*3"},  Rule{'s', "$5"},  Rule{'t', "7"}};
    if (rule == observed) {
        return true;
    }
    return std::ranges::any_of(records, [&](const auto& record) {
        return record.first == rule && record.second.find(observed) != std::string_view::npos;
    });
}

bool leet_match(std::string_view rule, std::string_view observed) {
    if (rule.size() != observed.size()) {
        return false;
    }
    for (std::size_t i = 0; i < rule.size(); ++i) {
        if (!known_substitution(rule[i], observed[i])) {
            return false;
        }
    }
    return true;
}

bool custom_match(std::string_view rule, std::string_view observed) {
    if (leet_match(rule, observed)) {
        return true;
    }
    using Rule = std::pair<std::string_view, std::string_view>;
    constexpr std::array suffixes{Rule{"s", ""},      Rule{"ses", "s"},   Rule{"ves", "f"},
                                  Rule{"xes", "x"},   Rule{"zes", "z"},   Rule{"ches", "ch"},
                                  Rule{"shes", "sh"}, Rule{"men", "man"}, Rule{"ies", "y"}};
    return std::ranges::any_of(suffixes, [&](const auto& change) {
        const auto from = change.first;
        const auto to = change.second;
        if (!observed.ends_with(from) || !rule.ends_with(to) || observed.size() <= from.size()) {
            return false;
        }
        return leet_match(rule.substr(0, rule.size() - to.size()),
                          observed.substr(0, observed.size() - from.size()));
    });
}

bool matches_exact(std::span<const std::string> rule, std::span<const std::string> input) {
    if (std::ranges::equal(rule, input)) {
        return true;
    }
    std::size_t length = rule.size() - 1;
    for (const auto& term : rule) {
        length += term.size();
    }
    if (length < 4) {
        return false;
    }
    // At a half-character SequenceMatcher threshold a match can have one
    // inserted character and must keep every rule character in order.
    bool extra = false;
    for (std::size_t i = 0; i < rule.size(); ++i) {
        if (rule[i] == input[i]) {
            continue;
        }
        if (extra || input[i].size() != rule[i].size() + 1) {
            return false;
        }
        const auto mismatch = std::mismatch(rule[i].begin(), rule[i].end(), input[i].begin());
        if (!std::equal(mismatch.first, rule[i].end(), mismatch.second + 1)) {
            return false;
        }
        extra = true;
    }
    return extra;
}

} // namespace

Blocklist::Blocklist(std::vector<std::string> custom, std::vector<std::string> exact,
                     std::vector<std::string> whitelist) {
    for (const auto& word : whitelist) {
        const auto token = words(word, true);
        if (token.size() == 1) {
            whitelist_.push_back(token[0]);
        }
    }
    for (const auto& rule : custom) {
        auto terms = words(rule, true);
        if (!terms.empty()) {
            custom_.push_back(std::move(terms));
        }
    }
    for (const auto& rule : exact) {
        auto terms = words(rule, false);
        if (!terms.empty()) {
            exact_.push_back(std::move(terms));
        }
    }
    if (custom_.empty() || exact_.empty()) {
        throw std::invalid_argument("Cosmos safety checker blocklist is incomplete");
    }
}

void Blocklist::check(std::string_view input) const {
    if (input.empty() || input.find('*') != input.npos) {
        throw std::invalid_argument("Cosmos safety checker rejected the prompt");
    }
    const auto fuzzy = words(input, true);
    for (std::size_t offset = 0; offset < fuzzy.size(); ++offset) {
        for (const auto& rule : custom_) {
            if (rule.size() > fuzzy.size() - offset) {
                continue;
            }
            const auto candidate = std::span(fuzzy).subspan(offset, rule.size());
            bool matches = true;
            for (std::size_t i = 0; i < rule.size(); ++i) {
                if (std::ranges::find(whitelist_, candidate[i]) != whitelist_.end() ||
                    !custom_match(rule[i], candidate[i])) {
                    matches = false;
                    break;
                }
            }
            if (matches) {
                throw std::invalid_argument("Cosmos safety checker rejected the prompt");
            }
        }
    }
    const auto exact = words(input, false);
    for (std::size_t offset = 0; offset < exact.size(); ++offset) {
        for (const auto& rule : exact_) {
            if (rule.size() <= exact.size() - offset &&
                matches_exact(rule, std::span(exact).subspan(offset, rule.size()))) {
                throw std::invalid_argument("Cosmos safety checker rejected the prompt");
            }
        }
    }
}

} // namespace trtmc::cosmos2_5

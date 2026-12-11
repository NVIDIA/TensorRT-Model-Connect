/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/clvp/runtime/tokenizer.h"

#include "families/clvp/runtime/bundle_json.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::clvp {
namespace {
bool letter(char c) {
    return c >= 'a' && c <= 'z';
}
bool space(char c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}
bool punctuation(char c) {
    return std::string_view("!'(),-./:;?").find(c) != std::string_view::npos;
}

std::string expand_abbreviations(std::string_view text) {
    // Match the pinned Transformers EnglishNormalizer, including "misess".
    constexpr std::pair<std::string_view, std::string_view> abbreviations[] = {
        {"mrs.", "misess"},   {"mr.", "mister"},    {"dr.", "doctor"},     {"st.", "saint"},
        {"co.", "company"},   {"jr.", "junior"},    {"maj.", "major"},     {"gen.", "general"},
        {"drs.", "doctors"},  {"rev.", "reverend"}, {"lt.", "lieutenant"}, {"hon.", "honorable"},
        {"sgt.", "sergeant"}, {"capt.", "captain"}, {"esq.", "esquire"},   {"ltd.", "limited"},
        {"col.", "colonel"},  {"ft.", "fort"},
    };
    std::string result(text);
    for (const auto& [abbreviation, replacement] : abbreviations) {
        std::size_t position = result.find(abbreviation);
        while (position != std::string::npos) {
            if (position == 0 || !letter(result[position - 1])) {
                result.replace(position, abbreviation.size(), replacement);
                position += replacement.size();
            } else {
                position += abbreviation.size();
            }
            position = result.find(abbreviation, position);
        }
    }
    result.erase(std::remove(result.begin(), result.end(), '"'), result.end());
    return result;
}
} // namespace

Tokenizer::Tokenizer(std::string_view json) {
    const auto document = parse_bundle_json(json);
    const auto& model = document.at("model");
    if (model.at("type") != "BPE" || document.at("version") != "1.0" ||
        !document.at("normalizer").is_null() ||
        document.at("pre_tokenizer").at("type") != "Whitespace" || !model.at("dropout").is_null() ||
        model.at("unk_token") != "[UNK]")
        throw std::invalid_argument("CLVP requires its pinned BPE tokenizer layout");
    const auto& vocab = model.at("vocab");
    if (!vocab.is_object() || vocab.size() != 255)
        throw std::invalid_argument("CLVP tokenizer has an unexpected vocabulary");
    std::array<bool, 255> seen{};
    for (const auto& [piece, value] : vocab.items()) {
        const auto id = bundle_integer(value, 254);
        if (piece.empty() || piece.size() > 32 || seen[id])
            throw std::invalid_argument("CLVP tokenizer has an invalid vocabulary entry");
        seen[id] = true;
        vocabulary_.emplace(piece, static_cast<std::int32_t>(id));
    }
    if (vocabulary_.at("[STOP]") != 0 || vocabulary_.at("[UNK]") != 1 ||
        vocabulary_.at("[SPACE]") != 2)
        throw std::invalid_argument("CLVP tokenizer has unexpected special IDs");
    const auto& merges = model.at("merges");
    if (!merges.is_array() || merges.size() != 215)
        throw std::invalid_argument("CLVP tokenizer has unexpected merge count");
    for (const auto& item : merges) {
        auto merge = item.get<std::string>();
        const auto separator = merge.find(' ');
        if (merge.size() > 65 || separator == std::string::npos ||
            !vocabulary_.count(merge.substr(0, separator)) ||
            !vocabulary_.count(merge.substr(separator + 1)) ||
            !vocabulary_.count(merge.substr(0, separator) + merge.substr(separator + 1)) ||
            !ranks_.try_emplace(merge, ranks_.size()).second)
            throw std::invalid_argument("CLVP tokenizer contains an invalid BPE merge");
    }
}

void Tokenizer::append_piece(std::string_view piece, std::vector<std::int32_t>& ids) const {
    std::vector<std::string> symbols;
    symbols.reserve(piece.size());
    for (const auto c : piece)
        symbols.emplace_back(1, c);
    while (symbols.size() > 1) {
        std::size_t rank = std::numeric_limits<std::size_t>::max();
        std::string left;
        std::string right;
        for (std::size_t i = 1; i < symbols.size(); ++i) {
            const auto found = ranks_.find(symbols[i - 1] + " " + symbols[i]);
            if (found != ranks_.end() && found->second < rank) {
                rank = found->second;
                left = symbols[i - 1];
                right = symbols[i];
            }
        }
        if (left.empty())
            break;
        std::vector<std::string> merged;
        for (std::size_t i = 0; i < symbols.size();) {
            if (i + 1 < symbols.size() && symbols[i] == left && symbols[i + 1] == right) {
                merged.push_back(left + right);
                i += 2;
            } else {
                merged.push_back(std::move(symbols[i++]));
            }
        }
        symbols = std::move(merged);
    }
    for (const auto& symbol : symbols)
        ids.push_back(vocabulary_.at(symbol));
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    if (text.size() > 2048)
        throw std::invalid_argument("CLVP text is too long");
    std::string lowered;
    for (char c : text) {
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
        if (space(c)) {
            if (lowered.empty() || lowered.back() != ' ')
                lowered.push_back(' ');
        } else if (letter(c) || punctuation(c) || c == '"') {
            lowered.push_back(c);
        } else {
            throw std::invalid_argument("CLVP requires ASCII English with numbers spelled out");
        }
    }
    lowered = expand_abbreviations(lowered);
    if (lowered.find_first_of("abcdefghijklmnopqrstuvwxyz") == std::string::npos)
        throw std::invalid_argument("CLVP requires spoken text");
    std::vector<std::int32_t> ids;
    std::size_t start = 0;
    while (start < lowered.size()) {
        const auto remaining = std::string_view(lowered).substr(start);
        if (remaining.front() == ' ') {
            ids.push_back(2);
            ++start;
            const auto after_space = std::string_view(lowered).substr(start);
            std::size_t punctuation_length = 0;
            while (punctuation_length < after_space.size() &&
                   punctuation(after_space[punctuation_length]))
                ++punctuation_length;
            if (punctuation_length) {
                append_piece(after_space.substr(0, punctuation_length), ids);
                start += punctuation_length;
            }
            continue;
        }
        std::size_t length = 1;
        if (letter(remaining.front())) {
            while (length < remaining.size() && letter(remaining[length]))
                ++length;
        } else {
            for (std::string_view contraction : {"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"}) {
                if (remaining.substr(0, contraction.size()) == contraction) {
                    length = contraction.size();
                    break;
                }
            }
            if (length == 1) {
                while (length < remaining.size() && punctuation(remaining[length]))
                    ++length;
            }
        }
        append_piece(remaining.substr(0, length), ids);
        start += length;
    }
    if (ids.size() > limit)
        throw std::invalid_argument("CLVP text exceeds its token limit");
    return ids;
}
} // namespace trtmc::clvp

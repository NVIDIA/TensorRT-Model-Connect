/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sam3_lite_text/runtime/tokenizer.h"

#include <limits>
#include <stdexcept>
namespace trtmc::sam3_lite_text {
Tokenizer::Tokenizer(const nlohmann::json& j) {
    const auto& model = j.at("model");
    if (model.at("type") != "BPE" || model.at("end_of_word_suffix") != "</w>" ||
        model.at("ignore_merges").get<bool>())
        throw std::invalid_argument("sam3_lite_text requires CLIP byte BPE");
    vocab_ = model.at("vocab").get<decltype(vocab_)>();
    if (vocab_.at("<|startoftext|>") != 49406 || vocab_.at("<|endoftext|>") != 49407)
        throw std::invalid_argument("sam3_lite_text invalid text framing");
    int rank = 0;
    for (const auto& merge : model.at("merges")) {
        std::string a, b;
        if (merge.is_array()) {
            a = merge.at(0);
            b = merge.at(1);
        } else {
            const auto text = merge.get<std::string>();
            const auto split = text.find(' ');
            a = text.substr(0, split);
            b = text.substr(split + 1);
        }
        ranks_.emplace(std::make_pair(a, b), rank++);
    }
}
std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<std::int32_t> ids{49406};
    std::string word;
    auto flush = [&]() {
        if (word.empty())
            return;
        std::vector<std::string> parts;
        for (char c : word)
            parts.emplace_back(1, c);
        parts.back() += "</w>";
        while (parts.size() > 1) {
            int best = std::numeric_limits<int>::max();
            std::size_t selected = parts.size();
            for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
                const auto found = ranks_.find({parts[i], parts[i + 1]});
                if (found != ranks_.end() && found->second < best) {
                    best = found->second;
                    selected = i;
                }
            }
            if (selected == parts.size())
                break;
            parts[selected] += parts[selected + 1];
            parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(selected + 1));
        }
        for (const auto& p : parts)
            ids.push_back(vocab_.at(p));
        word.clear();
    };
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z')
            c = static_cast<unsigned char>(c + 'a' - 'A');
        if (c >= 'a' && c <= 'z')
            word.push_back(static_cast<char>(c));
        else if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
            flush();
        else
            throw std::invalid_argument(
                "sam3_lite_text supports English object labels containing letters and whitespace");
    }
    flush();
    if (ids.size() == 1 || ids.size() > 31)
        throw std::invalid_argument(
            "sam3_lite_text requires a nonempty object label within 32 tokens");
    ids.push_back(49407);
    return ids;
}
} // namespace trtmc::sam3_lite_text

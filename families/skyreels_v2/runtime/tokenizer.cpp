/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/tokenizer.h"

#include "families/skyreels_v2/runtime/prompt_cleaner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace trtmc::skyreels_v2 {
namespace {

constexpr std::size_t kMaxTextBytes = 65536;
constexpr std::size_t kTextLength = 512;
constexpr int32_t kEos = 1;
constexpr int32_t kUnknown = 3;
constexpr int32_t kVocabSize = 256300;
constexpr std::string_view kMetaspace = "▁";

template <class Trie>
std::size_t append_state(Trie& trie, std::size_t node, unsigned char byte) {
    const auto [it, inserted] = trie[node].edges.try_emplace(byte, trie.size());
    const auto index = it->second;
    if (inserted)
        trie.emplace_back();
    return index;
}

bool continuation(unsigned char byte) {
    return (byte & 0xc0U) == 0x80U;
}

struct Path {
    double score{-std::numeric_limits<double>::infinity()};
    std::size_t previous{0};
    int32_t id{-1};
};

void relax(Path& dest, const Path& source, std::size_t start, int32_t id, double score) {
    const double total = source.score + score;
    if (total > dest.score)
        dest = {total, start, id};
}

} // namespace

Tokenizer::Tokenizer(std::string_view json) {
    if (json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("SkyReels V2 tokenizer contains a raw NUL");
    const auto data = nlohmann::json::parse(json);
    const auto& model = data.at("model");
    const auto& vocab = model.at("vocab");
    const nlohmann::json expected_pre = {{"type", "Metaspace"},
                                         {"replacement", kMetaspace},
                                         {"prepend_scheme", "always"},
                                         {"split", true}};
    const nlohmann::json replace = {
        {"type", "Replace"}, {"pattern", {{"Regex", " {2,}"}}}, {"content", " "}};
    const nlohmann::json expected_normalizer = {{"type", "Sequence"},
                                                {"normalizers", nlohmann::json::array({replace})}};
    if (model.at("type") != "Unigram" || model.at("unk_id") != kUnknown ||
        model.at("byte_fallback") != false || !vocab.is_array() || vocab.size() != kVocabSize ||
        data.at("pre_tokenizer") != expected_pre || data.at("normalizer") != expected_normalizer)
        throw std::invalid_argument("SkyReels V2 tokenizer layout does not match UMT5");

    double minimum = 0;
    for (int32_t id = 0; id < kVocabSize; ++id) {
        const auto& entry = vocab.at(id);
        if (!entry.is_array() || entry.size() != 2 || !entry[1].is_number())
            throw std::invalid_argument("SkyReels V2 tokenizer entry is invalid");
        const auto& piece = entry[0].get_ref<const std::string&>();
        const double score = entry[1].get<double>();
        if (piece.empty() || piece.size() > 1024 || !std::isfinite(score) || std::abs(score) > 1e6)
            throw std::invalid_argument("SkyReels V2 tokenizer piece or score is invalid");
        insert(piece, id, score);
        minimum = std::min(minimum, score);
    }
    unknown_score_ = minimum - 10.0;

    const auto& special = data.at("added_tokens");
    if (!special.is_array() || special.size() != 304)
        throw std::invalid_argument("SkyReels V2 tokenizer requires 304 added tokens");
    std::unordered_set<int32_t> seen;
    for (const auto& entry : special) {
        const auto& token = entry.at("content").get_ref<const std::string&>();
        const auto& value = entry.at("id");
        if (!value.is_number_unsigned() || value.get<uint64_t>() >= kVocabSize)
            throw std::invalid_argument("SkyReels V2 added tokenizer ID is outside the vocabulary");
        const int32_t id = value.get<int32_t>();
        if (token != vocab.at(id).at(0) || !seen.insert(id).second ||
            entry.at("normalized") != false || entry.at("single_word") != false ||
            entry.at("lstrip") != false || entry.at("rstrip") != false ||
            entry.at("special") != true)
            throw std::invalid_argument("SkyReels V2 added tokenizer entry is invalid");
        std::size_t node = 0;
        for (const unsigned char byte : token)
            node = append_state(added_, node, byte);
        added_[node].id = id;
    }
    const auto& post = data.at("post_processor");
    const auto single = nlohmann::json::array({
        {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
        {{"SpecialToken", {{"id", "</s>"}, {"type_id", 0}}}},
    });
    if (post.at("type") != "TemplateProcessing" || post.at("single") != single)
        throw std::invalid_argument(
            "SkyReels V2 tokenizer has an invalid single-input EOS template");
    if (vocab.at(kEos).at(0) != "</s>" || vocab.at(0).at(0) != "<pad>" ||
        vocab.at(kUnknown).at(0) != "<unk>" ||
        data.at("post_processor").at("special_tokens").at("</s>").at("ids") !=
            nlohmann::json::array({kEos}))
        throw std::invalid_argument("SkyReels V2 tokenizer has invalid special tokens");
}

void Tokenizer::insert(std::string_view text, int32_t id, double score) {
    std::size_t node = 0;
    for (const unsigned char byte : text)
        node = append_state(suffixes_, node, byte);
    if (suffixes_[node].id >= 0)
        throw std::invalid_argument("SkyReels V2 tokenizer contains a duplicate piece");
    suffixes_[node].id = id;
    suffixes_[node].score = score;
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<int32_t>& ids) const {
    if (piece.empty())
        return;
    std::string text;
    if (piece[0] != ' ' && piece.substr(0, kMetaspace.size()) != kMetaspace)
        text.append(kMetaspace);
    for (char byte : piece) {
        if (byte == ' ')
            text.append(kMetaspace);
        else
            text.push_back(byte);
    }

    std::vector<Path> best(text.size() + 1);
    best[0].score = 0;
    for (std::size_t begin = 0; begin < text.size();) {
        std::size_t end = begin + 1;
        while (end < text.size() && continuation(static_cast<unsigned char>(text[end])))
            ++end;
        if (std::isfinite(best[begin].score)) {
            std::size_t node = 0;
            bool single = false;
            for (std::size_t stop = begin; stop < text.size(); ++stop) {
                const auto next =
                    suffixes_[node].edges.find(static_cast<unsigned char>(text[stop]));
                if (next == suffixes_[node].edges.end())
                    break;
                node = next->second;
                const auto& state = suffixes_[node];
                if (state.id >= 0) {
                    relax(best[stop + 1], best[begin], begin, state.id, state.score);
                    single = single || stop + 1 == end;
                }
            }
            if (!single)
                relax(best[end], best[begin], begin, kUnknown, unknown_score_);
        }
        begin = end;
    }
    std::vector<int32_t> reversed;
    for (std::size_t end = text.size(); end != 0; end = best[end].previous) {
        const auto id = best[end].id;
        if (id < 0)
            throw std::runtime_error("SkyReels V2 tokenizer could not encode a prompt segment");
        if (id != kUnknown || reversed.empty() || reversed.back() != kUnknown)
            reversed.push_back(id);
    }
    ids.insert(ids.end(), reversed.rbegin(), reversed.rend());
}

std::vector<int32_t> Tokenizer::encode(std::string_view prompt) const {
    if (prompt.size() > kMaxTextBytes || prompt.find('\0') != std::string_view::npos)
        throw std::invalid_argument("SkyReels V2 prompt is too long or contains NUL");
    const std::string cleaned = clean_t5_prompt(prompt);
    std::vector<int32_t> ids;
    std::size_t start = 0;
    for (std::size_t index = 0; index < cleaned.size() && ids.size() < kTextLength - 1;) {
        std::size_t node = 0;
        std::size_t matched = index;
        int32_t id = -1;
        for (std::size_t end = index; end < cleaned.size(); ++end) {
            const auto next = added_[node].edges.find(static_cast<unsigned char>(cleaned[end]));
            if (next == added_[node].edges.end())
                break;
            node = next->second;
            if (added_[node].id >= 0) {
                id = added_[node].id;
                matched = end + 1;
            }
        }
        if (id < 0) {
            ++index;
            continue;
        }
        encode_piece(std::string_view(cleaned).substr(start, index - start), ids);
        ids.push_back(id);
        start = index = matched;
    }
    if (ids.size() < kTextLength - 1)
        encode_piece(std::string_view(cleaned).substr(start), ids);
    if (ids.size() > kTextLength - 1)
        ids.resize(kTextLength - 1);
    ids.push_back(kEos);
    return ids;
}

} // namespace trtmc::skyreels_v2

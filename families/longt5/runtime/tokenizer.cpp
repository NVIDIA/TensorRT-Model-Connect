/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longt5/runtime/tokenizer.h"

#include "families/longt5/runtime/charsmap.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/ubrk.h>
#include <unicode/utext.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::longt5 {
namespace {

using Json = nlohmann::json;
constexpr std::string_view kMetaspace = "\xe2\x96\x81";
constexpr std::size_t kVocabularySize = 32100;
constexpr std::size_t kEmbeddingRows = 32128;
constexpr std::size_t kMaxSourceBytes = 256 * 1024;
constexpr std::int32_t kEos = 1;
constexpr std::int32_t kUnknown = 2;

std::pair<char32_t, std::size_t> codepoint(std::string_view text, std::size_t pos) {
    const auto first = static_cast<unsigned char>(text[pos]);
    if (first < 0x80)
        return {first, 1};
    const std::size_t size = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    if (first < 0xc2 || first > 0xf4 || size > text.size() - pos)
        throw std::invalid_argument("LongT5 source contains invalid UTF-8");
    char32_t value = first & (0x7fU >> size);
    for (std::size_t offset = 1; offset < size; ++offset) {
        const auto next = static_cast<unsigned char>(text[pos + offset]);
        if ((next & 0xc0U) != 0x80U)
            throw std::invalid_argument("LongT5 source contains invalid UTF-8");
        value = (value << 6) | (next & 0x3fU);
    }
    if ((size == 3 && value < 0x800) || (size == 4 && value < 0x10000) ||
        (value >= 0xd800 && value <= 0xdfff) || value > 0x10ffff)
        throw std::invalid_argument("LongT5 source contains invalid UTF-8");
    return {value, size};
}

std::string normalize(std::string_view source, const CharsMap& map) {
    if (source.empty())
        return {};
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<UText, decltype(&utext_close)> text(
        utext_openUTF8(nullptr, source.data(), static_cast<std::int64_t>(source.size()), &status),
        &utext_close);
    std::unique_ptr<UBreakIterator, decltype(&ubrk_close)> boundaries(
        ubrk_open(UBRK_CHARACTER, "root", nullptr, 0, &status), &ubrk_close);
    if (U_FAILURE(status))
        throw std::runtime_error("LongT5 could not initialize Unicode grapheme segmentation");
    ubrk_setUText(boundaries.get(), text.get(), &status);
    if (U_FAILURE(status))
        throw std::runtime_error("LongT5 could not segment the source text");

    std::string result;
    for (auto begin = ubrk_first(boundaries.get()), end = ubrk_next(boundaries.get());
         end != UBRK_DONE; begin = end, end = ubrk_next(boundaries.get())) {
        const auto cluster =
            source.substr(static_cast<std::size_t>(begin), static_cast<std::size_t>(end - begin));
        // Match the checkpoint's Precompiled tokenizer. Short grapheme clusters
        // use the first matching map prefix, then fall back to individual codepoints.
        if (cluster.size() < 6) {
            if (const auto replacement = map.prefix_replacement(cluster)) {
                result.append(*replacement);
                continue;
            }
        }
        for (std::size_t pos = 0; pos < cluster.size();) {
            const auto size = codepoint(cluster, pos).second;
            const auto point = cluster.substr(pos, size);
            result.append(map.prefix_replacement(point).value_or(point));
            pos += size;
        }
    }
    return result;
}

bool whitespace(char32_t value) {
    return (value >= 0x09 && value <= 0x0d) || value == 0x20 || value == 0x85 || value == 0xa0 ||
           value == 0x1680 || (value >= 0x2000 && value <= 0x200a) || value == 0x2028 ||
           value == 0x2029 || value == 0x202f || value == 0x205f || value == 0x3000;
}

std::string special_piece(std::size_t id) {
    switch (id) {
    case 0:
        return "<pad>";
    case kEos:
        return "</s>";
    case kUnknown:
        return "<unk>";
    default:
        return "<extra_id_" + std::to_string(kVocabularySize - 1 - id) + ">";
    }
}

struct TrieNode {
    std::unordered_map<char, std::size_t> children;
    std::int32_t token{-1};
};

struct PathNode {
    double score{-std::numeric_limits<double>::infinity()};
    std::size_t previous{};
    std::int32_t token{-1};
    bool unknown{};
};

void append_token(std::vector<std::int32_t>& ids, std::size_t limit, std::int32_t id) {
    if (ids.size() >= limit)
        throw std::invalid_argument("LongT5 input exceeds encoder capacity");
    ids.push_back(id);
}

} // namespace

struct Tokenizer::Data {
    explicit Data(std::string_view text);

    void insert(std::string_view piece, std::int32_t token);
    void ordinary(std::string_view text, std::vector<std::int32_t>& ids, std::size_t limit) const;
    void encode_piece(std::string_view text, std::vector<std::int32_t>& ids,
                      std::size_t limit) const;

    CharsMap normalizer;
    std::vector<TrieNode> trie{1};
    std::vector<std::string> pieces;
    std::vector<double> scores;
    std::unordered_map<std::string, std::int32_t> special;
    std::unordered_set<std::int32_t> special_ids;
    double unknown_score{};
};

Tokenizer::Data::Data(std::string_view text) {
    const auto json = Json::parse(text);
    const auto& model = json.at("model");
    const auto& vocab = model.at("vocab");
    if (model.at("type") != "Unigram" || !model.at("unk_id").is_number_integer() ||
        model.at("unk_id") != kUnknown || model.value("byte_fallback", true) || !vocab.is_array() ||
        vocab.size() != kVocabularySize)
        throw std::invalid_argument("LongT5 tokenizer requires the checkpoint Unigram model");

    const auto& norm = json.at("normalizer");
    if (norm.at("type") != "Precompiled")
        throw std::invalid_argument("LongT5 tokenizer requires a precompiled normalization map");
    normalizer.load(norm.at("precompiled_charsmap").get<std::string>());

    const auto& pre = json.at("pre_tokenizer");
    const Json space = {{"type", "Metaspace"},
                        {"replacement", kMetaspace},
                        {"prepend_scheme", "always"},
                        {"split", true}};
    if (pre.at("type") != "Sequence" ||
        pre.at("pretokenizers") != Json::array({Json{{"type", "WhitespaceSplit"}}, space}) ||
        json.at("decoder") != space)
        throw std::invalid_argument("LongT5 tokenizer requires WhitespaceSplit and Metaspace");

    const auto& post = json.at("post_processor");
    const auto sequence = Json{{"Sequence", {{"id", "A"}, {"type_id", 0}}}};
    const auto eos = Json{{"SpecialToken", {{"id", "</s>"}, {"type_id", 0}}}};
    if (post.at("type") != "TemplateProcessing" ||
        post.at("single") != Json::array({sequence, eos}) ||
        post.at("special_tokens").at("</s>").at("ids") != Json::array({kEos}))
        throw std::invalid_argument("LongT5 tokenizer requires a single trailing EOS");

    std::unordered_set<std::string> seen;
    for (const auto& entry : vocab) {
        if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string() ||
            !entry[1].is_number())
            throw std::invalid_argument("LongT5 tokenizer has an invalid vocabulary entry");
        auto piece = entry[0].get<std::string>();
        const auto score = entry[1].get<double>();
        if (piece.empty() || piece.size() > 256 || !std::isfinite(score) || score < -1000.0 ||
            score > 0.0 || !seen.insert(piece).second)
            throw std::invalid_argument("LongT5 tokenizer has an invalid vocabulary piece");
        insert(piece, static_cast<std::int32_t>(pieces.size()));
        pieces.push_back(std::move(piece));
        scores.push_back(score);
    }
    unknown_score = *std::min_element(scores.begin(), scores.end()) - 10.0;

    const auto& added = json.at("added_tokens");
    for (const auto& token : added) {
        const auto& index = token.at("id");
        if (!index.is_number_unsigned() || index >= kVocabularySize)
            throw std::invalid_argument("LongT5 tokenizer special token ID is out of range");
        const auto id = index.get<std::size_t>();
        const auto piece = token.at("content").get<std::string>();
        if ((id > 2 && id < 32000) || piece != special_piece(id) || piece != pieces[id] ||
            token.at("single_word") != false || token.at("lstrip") != false ||
            token.at("rstrip") != false || token.at("normalized") != false ||
            token.at("special") != true ||
            !special.emplace(piece, static_cast<std::int32_t>(id)).second)
            throw std::invalid_argument("LongT5 tokenizer has unsupported special-token rules");
        special_ids.insert(static_cast<std::int32_t>(id));
    }
    if (special.size() != 103)
        throw std::invalid_argument("LongT5 tokenizer has missing special tokens");
}

void Tokenizer::Data::insert(std::string_view piece, std::int32_t token) {
    std::size_t current = 0;
    for (const char letter : piece) {
        const auto [it, inserted] = trie[current].children.try_emplace(letter, trie.size());
        const auto next = it->second;
        if (inserted)
            trie.emplace_back();
        current = next;
    }
    trie[current].token = token;
}

void Tokenizer::Data::encode_piece(std::string_view text, std::vector<std::int32_t>& ids,
                                   std::size_t limit) const {
    if (text.empty())
        return;
    std::vector<PathNode> best(text.size() + 1);
    best.front().score = 0.0;
    std::size_t start = 0;
    while (start < text.size()) {
        const auto char_end = start + codepoint(text, start).second;
        auto relax = [&](std::size_t next, std::int32_t id, double score, bool unknown) {
            score += best[start].score;
            if (score > best[next].score)
                best[next] = {score, start, id, unknown};
        };
        std::size_t node = 0;
        bool matched_character = false;
        for (std::size_t end = start; end < text.size(); ++end) {
            const auto child = trie[node].children.find(text[end]);
            if (child == trie[node].children.end())
                break;
            node = child->second;
            const auto token = trie[node].token;
            if (token >= 0) {
                relax(end + 1, token, scores[static_cast<std::size_t>(token)], false);
                matched_character |= end + 1 == char_end;
            }
        }
        if (!matched_character)
            relax(char_end, kUnknown, unknown_score, true);
        start = char_end;
    }

    std::vector<std::int32_t> reverse;
    bool previous_unknown = false;
    for (std::size_t end = text.size(); end > 0; end = best[end].previous) {
        const auto& step = best[end];
        if (step.token < 0)
            throw std::runtime_error("LongT5 tokenizer failed to segment a source token");
        if (!step.unknown || !previous_unknown)
            append_token(reverse, limit - ids.size(), step.token);
        previous_unknown = step.unknown;
    }
    ids.insert(ids.end(), reverse.rbegin(), reverse.rend());
}

void Tokenizer::Data::ordinary(std::string_view text, std::vector<std::int32_t>& ids,
                               std::size_t limit) const {
    const auto normalized = normalize(text, normalizer);
    std::string_view input(normalized);
    std::size_t begin = 0;
    std::size_t pos = 0;
    while (pos < input.size()) {
        const auto [value, size] = codepoint(input, pos);
        if (whitespace(value)) {
            if (begin < pos)
                encode_piece(std::string(kMetaspace) +
                                 std::string(input.substr(begin, pos - begin)),
                             ids, limit);
            begin = pos + size;
        }
        pos += size;
    }
    if (begin < pos)
        encode_piece(std::string(kMetaspace) + std::string(input.substr(begin)), ids, limit);
}

Tokenizer::Tokenizer(std::string_view json) : data_(std::make_unique<Data>(json)) {}
Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    if (text.size() > kMaxSourceBytes)
        throw std::invalid_argument("LongT5 source exceeds the byte limit");
    std::vector<std::int32_t> ids;
    std::size_t begin = 0;
    for (std::size_t pos = 0; pos < text.size();) {
        if (text[pos] == '<') {
            const auto candidate = text.substr(pos, 13);
            const auto end = candidate.find('>');
            if (end != std::string_view::npos) {
                const auto match = data_->special.find(std::string(candidate.substr(0, end + 1)));
                if (match != data_->special.end()) {
                    data_->ordinary(text.substr(begin, pos - begin), ids, limit);
                    append_token(ids, limit, match->second);
                    pos += end + 1;
                    begin = pos;
                    continue;
                }
            }
        }
        pos += codepoint(text, pos).second;
    }
    data_->ordinary(text.substr(begin), ids, limit);
    append_token(ids, limit, kEos);
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string text;
    bool first_piece = true;
    for (const std::int32_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= kEmbeddingRows)
            throw std::runtime_error("LongT5 decoder produced an out-of-range token ID");
        if (data_->special_ids.count(id))
            continue;
        if (static_cast<std::size_t>(id) >= data_->pieces.size())
            continue; // Padded logits have no corresponding tokenizer piece.
        std::string_view piece = data_->pieces[static_cast<std::size_t>(id)];
        if (first_piece && piece.substr(0, kMetaspace.size()) == kMetaspace)
            piece.remove_prefix(kMetaspace.size());
        first_piece = false;
        for (auto marker = piece.find(kMetaspace); marker != std::string_view::npos;
             marker = piece.find(kMetaspace)) {
            text.append(piece.substr(0, marker));
            text.push_back(' ');
            piece.remove_prefix(marker + kMetaspace.size());
        }
        text.append(piece);
    }
    return text;
}

} // namespace trtmc::longt5

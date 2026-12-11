/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana_video/runtime/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <nlohmann/json.hpp>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unicode/locid.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <utility>

namespace trtmc::sana_video {
namespace {

constexpr std::int32_t kBos = 2;
constexpr std::size_t kMaximumPromptBytes = 16384;
constexpr std::int32_t kUnknown = 3;
constexpr std::int32_t kMissingByte = -1;
constexpr std::int64_t kMaxVocabulary = 256000;

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
           static_cast<std::uint32_t>(right);
}

std::pair<std::string, std::string> merge_pieces(const nlohmann::json& value) {
    if (value.is_array() && value.size() == 2)
        return {value[0].get<std::string>(), value[1].get<std::string>()};
    const auto pair = value.get<std::string>();
    const auto split = pair.find(' ');
    if (split == std::string::npos)
        throw std::invalid_argument("invalid Gemma tokenizer merge");
    return {pair.substr(0, split), pair.substr(split + 1)};
}

std::size_t utf8_width(unsigned char lead) {
    if (lead < 0x80)
        return 1;
    if (lead < 0xe0)
        return 2;
    if (lead < 0xf0)
        return 3;
    return 4;
}

bool same_json_value(const nlohmann::json& actual, const nlohmann::json& expected) {
    if (actual.type() != expected.type() &&
        !(actual.is_number_integer() && expected.is_number_integer()))
        return false;
    if (actual != expected)
        return false;
    if (expected.is_structured()) {
        auto a = actual.begin();
        for (const auto& value : expected) {
            if (!same_json_value(*a, value))
                return false;
            ++a;
        }
    }
    return true;
}

void require_options(const nlohmann::json& actual, const nlohmann::json& expected) {
    for (const auto& [key, value] : expected.items()) {
        if (!actual.contains(key) || !same_json_value(actual.at(key), value))
            throw std::invalid_argument("unsupported SANA-Video Gemma tokenizer option: " + key);
    }
}

std::int32_t token_id(const nlohmann::json& id, std::int64_t bound) {
    if (!id.is_number_integer())
        throw std::invalid_argument("Gemma vocabulary id must be an integer");
    const auto index = id.get<std::uint64_t>();
    if (index >= static_cast<std::uint64_t>(bound))
        throw std::invalid_argument("Gemma vocabulary id out of range");
    return static_cast<std::int32_t>(index);
}

bool python_space(UChar32 c) {
    return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 ||
           c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 ||
           c == 0x202f || c == 0x205f || c == 0x3000;
}

} // namespace

std::string normalize_prompt(std::string_view text) {
    if (text.size() > kMaximumPromptBytes)
        throw std::invalid_argument("SANA-Video prompt exceeds 16384 UTF-8 bytes");

    int32_t length = static_cast<int32_t>(text.size());
    int32_t start = length;
    int32_t end = length;
    const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
    for (int32_t offset = 0; offset < length;) {
        const int32_t current = offset;
        UChar32 point = 0;
        U8_NEXT(bytes, offset, length, point);
        if (point < 0)
            throw std::invalid_argument("SANA-Video prompt is not valid UTF-8");
        if (!python_space(point)) {
            start = std::min(start, current);
            end = offset;
        }
    }
    if (start == length)
        return {};
    auto lowered = icu::UnicodeString::fromUTF8(icu::StringPiece(text.data() + start, end - start));
    lowered.toLower(icu::Locale::getRoot());
    std::string result;
    lowered.toUTF8String(result);
    return result;
}

Tokenizer::Tokenizer(std::string_view json) {
    if (json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("Gemma tokenizer JSON contains a raw NUL byte");
    const auto root = nlohmann::json::parse(json);
    const auto& model = root.at("model");
    require_options(model, {{"type", "BPE"},
                            {"unk_token", "<unk>"},
                            {"byte_fallback", true},
                            {"ignore_merges", false},
                            {"dropout", nullptr},
                            {"fuse_unk", true},
                            {"continuing_subword_prefix", nullptr},
                            {"end_of_word_suffix", nullptr}});
    require_options(root.at("normalizer"),
                    {{"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", "▁"}});
    require_options(root.at("pre_tokenizer"), {{"type", "Split"},
                                               {"pattern", {{"String", " "}}},
                                               {"behavior", "MergedWithPrevious"},
                                               {"invert", false}});
    const auto& post = root.at("post_processor");
    const auto single = nlohmann::json::parse(
        R"([{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}])");
    require_options(post, {{"type", "TemplateProcessing"}, {"single", single}});
    require_options(post.at("special_tokens").at("<bos>"),
                    {{"ids", nlohmann::json::array({kBos})}});

    const auto& vocabulary = model.at("vocab");
    if (!vocabulary.is_object() || vocabulary.size() > static_cast<std::size_t>(kMaxVocabulary))
        throw std::invalid_argument("unexpected SANA-Video Gemma vocabulary size");
    const auto vocab_size = static_cast<std::int64_t>(vocabulary.size());
    std::vector<bool> used_ids(vocabulary.size());
    for (const auto& [token, id] : vocabulary.items()) {
        const auto index = token_id(id, vocab_size);
        if (used_ids[index])
            throw std::invalid_argument("duplicate SANA-Video Gemma vocabulary id");
        used_ids[index] = true;
        vocab_.emplace(token, index);
    }
    if (vocab_.at("<bos>") != kBos || vocab_.at("<pad>") != 0 || vocab_.at("<unk>") != kUnknown)
        throw std::invalid_argument("unexpected Gemma special token ids");
    for (unsigned byte = 0; byte < byte_tokens_.size(); ++byte) {
        char name[7]{};
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        const auto found = vocab_.find(name);
        byte_tokens_[byte] = found == vocab_.end() ? kMissingByte : found->second;
    }
    std::size_t rank = 0;
    for (const auto& pair : model.at("merges")) {
        auto [left, right] = merge_pieces(pair);
        merges_.emplace(pair_key(vocab_.at(left), vocab_.at(right)),
                        Merge{rank++, vocab_.at(left + right)});
    }
    for (const auto& item : root.at("added_tokens")) {
        const auto token = item.at("content").get<std::string>();
        const auto id = token_id(item.at("id"), vocab_size);
        require_options(
            item,
            {{"lstrip", false}, {"rstrip", false}, {"single_word", false}, {"normalized", false}});
        if (token.empty())
            throw std::invalid_argument("unsupported Gemma added token id");
        special_.emplace_back(token, id);
    }
    std::stable_sort(special_.begin(), special_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

void Tokenizer::encode_piece(std::string_view text, std::vector<std::int32_t>& output) const {
    // Spaces are normalized to the SentencePiece marker before the literal
    // space splitter runs. The resulting piece is therefore merged as one.
    std::vector<std::int32_t> ids;
    for (std::size_t offset = 0; offset < text.size();) {
        const auto length =
            std::min(utf8_width(static_cast<unsigned char>(text[offset])), text.size() - offset);
        const auto scalar = text.substr(offset, length);
        const std::string_view bytes = scalar == " " ? "▁" : scalar;
        const auto token = vocab_.find(std::string(bytes));
        if (token != vocab_.end()) {
            ids.push_back(token->second);
        } else {
            const auto unavailable = [&](unsigned char byte) {
                return byte_tokens_[byte] == kMissingByte;
            };
            if (std::any_of(bytes.begin(), bytes.end(), unavailable)) {
                // Byte fallback is all-or-nothing per Unicode scalar; the
                // pinned tokenizer has fuse_unk enabled.
                if (ids.empty() || ids.back() != kUnknown)
                    ids.push_back(kUnknown);
            } else {
                for (unsigned char byte : bytes)
                    ids.push_back(byte_tokens_[byte]);
            }
        }
        offset += length;
    }
    if (ids.empty())
        return;
    const std::size_t size = ids.size();
    std::vector<std::size_t> previous(size);
    std::vector<std::size_t> next(size);
    std::iota(next.begin(), next.end(), 1);
    for (std::size_t i = 0; i < size; ++i)
        previous[i] = i == 0 ? size : i - 1;

    struct Pair {
        std::size_t rank;
        std::size_t left;
        std::size_t right;
        std::uint64_t key;
        std::int32_t replacement;

        bool operator<(const Pair& other) const {
            if (rank != other.rank)
                return rank > other.rank;
            return left > other.left;
        }
    };
    std::priority_queue<Pair> pending;
    auto queue_pair = [&](std::size_t left) {
        if (left != size && next[left] != size) {
            const auto right = next[left];
            const auto key = pair_key(ids[left], ids[right]);
            const auto merge = merges_.find(key);
            if (merge != merges_.end())
                pending.push({merge->second.rank, left, right, key, merge->second.token});
        }
    };
    for (std::size_t i = 0; i + 1 < size; ++i)
        queue_pair(i);

    while (!pending.empty()) {
        const auto pair = pending.top();
        pending.pop();
        if (next[pair.left] != pair.right || pair.key != pair_key(ids[pair.left], ids[pair.right]))
            continue;
        const auto after = next[pair.right];
        ids[pair.left] = pair.replacement;
        next[pair.left] = after;
        next[pair.right] = size;
        if (after != size)
            previous[after] = pair.left;
        queue_pair(previous[pair.left]);
        queue_pair(pair.left);
    }
    for (std::size_t i = 0; i != size; i = next[i])
        output.push_back(ids[i]);
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view raw) const {
    std::vector<std::int32_t> ids{kBos};
    std::size_t previous = 0;
    for (std::size_t current = 0; current < raw.size();) {
        const auto suffix = raw.substr(current);
        const auto special = std::find_if(special_.begin(), special_.end(), [&](const auto& item) {
            return suffix.size() >= item.first.size() &&
                   suffix.compare(0, item.first.size(), item.first) == 0;
        });
        if (special == special_.end()) {
            ++current;
        } else {
            encode_piece(raw.substr(previous, current - previous), ids);
            ids.push_back(special->second);
            current += special->first.size();
            previous = current;
        }
    }
    encode_piece(raw.substr(previous), ids);
    return ids;
}

} // namespace trtmc::sana_video

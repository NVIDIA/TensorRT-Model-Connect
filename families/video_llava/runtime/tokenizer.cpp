/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/tokenizer.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace trtmc::video_llava {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kSpace = "\xe2\x96\x81"; // U+2581
constexpr std::string_view kReplacement = "\xef\xbf\xbd";
constexpr std::size_t kMaxVocabulary = 262144;
constexpr std::size_t kMaxMerges = 131072;
constexpr std::size_t kMaxAdded = 64;

constexpr std::string_view kExpectedPreTokenizer = R"({
    "type":"Metaspace",
    "replacement":"\u2581",
    "prepend_scheme":"first",
    "split":false
})";

constexpr std::string_view kExpectedDecoder = R"({
    "type":"Sequence",
    "decoders":[
        {"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
        {"type":"ByteFallback"},
        {"type":"Fuse"},
        {"type":"Strip","content":" ","start":1,"stop":0}
    ]
})";

constexpr std::string_view kExpectedPostSingle = R"([
    {"SpecialToken":{"id":"<s>","type_id":0}},
    {"Sequence":{"id":"A","type_id":0}}
])";

std::size_t utf8_width(std::string_view bytes) {
    const auto first = static_cast<uint8_t>(bytes.front());
    if (first < 0x80)
        return 1;
    if (first < 0xC2 || first > 0xF4)
        return 0;
    const std::size_t width = first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
    if (bytes.size() < width)
        return 0;
    const auto second = static_cast<uint8_t>(bytes[1]);
    if ((first == 0xE0 && second < 0xA0) || (first == 0xED && second >= 0xA0) ||
        (first == 0xF0 && second < 0x90) || (first == 0xF4 && second >= 0x90))
        return 0;
    for (std::size_t i = 1; i < width; ++i)
        if ((static_cast<uint8_t>(bytes[i]) & 0xC0) != 0x80)
            return 0;
    return width;
}

std::string byte_token(uint8_t byte) {
    constexpr std::string_view hex = "0123456789ABCDEF";
    return {'<', '0', 'x', hex[byte >> 4], hex[byte & 15], '>'};
}

uint64_t pair_key(int32_t left, int32_t right) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
           static_cast<uint32_t>(right);
}

int32_t checked_id(const Json& item, std::size_t upper_bound) {
    if (!item.is_number_unsigned() || item.get<uint64_t>() >= upper_bound)
        throw std::invalid_argument("Invalid Video-LLaVA tokenizer ID");
    return item.get<int32_t>();
}

bool matches_json(const Json& actual, const Json& expected) {
    return actual.dump() == expected.dump();
}

void append_fallback_bytes(std::string& text, std::string& bytes) {
    if (bytes.empty())
        return;
    std::string_view rest(bytes);
    bool valid = true;
    while (!rest.empty()) {
        const auto width = utf8_width(rest);
        if (width == 0) {
            valid = false;
            break;
        }
        rest.remove_prefix(width);
    }
    if (valid) {
        text += bytes;
    } else {
        for (std::size_t i = 0; i < bytes.size(); ++i)
            text += kReplacement;
    }
    bytes.clear();
}

struct Symbol {
    int32_t id;
    std::size_t previous;
    std::size_t next;
    std::size_t generation = 0;
    bool live = true;
};

using Candidate = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t, int32_t>;

} // namespace

Tokenizer::Tokenizer(std::string_view json, int32_t max_vocab_size) {
    if (max_vocab_size < 1 || static_cast<std::size_t>(max_vocab_size) > kMaxVocabulary)
        throw std::invalid_argument("Invalid Video-LLaVA maximum vocabulary size");
    const auto limit = static_cast<std::size_t>(max_vocab_size);
    const auto config = Json::parse(json);
    if (!config.is_object())
        throw std::invalid_argument("Video-LLaVA tokenizer JSON must be an object");
    if (!config.value("truncation", Json(nullptr)).is_null())
        throw std::invalid_argument("Video-LLaVA tokenizer does not support truncation");
    if (!config.contains("version") || config.at("version") != "1.0" ||
        !config.contains("normalizer") || !config.at("normalizer").is_null() ||
        !config.contains("pre_tokenizer") ||
        !matches_json(config.at("pre_tokenizer"), Json::parse(kExpectedPreTokenizer)) ||
        !config.contains("decoder") ||
        !matches_json(config.at("decoder"), Json::parse(kExpectedDecoder)))
        throw std::invalid_argument("Unsupported Video-LLaVA tokenizer pipeline");

    const auto& model = config.at("model");
    if (!model.is_object() || model.value("type", Json(nullptr)) != "BPE" ||
        model.value("byte_fallback", Json(nullptr)) != true ||
        model.value("unk_token", Json(nullptr)) != "<unk>" ||
        !model.value("dropout", Json(nullptr)).is_null() ||
        !model.value("continuing_subword_prefix", Json(nullptr)).is_null() ||
        !model.value("end_of_word_suffix", Json(nullptr)).is_null() ||
        model.value("ignore_merges", Json(false)) != false)
        throw std::invalid_argument("Unsupported Video-LLaVA BPE model configuration");

    const auto& vocab = model.at("vocab");
    if (!vocab.is_object() || vocab.empty() || vocab.size() > limit)
        throw std::invalid_argument("Invalid Video-LLaVA base vocabulary");
    tokens_.resize(vocab.size());
    special_ids_.assign(vocab.size(), false);
    for (const auto& [token, item] : vocab.items()) {
        const auto id = checked_id(item, vocab.size());
        if (token.empty() || token.size() > 256 || !tokens_[static_cast<std::size_t>(id)].empty())
            throw std::invalid_argument("Malformed or duplicate Video-LLaVA base token");
        tokens_[static_cast<std::size_t>(id)] = token;
        ids_.emplace(token, id);
    }

    const auto space_id = id_for_token(kSpace);
    if (space_id < 0)
        throw std::invalid_argument("Missing Video-LLaVA metaspace token");

    const auto& added = config.at("added_tokens");
    if (!added.is_array() || added.empty() || added.size() > kMaxAdded)
        throw std::invalid_argument("Invalid Video-LLaVA added_tokens table");
    for (const auto& entry : added) {
        if (!entry.is_object() || !entry.contains("id") || !entry.contains("content") ||
            !entry.at("content").is_string())
            throw std::invalid_argument("Invalid Video-LLaVA added_tokens entry");
        const auto id = checked_id(entry.at("id"), limit);
        const auto token = entry.at("content").get<std::string>();
        const auto found = ids_.find(token);
        if (token.size() < 2 || token.front() != '<' || token.back() != '>' || token.size() > 256 ||
            entry.value("special", Json(nullptr)) != true ||
            entry.value("normalized", Json(nullptr)) != false ||
            entry.value("single_word", Json(nullptr)) != false ||
            entry.value("lstrip", Json(nullptr)) != false ||
            entry.value("rstrip", Json(nullptr)) != false ||
            (found != ids_.end() && found->second != id))
            throw std::invalid_argument("Unsupported Video-LLaVA added token");
        const auto index = static_cast<std::size_t>(id);
        if (index == tokens_.size()) {
            tokens_.push_back(token);
            special_ids_.push_back(false);
            ids_.emplace(token, id);
        }
        if (index >= tokens_.size() || tokens_[index] != token || special_ids_[index])
            throw std::invalid_argument("Non-contiguous or duplicate Video-LLaVA added token ID");
        special_ids_[index] = true;
        special_tokens_.push_back(token);
    }

    if (special_ids_[static_cast<std::size_t>(space_id)])
        throw std::invalid_argument("Video-LLaVA metaspace token cannot be special");

    const auto padding = config.value("padding", Json(nullptr));
    if (!padding.is_null()) {
        const auto pad_id = id_for_token("<pad>");
        if (!padding.is_object() || padding.value("strategy", Json(nullptr)) != "BatchLongest" ||
            (padding.value("direction", Json(nullptr)) != "Left" &&
             padding.value("direction", Json(nullptr)) != "Right") ||
            !padding.value("pad_to_multiple_of", Json(nullptr)).is_null() ||
            padding.value("pad_token", Json(nullptr)) != "<pad>" || pad_id < 0 ||
            !special_ids_[static_cast<std::size_t>(pad_id)] || !padding.contains("pad_id") ||
            checked_id(padding.at("pad_id"), tokens_.size()) != pad_id ||
            !padding.contains("pad_type_id") || checked_id(padding.at("pad_type_id"), 1) != 0)
            throw std::invalid_argument("Unsupported Video-LLaVA tokenizer padding");
    }

    for (const auto* required : {"<unk>", "<s>", "</s>", "<image>", "<video>"}) {
        const auto id = id_for_token(required);
        if (id < 0 || !special_ids_[static_cast<std::size_t>(id)])
            throw std::invalid_argument(std::string("Missing Video-LLaVA special token ") +
                                        required);
    }

    for (unsigned int byte = 0; byte < byte_ids_.size(); ++byte) {
        const auto token = byte_token(static_cast<uint8_t>(byte));
        const auto id = id_for_token(token);
        if (!vocab.contains(token) || id < 0 || special_ids_[static_cast<std::size_t>(id)])
            throw std::invalid_argument("Incomplete Video-LLaVA byte-fallback vocabulary");
        byte_ids_[byte] = id;
        fallback_bytes_.emplace(id, static_cast<char>(byte));
    }

    const auto& merges = model.at("merges");
    if (!merges.is_array() || merges.size() > kMaxMerges)
        throw std::invalid_argument("Invalid Video-LLaVA merge table");
    for (std::size_t idx = 0; idx < merges.size(); ++idx) {
        if (!merges[idx].is_string())
            throw std::invalid_argument("Video-LLaVA merges must be uniform string pairs");
        const auto merge = merges[idx].get<std::string>();
        if (idx == 0 && merge.rfind("#version", 0) == 0)
            continue;
        const auto split = merge.find(' ');
        if (split == 0 || split == std::string::npos || split + 1 == merge.size() ||
            merge.find(' ', split + 1) != std::string::npos)
            throw std::invalid_argument("Malformed Video-LLaVA BPE merge entry");
        const auto left_str = merge.substr(0, split);
        const auto right_str = merge.substr(split + 1);
        const auto left = id_for_token(left_str);
        const auto right = id_for_token(right_str);
        const auto result = id_for_token(left_str + right_str);
        if (left < 0 || right < 0 || result < 0 || special_ids_[static_cast<std::size_t>(left)] ||
            special_ids_[static_cast<std::size_t>(right)] ||
            special_ids_[static_cast<std::size_t>(result)] ||
            !merges_.emplace(pair_key(left, right), Rule{merges_.size(), result}).second)
            throw std::invalid_argument("Invalid or duplicate Video-LLaVA BPE merge");
    }

    const auto& post = config.at("post_processor");
    bos_id_ = id_for_token("<s>");
    if (!post.is_object() || post.value("type", Json(nullptr)) != "TemplateProcessing" ||
        !post.contains("single") ||
        !matches_json(post.at("single"), Json::parse(kExpectedPostSingle)) ||
        !post.contains("special_tokens") || !post.at("special_tokens").is_object() ||
        !post.at("special_tokens").contains("<s>") ||
        !post.at("special_tokens").at("<s>").is_object() ||
        !post.at("special_tokens").at("<s>").contains("ids") ||
        !matches_json(post.at("special_tokens").at("<s>").at("ids"), Json::array({bos_id_})))
        throw std::invalid_argument("Unsupported Video-LLaVA tokenizer post_processor");
}

int32_t Tokenizer::id_for_token(std::string_view token) const {
    const auto iter = ids_.find(std::string(token));
    return iter == ids_.end() ? -1 : iter->second;
}

bool Tokenizer::is_special(int32_t id) const {
    return id >= 0 && static_cast<std::size_t>(id) < special_ids_.size() &&
           special_ids_[static_cast<std::size_t>(id)];
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<int32_t> ids{bos_id_};
    std::size_t start = 0;
    std::size_t search = 0;
    while ((search = text.find('<', search)) != std::string_view::npos) {
        const std::string* matched = nullptr;
        for (const auto& special : special_tokens_)
            if (text.compare(search, special.size(), special) == 0 &&
                (!matched || special.size() > matched->size()))
                matched = &special;
        if (!matched) {
            ++search;
            continue;
        }
        if (search != start)
            encode_piece(text.substr(start, search - start), start == 0, ids);
        ids.push_back(ids_.at(*matched));
        search += matched->size();
        start = search;
    }
    if (start != text.size())
        encode_piece(text.substr(start), start == 0, ids);
    return ids;
}

void Tokenizer::encode_piece(std::string_view text, bool at_start,
                             std::vector<int32_t>& out) const {
    std::vector<Symbol> symbols;
    auto push = [&](int32_t id) {
        const auto index = symbols.size();
        symbols.push_back({id, index == 0 ? static_cast<std::size_t>(-1) : index - 1, index + 1});
    };

    // Metaspace(replacement="▁", prepend_scheme="first", split=false):
    // prepend "▁" only at byte offset 0 when the replaced text does not start with "▁".
    if (at_start && !text.empty() && text.front() != ' ' &&
        text.compare(0, kSpace.size(), kSpace) != 0)
        push(ids_.at(std::string(kSpace)));

    while (!text.empty()) {
        const auto width = utf8_width(text);
        if (width == 0)
            throw std::invalid_argument("Video-LLaVA input text must be valid UTF-8");
        const auto character = text.substr(0, width);
        const auto id = id_for_token(character == " " ? kSpace : character);
        if (id >= 0 && !special_ids_[static_cast<std::size_t>(id)])
            push(id);
        else
            for (unsigned char byte : character)
                push(byte_ids_[byte]);
        text.remove_prefix(width);
    }

    if (symbols.empty())
        return;

    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    auto schedule = [&](std::size_t left) {
        if (left >= symbols.size() || symbols[left].next >= symbols.size())
            return;
        const auto right = symbols[left].next;
        const auto found = merges_.find(pair_key(symbols[left].id, symbols[right].id));
        if (found != merges_.end())
            queue.emplace(found->second.rank, left, symbols[left].generation,
                          symbols[right].generation, found->second.result);
    };
    for (std::size_t index = 0; index < symbols.size(); ++index)
        schedule(index);

    while (!queue.empty()) {
        const auto [rank, left, left_gen, right_gen, result] = queue.top();
        queue.pop();
        auto& first = symbols[left];
        if (!first.live || first.generation != left_gen || first.next >= symbols.size())
            continue;
        auto& second = symbols[first.next];
        if (!second.live || second.generation != right_gen)
            continue;
        first.id = result;
        ++first.generation;
        first.next = second.next;
        second.live = false;
        if (first.next < symbols.size())
            symbols[first.next].previous = left;
        if (first.previous < symbols.size())
            schedule(first.previous);
        schedule(left);
    }

    for (std::size_t index = 0; index < symbols.size(); index = symbols[index].next)
        out.push_back(symbols[index].id);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string text;
    std::string bytes;
    for (int32_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size())
            throw std::invalid_argument(
                "Video-LLaVA decode ID is outside the tokenizer vocabulary");
        if (special_ids_[static_cast<std::size_t>(id)])
            continue;
        const auto found = fallback_bytes_.find(id);
        if (found != fallback_bytes_.end()) {
            bytes += found->second;
            continue;
        }
        append_fallback_bytes(text, bytes);
        std::string_view token(tokens_[static_cast<std::size_t>(id)]);
        while (!token.empty()) {
            if (token.compare(0, kSpace.size(), kSpace) == 0) {
                text += ' ';
                token.remove_prefix(kSpace.size());
            } else {
                text += token.front();
                token.remove_prefix(1);
            }
        }
    }
    append_fallback_bytes(text, bytes);
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}

} // namespace trtmc::video_llava

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace trtmc::llava_next {
namespace {
using Json = nlohmann::json;
constexpr std::string_view kSpace = "▁";
constexpr std::string_view kReplacement = "\xef\xbf\xbd";
constexpr std::size_t kMaxVocabulary = 32064;
constexpr std::size_t kMaxMerges = 65536;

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
    return (static_cast<uint64_t>(left) << 32) | static_cast<uint32_t>(right);
}

int32_t checked_id(const Json& item, std::size_t upper_bound) {
    if (!item.is_number_unsigned() || item.get<uint64_t>() >= upper_bound)
        throw std::invalid_argument("Invalid LLaVA-NeXT tokenizer ID");
    return item.get<int32_t>();
}

constexpr std::string_view kNormalizer = R"({
    "type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},
      {"type":"Replace","pattern":{"String":" "},"content":"▁"}]})";
constexpr std::string_view kDecoder = R"({
    "type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
      {"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]})";

struct Rule {
    std::size_t rank;
    int32_t result;
};

// Compare the canonical JSON representations so integers and floats stay distinct.
bool matches_json(const Json& actual, const Json& expected) {
    return actual.dump() == expected.dump();
}

class Tokenizer final : public ITokenizer {
  public:
    explicit Tokenizer(const Json& config) {
        if (!config.value("truncation", Json(nullptr)).is_null())
            throw std::invalid_argument("LLaVA-NeXT tokenizer requires untruncated input");
        const auto& model = config.at("model");
        if (config.at("version") != "1.0" || config.at("pre_tokenizer") != nullptr ||
            !matches_json(config.at("normalizer"), Json::parse(kNormalizer)) ||
            !matches_json(config.at("decoder"), Json::parse(kDecoder)) ||
            model.at("type") != "BPE" || model.at("byte_fallback") != true ||
            model.at("unk_token") != "<unk>" || model.at("dropout") != nullptr ||
            model.at("continuing_subword_prefix") != nullptr ||
            model.at("end_of_word_suffix") != nullptr || model.value("ignore_merges", false))
            throw std::invalid_argument("Unsupported LLaVA-NeXT tokenizer configuration");
        const auto& vocab = model.at("vocab");
        load_vocab(vocab);
        const auto space_id = id_for_token(kSpace);
        if (space_id < 0)
            throw std::invalid_argument("Missing LLaVA-NeXT base whitespace token");
        load_special(config.at("added_tokens"));
        const auto padding = config.value("padding", Json(nullptr));
        if (!padding.is_null()) {
            const auto id = id_for_token("<pad>");
            if (!padding.is_object() ||
                padding.value("strategy", Json(nullptr)) != "BatchLongest" ||
                (padding.value("direction", Json(nullptr)) != "Left" &&
                 padding.value("direction", Json(nullptr)) != "Right") ||
                !padding.value("pad_to_multiple_of", Json(nullptr)).is_null() ||
                padding.value("pad_token", Json(nullptr)) != "<pad>" || id < 0 ||
                !special_ids_[id] || !padding.contains("pad_id") ||
                checked_id(padding.at("pad_id"), tokens_.size()) != id ||
                !padding.contains("pad_type_id") || checked_id(padding.at("pad_type_id"), 1) != 0)
                throw std::invalid_argument("Unsupported LLaVA-NeXT tokenizer padding");
        }
        if (special_ids_[space_id])
            throw std::invalid_argument("LLaVA-NeXT whitespace token cannot be special");
        for (const auto token : {"<s>", "</s>", "<image>"}) {
            const auto id = id_for_token(token);
            if (id < 0 || !special_ids_[id])
                throw std::invalid_argument("Missing LLaVA-NeXT special control token");
        }
        load_merges(model.at("merges"));
        for (unsigned int byte = 0; byte < byte_ids_.size(); ++byte) {
            const auto token = byte_token(static_cast<uint8_t>(byte));
            const auto id = id_for_token(token);
            if (!vocab.contains(token) || id < 0 || special_ids_[id])
                throw std::invalid_argument("Incomplete LLaVA-NeXT byte-fallback vocabulary");
            byte_ids_[byte] = id;
            fallback_bytes_.emplace(id, static_cast<char>(byte));
        }
        const auto& post = config.at("post_processor");
        const auto expected_single = Json::parse(R"([{"SpecialToken":{"id":"<s>","type_id":0}},
                                                      {"Sequence":{"id":"A","type_id":0}}])");
        if (post.at("type") != "TemplateProcessing" ||
            !matches_json(post.at("single"), expected_single) ||
            !matches_json(post.at("special_tokens").at("<s>").at("ids"), Json::array({1})) ||
            id_for_token("<s>") != 1)
            throw std::invalid_argument("Unsupported LLaVA-NeXT token post-processor");
    }

    std::vector<int32_t> encode(std::string_view text) const override {
        std::vector<int32_t> ids{1};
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
                encode_piece(text.substr(start, search - start), ids);
            ids.push_back(ids_.at(*matched));
            search += matched->size();
            start = search;
        }
        if (start != text.size())
            encode_piece(text.substr(start), ids);
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string text;
        std::string bytes;
        for (int32_t id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size())
                throw std::invalid_argument("LLaVA-NeXT decode ID is outside the vocabulary");
            if (special_ids_[id])
                continue;
            const auto found = fallback_bytes_.find(id);
            if (found != fallback_bytes_.end()) {
                bytes += found->second;
                continue;
            }
            append_bytes(text, bytes);
            auto token = std::string_view(tokens_[id]);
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
        append_bytes(text, bytes);
        if (!text.empty() && text.front() == ' ')
            text.erase(0, 1);
        return text;
    }

    int32_t id_for_token(std::string_view token) const override {
        // The owning map uses strings so keys are never backed by checkpoint memory.
        const auto iter = ids_.find(std::string(token));
        return iter == ids_.end() ? -1 : iter->second;
    }

    std::size_t vocabulary_size() const override { return tokens_.size(); }
    std::size_t longest_token() const override { return longest_; }

  private:
    struct Symbol {
        int32_t id;
        std::size_t previous;
        std::size_t next;
        std::size_t generation = 0;
        bool live = true;
    };
    using Candidate = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t, int32_t>;

    void load_vocab(const Json& vocab) {
        if (!vocab.is_object() || vocab.empty() || vocab.size() > kMaxVocabulary)
            throw std::invalid_argument("Invalid LLaVA-NeXT base vocabulary");
        tokens_.resize(vocab.size());
        special_ids_.resize(vocab.size());
        for (const auto& [token, item] : vocab.items()) {
            const auto id = checked_id(item, vocab.size());
            if (token.empty() || token.size() > 256 || !tokens_[id].empty())
                throw std::invalid_argument("Malformed or duplicate LLaVA-NeXT base token");
            tokens_[id] = token;
            ids_.emplace(token, id);
            longest_ = std::max(longest_, token.size());
        }
    }

    void load_special(const Json& added) {
        if (!added.is_array() || added.empty() || added.size() > 32)
            throw std::invalid_argument("Invalid LLaVA-NeXT special-token table");
        for (const auto& entry : added) {
            const auto id = checked_id(entry.at("id"), kMaxVocabulary);
            const auto token = entry.at("content").get<std::string>();
            const auto found = ids_.find(token);
            if (token.empty() || token.front() != '<' || token.back() != '>' ||
                token.size() > 256 || entry.at("special") != true ||
                entry.at("normalized") != false || entry.at("single_word") != false ||
                entry.at("lstrip") != false || entry.at("rstrip") != false ||
                (found != ids_.end() && found->second != id))
                throw std::invalid_argument("Unsupported LLaVA-NeXT added token");
            const auto index = static_cast<std::size_t>(id);
            if (index == tokens_.size()) {
                tokens_.push_back(token);
                special_ids_.push_back(false);
                ids_.emplace(token, id);
            }
            if (index >= tokens_.size() || tokens_[index] != token || special_ids_[index])
                throw std::invalid_argument("Noncanonical LLaVA-NeXT added-token ID");
            special_ids_[index] = true;
            special_tokens_.push_back(token);
            longest_ = std::max(longest_, token.size());
        }
    }

    void load_merges(const Json& merges) {
        if (!merges.is_array() || merges.size() > kMaxMerges)
            throw std::invalid_argument("Invalid LLaVA-NeXT merge table");
        for (const auto& entry : merges) {
            const auto merge = entry.get<std::string>();
            const auto split = merge.find(' ');
            if (split == 0 || split == std::string::npos || split + 1 == merge.size() ||
                merge.find(' ', split + 1) != std::string::npos)
                throw std::invalid_argument("LLaVA-NeXT merges must be uniform string pairs");
            const auto a = merge.substr(0, split);
            const auto b = merge.substr(split + 1);
            const auto left = id_for_token(a), right = id_for_token(b),
                       result = id_for_token(a + b);
            if (left < 0 || right < 0 || result < 0 || special_ids_[left] || special_ids_[right] ||
                special_ids_[result] ||
                !merges_.emplace(pair_key(left, right), Rule{merges_.size(), result}).second)
                throw std::invalid_argument("Invalid or duplicate LLaVA-NeXT BPE merge");
        }
    }

    static void append_bytes(std::string& text, std::string& bytes) {
        const auto valid = [&]() {
            auto rest = std::string_view(bytes);
            while (!rest.empty()) {
                const auto width = utf8_width(rest);
                if (width == 0)
                    return false;
                rest.remove_prefix(width);
            }
            return true;
        }();
        if (valid)
            text += bytes;
        else
            for (std::size_t i = 0; i < bytes.size(); ++i)
                text += kReplacement;
        bytes.clear();
    }

    void encode_piece(std::string_view text, std::vector<int32_t>& out) const {
        std::vector<Symbol> symbols;
        auto push = [&](int32_t id) {
            const auto index = symbols.size();
            symbols.push_back({id, index - 1, index + 1});
        };
        push(ids_.at(std::string(kSpace)));
        while (!text.empty()) {
            const auto width = utf8_width(text);
            if (width == 0)
                throw std::invalid_argument("LLaVA-NeXT question must be valid UTF-8");
            const auto character = text.substr(0, width);
            const auto id = id_for_token(character == " " ? kSpace : character);
            if (id >= 0 && !special_ids_[id])
                push(id);
            else
                for (unsigned char byte : character)
                    push(byte_ids_[byte]);
            text.remove_prefix(width);
        }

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
            const auto [rank, left, left_generation, right_generation, result] = queue.top();
            queue.pop();
            auto& first = symbols[left];
            if (!first.live || first.generation != left_generation || first.next >= symbols.size())
                continue;
            auto& second = symbols[first.next];
            if (!second.live || second.generation != right_generation)
                continue;
            first.id = result;
            ++first.generation;
            first.next = second.next;
            second.live = false;
            if (first.next < symbols.size())
                symbols[first.next].previous = left;
            schedule(first.previous);
            schedule(left);
        }
        for (std::size_t index = 0; index < symbols.size(); index = symbols[index].next)
            out.push_back(symbols[index].id);
    }

    std::vector<std::string> tokens_;
    std::vector<bool> special_ids_;
    std::vector<std::string> special_tokens_;
    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<int32_t, char> fallback_bytes_;
    std::unordered_map<uint64_t, Rule> merges_;
    std::array<int32_t, 256> byte_ids_{};
    std::size_t longest_ = 0;
};
} // namespace

int32_t greedy_token(Span<const float> logits, std::size_t vocabulary_size) {
    if (vocabulary_size == 0 || vocabulary_size > logits.size())
        throw std::invalid_argument("LLaVA-NeXT logits do not cover the tokenizer vocabulary");
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.begin() + vocabulary_size) -
                                logits.begin());
}

std::unique_ptr<ITokenizer> make_tokenizer(std::string_view json) {
    return std::make_unique<Tokenizer>(Json::parse(json));
}
} // namespace trtmc::llava_next

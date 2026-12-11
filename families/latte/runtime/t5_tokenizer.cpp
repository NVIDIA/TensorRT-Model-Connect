/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/latte/runtime/t5_tokenizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/uchar.h>
#include <unordered_set>

namespace trtmc::latte {
namespace {

using nlohmann::json;

constexpr std::string_view kMetaspace = "\xe2\x96\x81"; // U+2581
constexpr std::size_t kMaxPieceBytes = 256; // Must match MAX_PIECE_BYTES in tokenizer_asset.py.
constexpr double kUnknownPenalty = 10.0;    // tokenizers Unigram K_UNK_PENALTY
constexpr std::size_t kMaxPromptBytes = 1024 * 1024; // 1 MiB prompt ceiling (bounds Viterbi work)

void require(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(std::string("Latte tokenizer: ") + message);
}

json parse_json_no_duplicates(const char* data, std::size_t size) {
    std::vector<std::unordered_set<std::string>> key_stack;
    const json::parser_callback_t cb = [&](int /*depth*/, json::parse_event_t event,
                                           json& parsed) -> bool {
        if (event == json::parse_event_t::object_start) {
            key_stack.emplace_back();
        } else if (event == json::parse_event_t::object_end) {
            if (!key_stack.empty())
                key_stack.pop_back();
        } else if (event == json::parse_event_t::key) {
            if (!key_stack.empty() && !key_stack.back().insert(parsed.get<std::string>()).second)
                throw std::invalid_argument("Latte tokenizer: duplicate JSON key: " +
                                            parsed.get<std::string>());
        }
        return true;
    };
    return json::parse(data, data + size, cb);
}

std::int32_t require_i32(const json& value, const char* message, std::int32_t minimum,
                         std::int32_t maximum) {
    require(value.is_number_integer() || value.is_number_unsigned(), message);
    if (value.is_number_unsigned()) {
        const auto uval = value.get<std::uint64_t>();
        require(uval <= static_cast<std::uint64_t>(maximum), message);
        const auto sval = static_cast<std::int32_t>(uval);
        require(sval >= minimum, message);
        return sval;
    }
    const auto sval = value.get<std::int64_t>();
    require(sval >= minimum && sval <= maximum, message);
    return static_cast<std::int32_t>(sval);
}

bool require_bool_or_default(const json& obj, const char* key, bool fallback) {
    if (!obj.contains(key))
        return fallback;
    const auto& value = obj.at(key);
    require(value.is_boolean(), "tokenizer option must be a boolean");
    return value.get<bool>();
}

// Length of UTF-8 sequence at text[position], or 0 when invalid.
std::size_t utf8_length(std::string_view text, std::size_t position, char32_t& code) {
    const auto lead = static_cast<unsigned char>(text[position]);
    std::size_t length = 0;
    char32_t value = 0;
    char32_t minimum = 0;
    if (lead < 0x80) {
        code = lead;
        return 1;
    }
    if ((lead & 0xE0) == 0xC0) {
        length = 2;
        value = lead & 0x1F;
        minimum = 0x80;
    } else if ((lead & 0xF0) == 0xE0) {
        length = 3;
        value = lead & 0x0F;
        minimum = 0x800;
    } else if ((lead & 0xF8) == 0xF0) {
        length = 4;
        value = lead & 0x07;
        minimum = 0x10000;
    } else {
        return 0;
    }
    if (position + length > text.size())
        return 0;
    for (std::size_t index = 1; index < length; ++index) {
        const auto byte = static_cast<unsigned char>(text[position + index]);
        if ((byte & 0xC0) != 0x80)
            return 0;
        value = (value << 6) | (byte & 0x3F);
    }
    if (value < minimum || value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF))
        return 0;
    code = value;
    return length;
}

bool word_character(char32_t cp) {
    return u_hasBinaryProperty(cp, UCHAR_ALPHABETIC) ||
           u_hasBinaryProperty(cp, UCHAR_JOIN_CONTROL) ||
           (U_GET_GC_MASK(cp) & (U_GC_M_MASK | U_GC_ND_MASK | U_GC_PC_MASK)) != 0;
}

bool word_boundary(std::string_view text, std::size_t start, std::size_t end) {
    char32_t code = 0;
    if (start != 0) {
        auto previous = start - 1;
        while (previous != 0 && (static_cast<unsigned char>(text[previous]) & 0xC0) == 0x80)
            --previous;
        utf8_length(text, previous, code);
        if (word_character(code))
            return false;
    }
    if (end != text.size()) {
        utf8_length(text, end, code);
        if (word_character(code))
            return false;
    }
    return true;
}

// Unicode White_Space (matches Rust char::is_whitespace used by tokenizers WhitespaceSplit).
bool is_whitespace(char32_t code) {
    return (code >= 0x09 && code <= 0x0D) || code == 0x20 || code == 0x85 || code == 0xA0 ||
           code == 0x1680 || (code >= 0x2000 && code <= 0x200A) || code == 0x2028 ||
           code == 0x2029 || code == 0x202F || code == 0x205F || code == 0x3000;
}

void validate_configuration(const json& root) {
    require(root.is_object(), "root must be a JSON object");
    if (root.contains("version"))
        require(root.at("version").is_string() && root.at("version").get<std::string>() == "1.0",
                "only tokenizer JSON version 1.0 is supported");
    require(root.contains("normalizer") && root.at("normalizer").is_null(),
            "a normalizer is not supported");
    const json expected_pre = {
        {"type", "Sequence"},
        {"pretokenizers", json::array({{{"type", "WhitespaceSplit"}},
                                       {{"type", "Metaspace"},
                                        {"replacement", std::string(kMetaspace)},
                                        {"prepend_scheme", "always"},
                                        {"split", true}}})}};
    require(root.contains("pre_tokenizer") && root.at("pre_tokenizer") == expected_pre,
            "only WhitespaceSplit + always-prepended splitting Metaspace is supported");
    require(root.contains("post_processor") && root.at("post_processor").is_object(),
            "missing post_processor");
    const auto& post = root.at("post_processor");
    const json single = json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
                                     {{"SpecialToken", {{"id", "</s>"}, {"type_id", 0}}}}});
    const json expected_special = {
        {"</s>", {{"id", "</s>"}, {"ids", json::array({1})}, {"tokens", json::array({"</s>"})}}}};
    require(post.contains("type") && post.at("type") == "TemplateProcessing" &&
                post.contains("single") && post.at("single") == single &&
                post.contains("special_tokens") && post.at("special_tokens") == expected_special,
            "the post-processor must append </s> (id 1) only");
    require(root.contains("model") && root.at("model").is_object(), "missing model");
    const auto& model = root.at("model");
    require(model.contains("type") && model.at("type") == "Unigram", "the model must be Unigram");
    require(!require_bool_or_default(model, "byte_fallback", false),
            "byte fallback is not supported");
}

} // namespace

T5Tokenizer::T5Tokenizer(const char* data, std::size_t size, std::int32_t vocab_limit) {
    require(data != nullptr && size > 0, "tokenizer JSON is empty");
    const auto root = parse_json_no_duplicates(data, size);
    validate_configuration(root);
    const auto& model = root.at("model");
    require(model.contains("vocab") && model.at("vocab").is_array() && !model.at("vocab").empty(),
            "the vocabulary is empty");
    const auto& vocab = model.at("vocab");
    require(vocab.size() <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
            "vocabulary size exceeds int32 range");
    const auto vocab_size = static_cast<std::int32_t>(vocab.size());
    const std::int32_t max_id = vocab_limit > 0 ? vocab_limit : vocab_size;
    require(vocab_size <= max_id, "vocabulary exceeds text_encoder embedding table");

    require(model.contains("unk_id"), "missing unk_id");
    unk_id_ = require_i32(model.at("unk_id"), "unk_id is out of range", 0, vocab_size - 1);

    trie_.emplace_back();
    scores_.reserve(vocab.size());
    double minimum = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < vocab.size(); ++index) {
        const auto& entry = vocab[index];
        require(entry.is_array() && entry.size() == 2 && entry[0].is_string() &&
                    entry[1].is_number(),
                "invalid vocabulary entry");
        const auto piece = entry[0].get<std::string>();
        const double score = entry[1].get<double>();
        require(!piece.empty(), "the vocabulary has an empty piece");
        require(piece.size() <= kMaxPieceBytes, "vocabulary piece exceeds 256 UTF-8 bytes");
        require(std::isfinite(score), "vocabulary score must be finite");
        const auto id = static_cast<std::int32_t>(index);
        require(ids_.emplace(piece, id).second, "the vocabulary has a duplicate piece");
        scores_.push_back(score);
        minimum = std::min(minimum, score);
        insert(piece, id);
    }
    unk_score_ = minimum - kUnknownPenalty;

    const auto pad = ids_.find("<pad>");
    const auto eos = ids_.find("</s>");
    require(pad != ids_.end() && pad->second == 0 && eos != ids_.end() && eos->second == 1,
            "<pad> must be id 0 and </s> must be id 1");
    pad_id_ = pad->second;
    eos_id_ = eos->second;

    if (root.contains("added_tokens")) {
        require(root.at("added_tokens").is_array(), "added_tokens must be an array");
        std::unordered_set<std::string> seen_added;
        std::unordered_set<std::int32_t> seen_added_ids;
        std::int32_t next_extra_id = vocab_size;
        for (const auto& token : root.at("added_tokens")) {
            require(token.is_object(), "added_tokens entry must be an object");
            require(!require_bool_or_default(token, "normalized", false),
                    "normalized added tokens are not supported");
            const bool single_word = require_bool_or_default(token, "single_word", false);
            const bool lstrip = require_bool_or_default(token, "lstrip", false);
            const bool rstrip = require_bool_or_default(token, "rstrip", false);
            require(token.contains("content") && token.at("content").is_string(),
                    "added token missing content");
            require(token.contains("id"), "added token missing id");
            const auto content = token.at("content").get<std::string>();
            require(!content.empty(), "an added token is empty");
            require(content.size() <= kMaxPieceBytes, "added token exceeds 256 UTF-8 bytes");
            require(seen_added.insert(content).second, "duplicate added token");
            const std::int32_t id =
                require_i32(token.at("id"), "added token id out of range", 0, max_id - 1);
            require(seen_added_ids.insert(id).second, "duplicate added token id");
            if (id < vocab_size) {
                const auto found = ids_.find(content);
                require(found != ids_.end() && found->second == id,
                        "added token id disagrees with vocabulary");
            } else {
                require(id == next_extra_id,
                        "added tokens above vocabulary size must have contiguous ids");
                ++next_extra_id;
            }
            added_.push_back({content, id, lstrip, rstrip, single_word});
        }
    }
}

void T5Tokenizer::insert(const std::string& piece, std::int32_t id) {
    std::int32_t node = 0;
    for (const char character : piece) {
        const auto byte = static_cast<unsigned char>(character);
        const auto found = trie_[static_cast<std::size_t>(node)].children.find(byte);
        if (found != trie_[static_cast<std::size_t>(node)].children.end()) {
            node = found->second;
            continue;
        }
        const auto next = static_cast<std::int32_t>(trie_.size());
        trie_[static_cast<std::size_t>(node)].children.emplace(byte, next);
        trie_.emplace_back();
        node = next;
    }
    trie_[static_cast<std::size_t>(node)].token = id;
}

// tokenizers Unigram::encode_optimized followed by fuse_unk backtrack.
void T5Tokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& ids,
                               std::size_t limit) const {
    if (ids.size() >= limit)
        return;
    struct Best {
        std::int32_t id{-1};
        double score{0.0};
        std::size_t start{0};
        bool set{false};
    };
    const std::size_t size = piece.size();
    std::vector<Best> best(size + 1);
    best[0].set = true;
    std::size_t start = 0;
    while (start < size) {
        char32_t code = 0;
        const std::size_t width = utf8_length(piece, start, code);
        const double base = best[start].score;
        bool single = false;
        std::int32_t node = 0;
        for (std::size_t end = start; end < size; ++end) {
            const auto& children = trie_[static_cast<std::size_t>(node)].children;
            const auto found = children.find(static_cast<unsigned char>(piece[end]));
            if (found == children.end())
                break;
            node = found->second;
            const std::int32_t token = trie_[static_cast<std::size_t>(node)].token;
            if (token < 0)
                continue;
            auto& target = best[end + 1];
            const double candidate = base + scores_[static_cast<std::size_t>(token)];
            if (!target.set || candidate > target.score)
                target = {token, candidate, start, true};
            if (end + 1 - start == width)
                single = true;
        }
        if (!single) {
            auto& target = best[start + width];
            const double candidate = base + unk_score_;
            if (!target.set || candidate > target.score)
                target = {unk_id_, candidate, start, true};
        }
        start += width;
    }
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    std::size_t end = size;
    std::size_t unknown_end = 0;
    bool in_unknown = false;
    while (end > 0) {
        const auto& node = best[end];
        if (node.id == unk_id_) {
            if (!in_unknown)
                unknown_end = end;
            in_unknown = true;
        } else {
            if (in_unknown)
                spans.emplace_back(end, unknown_end);
            in_unknown = false;
            spans.emplace_back(node.start, end);
        }
        end = node.start;
    }
    if (in_unknown)
        spans.emplace_back(0, unknown_end);
    for (auto span = spans.rbegin(); span != spans.rend() && ids.size() < limit; ++span) {
        const auto found =
            ids_.find(std::string(piece.substr(span->first, span->second - span->first)));
        ids.push_back(found == ids_.end() ? unk_id_ : found->second);
    }
}

void T5Tokenizer::encode_text(std::string_view text, std::vector<std::int32_t>& ids,
                              std::size_t limit) const {
    std::size_t position = 0;
    while (position < text.size() && ids.size() < limit) {
        char32_t code = 0;
        std::size_t width = utf8_length(text, position, code);
        if (is_whitespace(code)) {
            position += width;
            continue;
        }
        std::size_t end = position;
        while (end < text.size()) {
            width = utf8_length(text, end, code);
            if (is_whitespace(code))
                break;
            end += width;
        }
        // Metaspace: prepend U+2581 unless present, then split before each U+2581.
        std::string word(text.substr(position, end - position));
        if (word.compare(0, kMetaspace.size(), kMetaspace) != 0)
            word.insert(0, kMetaspace);
        std::size_t begin = 0;
        while (begin < word.size() && ids.size() < limit) {
            std::size_t next = word.find(kMetaspace, begin + kMetaspace.size());
            if (next == std::string::npos)
                next = word.size();
            encode_piece(std::string_view(word).substr(begin, next - begin), ids, limit);
            begin = next;
        }
        position = end;
    }
}

std::vector<std::int32_t> T5Tokenizer::encode_limited(std::string_view text,
                                                      std::size_t limit) const {
    require(text.size() <= kMaxPromptBytes, "the prompt exceeds the 1 MiB byte limit");
    for (std::size_t position = 0; position < text.size();) {
        char32_t code = 0;
        const std::size_t width = utf8_length(text, position, code);
        require(width != 0, "the prompt is not valid UTF-8");
        position += width;
    }
    std::vector<std::int32_t> ids;
    std::size_t segment = 0;
    std::size_t position = 0;
    const auto longest_raw_match = [&](std::size_t start) -> const AddedToken* {
        const AddedToken* longest = nullptr;
        for (const auto& token : added_) {
            if ((longest == nullptr || token.content.size() > longest->content.size()) &&
                text.compare(start, token.content.size(), token.content) == 0)
                longest = &token;
        }
        return longest;
    };
    // Tokenizers selects leftmost-longest raw matches before checking word boundaries.
    while (position < text.size() && ids.size() < limit) {
        const auto* match = longest_raw_match(position);
        if (match == nullptr) {
            char32_t code = 0;
            const std::size_t width = utf8_length(text, position, code);
            // Flush completed whitespace-delimited words early so multi-MB prompts stop at limit.
            if (is_whitespace(code) && position > segment) {
                // Only flush if the next token cannot lstrip back into this whitespace run;
                // flush up to the end of the non-whitespace word preceding this whitespace.
                encode_text(text.substr(segment, position - segment), ids, limit);
                segment = position;
                if (ids.size() >= limit)
                    break;
            }
            position += width;
            continue;
        }
        std::size_t match_start = position;
        std::size_t match_end = position + match->content.size();
        if (match->single_word && !word_boundary(text, match_start, match_end)) {
            position = match_end;
            continue;
        }
        if (match->lstrip) {
            std::size_t scan = segment;
            std::size_t ws_start = match_start;
            while (scan < match_start) {
                char32_t code = 0;
                const std::size_t width = utf8_length(text, scan, code);
                if (!is_whitespace(code))
                    ws_start = scan + width;
                scan += width;
            }
            match_start = ws_start;
        }
        if (match->rstrip) {
            while (match_end < text.size()) {
                // Preserve a later literal added token that starts with whitespace (matches
                // tokenizers).
                const auto* next = longest_raw_match(match_end);
                if (next && (!next->single_word ||
                             word_boundary(text, match_end, match_end + next->content.size())))
                    break;
                char32_t code = 0;
                const std::size_t width = utf8_length(text, match_end, code);
                if (!is_whitespace(code))
                    break;
                match_end += width;
            }
        }
        encode_text(text.substr(segment, match_start - segment), ids, limit);
        if (ids.size() < limit)
            ids.push_back(match->id);
        position = match_end;
        segment = match_end;
    }
    if (ids.size() < limit)
        encode_text(text.substr(segment), ids, limit);
    ids.push_back(eos_id_);
    return ids;
}

std::vector<std::int32_t> T5Tokenizer::encode(std::string_view text) const {
    return encode_limited(text, std::numeric_limits<std::size_t>::max());
}

std::vector<std::int32_t> T5Tokenizer::encode_padded(std::string_view text, std::size_t length,
                                                     std::size_t& used) const {
    require(length >= 1, "the text length must be positive");
    auto ids = encode_limited(text, length - 1);
    used = ids.size();
    ids.resize(length, pad_id_);
    return ids;
}

} // namespace trtmc::latte

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics2/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::idefics2 {
namespace {
constexpr std::int32_t kBaseVocabulary = 32000;
constexpr std::string_view kFakeImageMarker = "<fake_token_around_image>";
constexpr std::int32_t kVocabulary = 32003;
constexpr std::array<std::pair<std::string_view, std::int32_t>, 6> specials{{
    {"<unk>", 0},
    {"<s>", 1},
    {"</s>", 2},
    {kFakeImageMarker, 32000},
    {"<image>", 32001},
    {"<end_of_utterance>", 32002},
}};

[[noreturn]] void invalid_model() {
    throw std::invalid_argument("idefics2 requires its 32000-piece SentencePiece BPE model");
}

std::uint64_t read_varint(std::string_view& source) {
    std::uint64_t value = 0;
    for (int shift = 0; shift < 64 && !source.empty(); shift += 7) {
        const auto byte = static_cast<unsigned char>(source.front());
        source.remove_prefix(1);
        if (shift == 63 && byte > 1)
            invalid_model();
        value |= static_cast<std::uint64_t>(byte & 0x7F) << shift;
        if (byte < 128)
            return value;
    }
    invalid_model();
}

struct Field {
    std::uint64_t number;
    std::uint64_t wire_type;
    std::uint64_t integer{0};
    std::string_view bytes{};
};

Field read_field(std::string_view& source) {
    const auto key = read_varint(source);
    Field field{key >> 3, key & 7};
    if (field.number == 0)
        invalid_model();
    if (field.wire_type == 0) {
        field.integer = read_varint(source);
        return field;
    }
    std::uint64_t size = 0;
    switch (field.wire_type) {
    case 1:
        size = 8;
        break;
    case 2:
        size = read_varint(source);
        break;
    case 5:
        size = 4;
        break;
    default:
        invalid_model();
    }
    if (size > source.size())
        invalid_model();
    field.bytes = source.substr(0, size);
    source.remove_prefix(size);
    return field;
}

float piece_score(std::string_view bytes) {
    if (bytes.size() != 4)
        invalid_model();
    std::uint32_t bits = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bits |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << (8 * i);
    float score;
    static_assert(sizeof(score) == sizeof(bits));
    std::memcpy(&score, &bits, sizeof(score));
    if (!std::isfinite(score))
        invalid_model();
    return score;
}

bool valid_trainer(std::string_view source) {
    std::uint64_t model_type = 1;
    bool byte_fallback = false;
    while (!source.empty()) {
        const auto field = read_field(source);
        if (field.number == 3 && field.wire_type == 0)
            model_type = field.integer;
        if (field.number == 35 && field.wire_type == 0)
            byte_fallback = field.integer == 1;
    }
    return model_type == 2 && byte_fallback;
}

bool identity_normalizer(std::string_view source) {
    std::string_view name;
    std::array<bool, 3> identity_flags{};
    while (!source.empty()) {
        const auto field = read_field(source);
        if (field.number == 1 && field.wire_type == 2)
            name = field.bytes;
        if (field.number == 2 && !field.bytes.empty())
            return false;
        if (field.number >= 3 && field.number <= 5 && field.wire_type == 0)
            identity_flags[field.number - 3] = field.integer == 0;
    }
    return name == "identity" && std::all_of(identity_flags.begin(), identity_flags.end(),
                                             [](bool flag) { return flag; });
}
} // namespace

Tokenizer::Tokenizer(std::string_view model) {
    if (model.size() > 4 * 1024 * 1024)
        invalid_model();
    // Two adjacent fake image markers can become one special token in the
    // processor's single collapse pass. Other preprocessing only expands text.
    for (const auto& special : specials)
        max_source_bytes_per_token_ = std::max(max_source_bytes_per_token_, special.first.size());
    max_source_bytes_per_token_ =
        std::max(max_source_bytes_per_token_, 2 * kFakeImageMarker.size());
    pieces_.reserve(kBaseVocabulary);
    normal_ids_.reserve(kBaseVocabulary);
    byte_ids_.fill(-1);
    bool bpe = false;
    bool identity = false;
    while (!model.empty()) {
        const auto record = read_field(model);
        if (record.wire_type != 2)
            continue;
        if (record.number == 2)
            bpe = valid_trainer(record.bytes);
        if (record.number == 3)
            identity = identity_normalizer(record.bytes);
        if (record.number != 1)
            continue;

        Piece piece;
        auto fields = record.bytes;
        std::uint64_t type = 1;
        while (!fields.empty()) {
            const auto field = read_field(fields);
            if (field.number == 1 && field.wire_type == 2)
                piece.text = field.bytes;
            if (field.number == 2 && field.wire_type == 5)
                piece.score = piece_score(field.bytes);
            if (field.number == 3 && field.wire_type == 0)
                type = field.integer;
        }
        const auto id = static_cast<std::int32_t>(pieces_.size());
        if (id >= kBaseVocabulary || piece.text.empty())
            invalid_model();
        if (id < 3) {
            if (piece.text != specials[id].first || type != (id == 0 ? 2 : 3))
                invalid_model();
        } else if (type == 6) {
            if (piece.text.size() != 6 || piece.text.compare(0, 3, "<0x") != 0 ||
                piece.text.back() != '>')
                invalid_model();
            const auto* first = piece.text.data() + 3;
            const auto parsed = std::from_chars(first, first + 2, piece.byte, 16);
            if (parsed.ec != std::errc{} || parsed.ptr != first + 2 || piece.byte < 0 ||
                piece.byte >= 256 || byte_ids_[piece.byte] >= 0)
                invalid_model();
            byte_ids_[piece.byte] = id;
        } else if (type != 1) {
            invalid_model();
        }
        if (type == 1)
            max_source_bytes_per_token_ = std::max(max_source_bytes_per_token_, piece.text.size());
        pieces_.push_back(std::move(piece));
        if (type == 1 && !normal_ids_.emplace(pieces_.back().text, id).second)
            invalid_model();
    }
    if (!bpe || !identity || pieces_.size() != kBaseVocabulary ||
        std::any_of(byte_ids_.begin(), byte_ids_.end(), [](auto id) { return id < 0; }))
        invalid_model();
}

void Tokenizer::validate_prompt_size(std::size_t bytes, std::uint32_t capacity) const {
    const auto profile_limit = static_cast<std::uint64_t>(capacity) * max_source_bytes_per_token_;
    if (bytes > profile_limit || bytes > kMaximumPromptBytes)
        throw std::invalid_argument("idefics2 raw prompt cannot fit the bundle sequence capacity");
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<std::int32_t>& ids) const {
    struct Symbol {
        std::size_t first;
        std::size_t length;
        std::int32_t prev;
        std::int32_t next;
    };
    std::vector<Symbol> symbols;
    symbols.reserve(text.size());
    const auto text_size = static_cast<std::int32_t>(text.size());
    for (std::int32_t offset = 0; offset < text_size;) {
        const auto begin = offset;
        UChar32 cp;
        U8_NEXT(text.data(), offset, text_size, cp);
        const auto index = static_cast<std::int32_t>(symbols.size());
        symbols.push_back({static_cast<std::size_t>(begin),
                           static_cast<std::size_t>(offset - begin), index - 1,
                           offset < text_size ? index + 1 : -1});
    }
    if (symbols.empty())
        return;

    struct Merge {
        float score;
        std::int32_t left;
        std::int32_t right;
        std::size_t length;
        bool operator<(const Merge& other) const {
            return score == other.score ? left > other.left : score < other.score;
        }
    };
    std::priority_queue<Merge> queue;
    const auto enqueue = [&](std::int32_t i) {
        if (i < 0 || symbols[i].next < 0)
            return;
        const auto j = symbols[i].next;
        const auto length = symbols[i].length + symbols[j].length;
        const auto found = normal_ids_.find(text.substr(symbols[i].first, length));
        if (found != normal_ids_.end())
            queue.push({pieces_[found->second].score, i, j, length});
    };
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i)
        enqueue(static_cast<std::int32_t>(i));
    while (!queue.empty()) {
        const auto item = queue.top();
        queue.pop();
        auto& left = symbols[item.left];
        auto& right = symbols[item.right];
        if (left.length == 0 || right.length == 0 || left.next != item.right ||
            left.length + right.length != item.length)
            continue;
        left.length = item.length;
        left.next = right.next;
        right.length = 0;
        if (left.next >= 0)
            symbols[left.next].prev = item.left;
        enqueue(left.prev);
        enqueue(item.left);
    }
    for (std::int32_t i = 0; i >= 0; i = symbols[i].next) {
        const auto piece = text.substr(symbols[i].first, symbols[i].length);
        const auto found = normal_ids_.find(piece);
        if (found != normal_ids_.end()) {
            ids.push_back(found->second);
        } else {
            for (unsigned char byte : piece)
                ids.push_back(byte_ids_[byte]);
        }
    }
}

std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& prompt) const {
    if (prompt.size() > kMaximumPromptBytes)
        throw std::invalid_argument("idefics2 prompt exceeds the tokenizer coordinate range");
    if (prompt.find("<image>") != std::string::npos)
        throw std::invalid_argument("idefics2 inserts the single image prefix automatically");
    std::vector<std::int32_t> ids{1};
    const std::string fake{kFakeImageMarker};
    std::string image = fake;
    for (int i = 0; i < 64; ++i)
        image += "<image>";
    image += fake;
    std::string text;
    for (int i = 0; i < 5; ++i)
        text += image;
    text += prompt;
    // Match the processor's one-pass collapse of adjacent fake markers.
    const auto doubled = fake + fake;
    std::size_t search = 0;
    while ((search = text.find(doubled, search)) != std::string::npos) {
        text.replace(search, doubled.size(), fake);
        search += fake.size();
    }
    search = 0;
    while ((search = text.find(fake, search)) != std::string::npos) {
        search += fake.size();
        if (search == text.size() || text[search] == '<')
            continue;
        int32_t offset = static_cast<int32_t>(search);
        UChar32 cp;
        U8_NEXT(text.data(), offset, static_cast<int32_t>(text.size()), cp);
        if (!u_isUWhiteSpace(cp) && !(cp >= 0x1c && cp <= 0x1f)) {
            text.insert(search, " ");
            ++search;
        }
    }
    auto ordinary = [&](std::string_view chunk) {
        std::string escaped;
        escaped.reserve(chunk.size());
        for (const auto c : chunk)
            if (c == ' ')
                escaped += "▁";
            else
                escaped.push_back(c);
        encode_ordinary(escaped, ids);
    };
    std::size_t offset = 0;
    while (offset < text.size()) {
        const std::pair<std::string_view, std::int32_t>* selected = nullptr;
        std::size_t first = std::string::npos;
        for (const auto& special : specials) {
            const auto found = text.find(special.first, offset);
            if (found < first) {
                first = found;
                selected = &special;
            }
        }
        if (!selected) {
            ordinary(std::string_view(text).substr(offset));
            break;
        }
        ordinary(std::string_view(text).substr(offset, first - offset));
        ids.push_back(selected->second);
        offset = first + selected->first.size();
    }
    return ids;
}
std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string text;
    std::string bytes;
    auto flush_bytes = [&]() {
        const auto length = static_cast<std::int32_t>(bytes.size());
        std::int32_t offset = 0;
        while (offset < length) {
            UChar32 cp;
            U8_NEXT(bytes.data(), offset, length, cp);
            if (cp < 0) {
                for (std::size_t i = 0; i < bytes.size(); ++i)
                    text += "\xef\xbf\xbd";
                bytes.clear();
                return;
            }
        }
        text += bytes;
        bytes.clear();
    };
    constexpr std::string_view metaspace = "▁";
    for (const auto id : ids) {
        if (id < 0 || id >= kVocabulary)
            throw std::invalid_argument("idefics2 token outside vocabulary");
        if (id <= 2 || id >= kBaseVocabulary)
            continue;
        const auto& entry = pieces_[id];
        auto piece = std::string_view(entry.text);
        if (entry.byte >= 0) {
            bytes.push_back(static_cast<char>(entry.byte));
            continue;
        }
        flush_bytes();
        for (std::size_t position = piece.find(metaspace); position != std::string_view::npos;
             position = piece.find(metaspace)) {
            text += piece.substr(0, position);
            text.push_back(' ');
            piece.remove_prefix(position + metaspace.size());
        }
        text += piece;
    }
    flush_bytes();
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}
} // namespace trtmc::idefics2

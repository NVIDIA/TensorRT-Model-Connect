/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hunyuan_video/runtime/clip.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
namespace trtmc::hunyuan_video {
namespace {
std::uint64_t pair_key(std::int32_t a, std::int32_t b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint32_t>(b);
}
void ascii(const std::string& text) {
    if (text.size() > 16384)
        throw std::invalid_argument("hunyuan_video prompt exceeds its text profile");
    for (const unsigned char ch : text)
        if (!((ch >= 32 && ch <= 126) || ch == '\n' || ch == '\r' || ch == '\t'))
            throw std::invalid_argument(
                "hunyuan_video requires printable ASCII prompts and standard whitespace");
}
} // namespace
ClipTokenizer::ClipTokenizer(const nlohmann::json& description, const nlohmann::json& entities) {
    vocab_ = description.at("vocab").get<decltype(vocab_)>();
    entities_ = entities.get<decltype(entities_)>();
    if (vocab_.at("<|startoftext|>") != 49406 || vocab_.at("<|endoftext|>") != 49407)
        throw std::invalid_argument("hunyuan_video invalid CLIP vocabulary");
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int code = direct ? byte : 256 + extra++;
        icu::UnicodeString(static_cast<UChar32>(code)).toUTF8String(symbols_[byte]);
    }
    int rank = 0;
    for (const auto& pair : description.at("merges")) {
        const auto a = pair.at(0).get<std::string>(), b = pair.at(1).get<std::string>();
        merges_.emplace(pair_key(vocab_.at(a), vocab_.at(b)),
                        std::make_pair(rank++, vocab_.at(a + b)));
    }
    UErrorCode status = U_ZERO_ERROR;
    pattern_.reset(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(
            R"(<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+)"),
        0, status));
    if (U_FAILURE(status) || !pattern_)
        throw std::invalid_argument("hunyuan_video invalid CLIP regex");
}
std::string ClipTokenizer::unescape(const std::string& input) const {
    std::string out;
    for (std::size_t i = 0; i < input.size();) {
        if (input[i] != '&') {
            out.push_back(input[i++]);
            continue;
        }
        std::size_t cursor = i + 1;
        if (cursor < input.size() && input[cursor] == '#')
            ++cursor;
        const auto start = cursor;
        while (cursor < input.size() && cursor - start < 24 &&
               ((input[cursor] >= '0' && input[cursor] <= '9') ||
                (input[cursor] >= 'A' && input[cursor] <= 'Z') ||
                (input[cursor] >= 'a' && input[cursor] <= 'z')))
            ++cursor;
        if (cursor == start || cursor >= input.size() || input[cursor] != ';') {
            out.push_back(input[i++]);
            continue;
        }
        const auto name = input.substr(i + 1, cursor - i);
        const auto it = entities_.find(name);
        if (it != entities_.end()) {
            ascii(it->second);
            out += it->second;
            i = cursor + 1;
            continue;
        }
        if (input[i + 1] == '#') {
            std::size_t at = i + 2;
            int base = 10;
            if (input[at] == 'x' || input[at] == 'X') {
                base = 16;
                ++at;
            }
            const auto digits = at;
            std::uint32_t value = 0;
            bool valid = true;
            for (; at < cursor; ++at) {
                const char ch = input[at];
                const int digit = ch >= '0' && ch <= '9'                 ? ch - '0'
                                  : base == 16 && ch >= 'a' && ch <= 'f' ? ch - 'a' + 10
                                  : base == 16 && ch >= 'A' && ch <= 'F' ? ch - 'A' + 10
                                                                         : -1;
                if (digit < 0) {
                    valid = false;
                    break;
                }
                if (value > 0x10ffffU / base)
                    throw std::invalid_argument("hunyuan_video unsupported numeric entity");
                value = value * base + digit;
            }
            // ftfy leaves numeric references unchanged when they decode to a semicolon.
            if (valid && at > digits && value != ';') {
                if (value > 127 ||
                    !((value >= 32 && value <= 126) || value == 9 || value == 10 || value == 13))
                    throw std::invalid_argument(
                        "hunyuan_video encoded characters exceed the ASCII profile");
                out.push_back(static_cast<char>(value));
                i = cursor + 1;
                continue;
            }
        }
        out.append(input, i, cursor - i + 1);
        i = cursor + 1;
    }
    return out;
}
std::string ClipTokenizer::clean(const std::string& text) const {
    ascii(text);
    std::string fixed;
    std::size_t offset = 0;
    bool unescape_enabled = true;
    while (offset < text.size()) {
        const auto end = text.find('\n', offset);
        auto segment = text.substr(offset, end == std::string::npos ? end : end - offset + 1);
        if (segment.find('<') != std::string::npos)
            unescape_enabled = false;
        if (unescape_enabled)
            for (;;) {
                auto next = unescape(segment);
                if (next == segment)
                    break;
                segment = std::move(next);
            }
        fixed += segment;
        if (end == std::string::npos)
            break;
        offset = end + 1;
    }
    std::string result;
    bool space = false;
    for (unsigned char ch : fixed) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') {
            space = !result.empty();
            continue;
        }
        if (space)
            result.push_back(' ');
        space = false;
        result.push_back(ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a')
                                                : static_cast<char>(ch));
    }
    return result;
}
std::vector<std::int32_t> ClipTokenizer::encode(const std::string& text) const {
    ascii(text);
    std::vector<std::int32_t> result{49406};
    auto ordinary = [&](const std::string& chunk) {
        const auto input = icu::UnicodeString::fromUTF8(clean(chunk));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(input, status));
        if (U_FAILURE(status))
            throw std::runtime_error("hunyuan_video CLIP matching failed");
        while (matcher->find(status)) {
            std::string raw;
            matcher->group(status).toUTF8String(raw);
            if (raw == "<|startoftext|>" || raw == "<|endoftext|>") {
                result.push_back(vocab_.at(raw));
                continue;
            }
            std::vector<std::string> pieces;
            for (const unsigned char byte : raw)
                pieces.push_back(symbols_[byte]);
            pieces.back() += "</w>";
            std::vector<std::int32_t> ids;
            for (const auto& p : pieces)
                ids.push_back(vocab_.at(p));
            for (;;) {
                int rank = std::numeric_limits<int>::max();
                std::size_t at = ids.size();
                std::int32_t replacement = 0;
                for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                    const auto it = merges_.find(pair_key(ids[i], ids[i + 1]));
                    if (it != merges_.end() && it->second.first < rank) {
                        rank = it->second.first;
                        at = i;
                        replacement = it->second.second;
                    }
                }
                if (at == ids.size())
                    break;
                ids[at] = replacement;
                ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(at + 1));
            }
            result.insert(result.end(), ids.begin(), ids.end());
        }
        if (U_FAILURE(status))
            throw std::runtime_error("hunyuan_video CLIP matching failed");
    };
    std::size_t offset = 0;
    while (offset < text.size()) {
        const auto a = text.find("<|startoftext|>", offset), b = text.find("<|endoftext|>", offset);
        const auto first = std::min(a, b);
        if (first == std::string::npos) {
            ordinary(text.substr(offset));
            break;
        }
        ordinary(text.substr(offset, first - offset));
        const auto token =
            first == a ? std::string("<|startoftext|>") : std::string("<|endoftext|>");
        result.push_back(vocab_.at(token));
        offset = first + token.size();
    }
    result.push_back(49407);
    return result;
}
std::string llama_prompt(const std::string& prompt) {
    ascii(prompt);
    return "<|start_header_id|>system<|end_header_id|>\n\nDescribe the video by detailing the "
           "following aspects: "
           "1. The main content and theme of the video."
           "2. The color, shape, size, texture, quantity, text, and spatial relationships of the "
           "objects."
           "3. Actions, events, behaviors temporal relationships, physical movement changes of the "
           "objects."
           "4. background environment, light, style and atmosphere."
           "5. camera angles, movements, and transitions used in the video:<|eot_id|>"
           "<|start_header_id|>user<|end_header_id|>\n\n" +
           prompt + "<|eot_id|>";
}
} // namespace trtmc::hunyuan_video

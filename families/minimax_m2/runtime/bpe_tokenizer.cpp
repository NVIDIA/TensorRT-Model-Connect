/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m2/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <climits>
#include <functional>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/stringpiece.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc {
namespace {
// Canonically equivalent strings have the same NFD code-point count. A
// canonical decomposition has at most four code points, and each source
// code point takes at most four UTF-8 bytes.
constexpr std::size_t kRawBytesPerNormalizedByte = 16;

[[noreturn]] void prefix_too_long() {
    throw std::invalid_argument("minimax_m2 prefix and requested output must fit bundle capacity");
}

std::string utf8(UChar32 point) {
    char buffer[4];
    int32_t size = 0;
    U8_APPEND_UNSAFE(buffer, size, point);
    return {buffer, static_cast<std::size_t>(size)};
}
class Tokenizer final : public ITokenizer {
  public:
    explicit Tokenizer(const nlohmann::json& config) {
        if (config.at("normalizer").at("type") != "NFC" || config.at("model").at("type") != "BPE")
            throw std::runtime_error(
                "minimax_m2 requires its checkpoint NFC byte-level BPE tokenizer");
        std::array<bool, 256> direct{};
        for (int i = 33; i <= 126; ++i)
            direct[i] = true;
        for (int i = 161; i <= 172; ++i)
            direct[i] = true;
        for (int i = 174; i <= 255; ++i)
            direct[i] = true;
        int extra = 256;
        for (int i = 0; i < 256; ++i) {
            const auto point = direct[i] ? i : extra++;
            bytes_[i] = utf8(point);
            inverse_[point] = i;
        }
        for (const auto& item : config.at("model").at("vocab").items()) {
            const int id = item.value();
            vocabulary_[item.key()] = id;
            pieces_[id] = item.key();
            // The ByteLevel alphabet maps each source byte to one code point.
            const auto byte_count = std::count_if(item.key().begin(), item.key().end(),
                                                  [](unsigned char c) { return !U8_IS_TRAIL(c); });
            max_piece_bytes_ = std::max(max_piece_bytes_, static_cast<std::size_t>(byte_count));
        }
        int rank = 0;
        for (const auto& merge : config.at("model").at("merges")) {
            std::string left, right;
            if (merge.is_array()) {
                left = merge.at(0);
                right = merge.at(1);
            } else {
                const auto text = merge.get<std::string>();
                const auto at = text.find(' ');
                if (at == std::string::npos)
                    throw std::runtime_error("invalid MiniMax BPE merge");
                left = text.substr(0, at);
                right = text.substr(at + 1);
            }
            ranks_[left + std::string(1, '\0') + right] = rank++;
        }
        for (const auto& token : config.at("added_tokens")) {
            if (token.at("single_word").get<bool>() || token.at("lstrip").get<bool>() ||
                token.at("rstrip").get<bool>() || token.at("normalized").get<bool>())
                throw std::runtime_error("unsupported MiniMax added-token matching contract");
            const auto text = token.at("content").get<std::string>();
            if (text.empty())
                throw std::runtime_error("empty MiniMax added-token content");
            const int id = token.at("id");
            max_piece_bytes_ = std::max(max_piece_bytes_, text.size());
            added_.emplace_back(text, id);
            pieces_[id] = text;
            vocabulary_[text] = id;
            if (token.at("special").get<bool>())
                special_.insert(id);
        }
        const auto& pre = config.at("pre_tokenizer").at("pretokenizers");
        if (pre.size() != 2 || pre.at(0).at("type") != "Split" ||
            pre.at(0).at("behavior") != "Removed" || !pre.at(0).at("invert").get<bool>() ||
            pre.at(1).at("type") != "ByteLevel" || pre.at(1).at("add_prefix_space").get<bool>() ||
            pre.at(1).at("use_regex").get<bool>())
            throw std::runtime_error("unsupported MiniMax pre-tokenizer contract");
        std::string pattern = pre.at(0).at("pattern").at("Regex");
        // The published converter serializes this O200K pattern with doubled
        // escapes. tokenizers treats these as the underlying regex escapes.
        if (pattern.find("\\\\p") != std::string::npos) {
            std::string decoded;
            for (std::size_t i = 0; i < pattern.size(); ++i) {
                if (pattern[i] == '\\' && i + 1 < pattern.size() && pattern[i + 1] == '\\')
                    ++i;
                decoded.push_back(pattern[i]);
            }
            pattern = std::move(decoded);
        }
        UErrorCode status = U_ZERO_ERROR;
        pattern_.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
        if (U_FAILURE(status) || !pattern_)
            throw std::runtime_error("invalid MiniMax tokenizer regex");
    }
    std::vector<int32_t> encode(std::string_view text, std::size_t max_tokens) const override {
        if (text.size() > INT_MAX)
            throw std::invalid_argument("MiniMax tokenizer input is too large");
        if (!text.empty() &&
            (text.size() - 1) / kRawBytesPerNormalizedByte / max_piece_bytes_ >= max_tokens)
            prefix_too_long();
        std::vector<int32_t> result;
        std::size_t position = 0;
        while (position < text.size()) {
            if (result.size() == max_tokens)
                prefix_too_long();
            std::size_t found = std::string_view::npos;
            const std::pair<std::string, int>* token = nullptr;
            for (const auto& item : added_) {
                auto at = text.find(item.first, position);
                if (at != std::string_view::npos &&
                    (at < found ||
                     (at == found && token && item.first.size() > token->first.size()))) {
                    found = at;
                    token = &item;
                }
            }
            const auto end = found == std::string_view::npos ? text.size() : found;
            if (end > position)
                encode_plain(text.substr(position, end - position), result, max_tokens);
            if (!token)
                break;
            if (result.size() == max_tokens)
                prefix_too_long();
            result.push_back(token->second);
            position = found + token->first.size();
        }
        return result;
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string result;
        for (auto id : ids) {
            if (special_.count(id))
                continue;
            const auto& piece = pieces_.at(id);
            const auto* data = reinterpret_cast<const uint8_t*>(piece.data());
            int32_t at = 0;
            std::string decoded_piece;
            bool byte_level = true;
            while (at < static_cast<int32_t>(piece.size())) {
                UChar32 point;
                U8_NEXT(data, at, static_cast<int32_t>(piece.size()), point);
                const auto found = inverse_.find(point);
                if (found == inverse_.end()) {
                    byte_level = false;
                    break;
                }
                decoded_piece.push_back(static_cast<char>(found->second));
            }
            result += byte_level ? decoded_piece : piece;
        }
        // Byte-level tokens can end partway through a UTF-8 character. Match
        // the checkpoint decoder's replacement of malformed byte sequences.
        std::string decoded;
        icu::UnicodeString::fromUTF8(result).toUTF8String(decoded);
        return decoded;
    }
    int32_t id_for_token(std::string_view token) const override {
        auto it = vocabulary_.find(std::string(token));
        return it == vocabulary_.end() ? -1 : it->second;
    }
    std::string token_for_id(int32_t id) const override { return pieces_.at(id); }

  private:
    void encode_piece(std::string_view bytes, std::vector<int32_t>& result,
                      std::size_t max_tokens) const {
        struct Symbol {
            std::string text;
            std::size_t previous;
            std::size_t next;
        };
        const auto end = bytes.size();
        std::vector<Symbol> symbols;
        symbols.reserve(end);
        for (std::size_t i = 0; i < end; ++i)
            symbols.push_back(
                {bytes_[static_cast<unsigned char>(bytes[i])], i ? i - 1 : end, i + 1});

        // Rank first, then the leftmost occurrence, as in the checkpoint BPE.
        using Candidate = std::pair<int, std::size_t>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
        const auto rank = [&](std::size_t left) {
            const auto& symbol = symbols[left];
            return ranks_.find(symbol.text + '\0' + symbols[symbol.next].text);
        };
        const auto consider = [&](std::size_t left) {
            if (left != end && symbols[left].next != end) {
                const auto it = rank(left);
                if (it != ranks_.end())
                    queue.emplace(it->second, left);
            }
        };
        for (std::size_t i = 0; i < end; ++i)
            consider(i);
        while (!queue.empty()) {
            const auto [expected_rank, left] = queue.top();
            queue.pop();
            auto& symbol = symbols[left];
            if (symbol.text.empty() || symbol.next == end)
                continue;
            const auto it = rank(left);
            if (it == ranks_.end() || it->second != expected_rank)
                continue;
            auto& right = symbols[symbol.next];
            symbol.text += right.text;
            right.text.clear();
            symbol.next = right.next;
            if (symbol.next != end)
                symbols[symbol.next].previous = left;
            consider(symbol.previous);
            consider(left);
        }
        for (const auto& symbol : symbols) {
            if (symbol.text.empty())
                continue;
            if (result.size() == max_tokens)
                prefix_too_long();
            result.push_back(vocabulary_.at(symbol.text));
        }
    }

    void encode_plain(std::string_view text, std::vector<int32_t>& result,
                      std::size_t max_tokens) const {
        UErrorCode status = U_ZERO_ERROR;
        const auto* nfc = icu::Normalizer2::getNFCInstance(status);
        if (U_FAILURE(status) || !nfc)
            throw std::runtime_error("MiniMax tokenizer initialization failed");
        icu::UnicodeString normalized;
        nfc->normalize(icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), text.size())),
                       normalized, status);
        if (U_FAILURE(status))
            throw std::runtime_error("MiniMax tokenizer normalization failed");
        std::string normalized_bytes;
        normalized.toUTF8String(normalized_bytes);
        if (!normalized_bytes.empty() &&
            (normalized_bytes.size() - 1) / max_piece_bytes_ >= max_tokens - result.size())
            prefix_too_long();
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(normalized, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("MiniMax tokenizer normalization failed");
        int32_t consumed = 0;
        while (matcher->find(status)) {
            const auto start = matcher->start(status), end = matcher->end(status);
            if (start != consumed)
                throw std::runtime_error("MiniMax tokenizer regex did not cover input");
            consumed = end;
            std::string bytes;
            normalized.tempSubStringBetween(start, end).toUTF8String(bytes);
            encode_piece(bytes, result, max_tokens);
        }
        if (U_FAILURE(status) || consumed != normalized.length())
            throw std::runtime_error("MiniMax tokenizer regex failed");
    }
    std::array<std::string, 256> bytes_;
    std::unordered_map<UChar32, int> inverse_;
    std::unordered_map<std::string, int> vocabulary_, ranks_;
    std::unordered_map<int, std::string> pieces_;
    std::unordered_set<int> special_;
    std::vector<std::pair<std::string, int>> added_;
    std::unique_ptr<icu::RegexPattern> pattern_;
    std::size_t max_piece_bytes_ = 1;
};
} // namespace
std::unique_ptr<ITokenizer> CreateBpeTokenizer(const char* data, std::size_t size,
                                               bool add_special_tokens) {
    if (add_special_tokens)
        throw std::invalid_argument(
            "MiniMax initial path uses raw continuation without an implicit prompt");
    return std::make_unique<Tokenizer>(nlohmann::json::parse(data, data + size));
}
} // namespace trtmc

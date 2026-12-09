/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mgp_str/runtime/decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace trtmc::mgp_str {
namespace {

constexpr std::string_view kReplacement = "\xEF\xBF\xBD";
constexpr std::size_t kBpeVocabSize = 50257;
constexpr std::int32_t kCharEosId = 1;
constexpr std::string_view kCharEosStr = "[s]";
constexpr std::int32_t kBpeEosId = 2;
constexpr std::string_view kBpeEosStr = "#";
constexpr std::size_t kBpeEotId = 50256;
constexpr std::string_view kBpeEotStr = "<|endoftext|>";
constexpr std::size_t kWpVocabSize = 30522;
constexpr std::int32_t kWpEosId = 102;
constexpr std::string_view kWpEosStr = "[SEP]";

std::array<std::int16_t, 324> gpt2_byte_of_code_point() {
    std::array<std::int16_t, 324> table{};
    table.fill(-1);
    int next = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                               (byte >= 174 && byte <= 255);
        table[static_cast<std::size_t>(printable ? byte : next++)] =
            static_cast<std::int16_t>(byte);
    }
    return table;
}

std::optional<std::vector<std::uint32_t>> decode_utf8_points(std::string_view text) {
    std::vector<std::uint32_t> points;
    for (std::size_t index = 0; index < text.size();) {
        const auto lead = static_cast<unsigned char>(text[index]);
        std::size_t length = lead < 0x80           ? 1
                             : (lead >> 5) == 0x6  ? 2
                             : (lead >> 4) == 0xE  ? 3
                             : (lead >> 3) == 0x1E ? 4
                                                   : 0;
        if (length == 0 || index + length > text.size())
            return std::nullopt;
        std::uint32_t point = length == 1 ? lead : lead & (0x7F >> length);
        for (std::size_t k = 1; k < length; ++k) {
            const auto next = static_cast<unsigned char>(text[index + k]);
            if ((next & 0xC0) != 0x80)
                return std::nullopt;
            point = (point << 6) | (next & 0x3F);
        }
        points.push_back(point);
        index += length;
    }
    return points;
}

std::optional<std::string> bpe_token_to_bytes(std::string_view token) {
    static const auto table = gpt2_byte_of_code_point();
    const auto points = decode_utf8_points(token);
    if (!points)
        return std::nullopt;
    std::string bytes;
    bytes.reserve(points->size());
    for (const auto point : *points) {
        if (point >= table.size() || table[point] < 0)
            return std::nullopt;
        bytes.push_back(static_cast<char>(table[point]));
    }
    return bytes;
}

std::string strip_ascii_spaces(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        if (ch != ' ')
            out.push_back(ch);
    }
    return out;
}

// Reproduces Python's `s[:-1]` on a valid UTF-8 string when `s.find(eos_str)` returns -1.
std::string drop_last_utf8_code_point(std::string_view text) {
    if (text.empty())
        return {};
    std::size_t end = text.size() - 1;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80)
        --end;
    return std::string(text.substr(0, end));
}

struct HeadCandidate {
    std::string text;
    float score{0.0F};
};

template <typename DecodeFn>
HeadCandidate decode_one_head(const float* logits, std::int32_t max_token_length,
                              std::size_t vocab_size, std::int32_t eos_id, std::string_view eos_str,
                              DecodeFn&& decode_ids) {
    if (logits == nullptr || max_token_length < 2 || vocab_size == 0)
        throw std::invalid_argument("mgp_str decode_one_head received invalid shape or pointer");

    // Validate all rows, including row 0, so non-finite engine outputs never go unnoticed.
    for (std::size_t v = 0; v < vocab_size; ++v) {
        if (!std::isfinite(logits[v]))
            throw std::runtime_error("mgp_str engine produced a non-finite logit at step 0");
    }

    const auto steps = static_cast<std::size_t>(max_token_length - 1);
    std::vector<std::int32_t> pred_ids(steps);
    std::vector<float> max_probs(steps);

    for (std::size_t step = 0; step < steps; ++step) {
        const float* row = logits + (step + 1) * vocab_size;
        std::size_t best = 0;
        for (std::size_t v = 0; v < vocab_size; ++v) {
            if (!std::isfinite(row[v]))
                throw std::runtime_error("mgp_str engine produced a non-finite logit");
            if (row[v] > row[best])
                best = v;
        }
        const float max_logit = row[best];
        double sum_exp = 0.0;
        for (std::size_t v = 0; v < vocab_size; ++v)
            sum_exp += static_cast<double>(std::exp(row[v] - max_logit));
        pred_ids[step] = static_cast<std::int32_t>(best);
        max_probs[step] = static_cast<float>(1.0 / sum_exp);
    }

    const std::string full_str = decode_ids(pred_ids);
    const std::size_t eos_char_pos = full_str.find(eos_str);
    std::string clipped = eos_char_pos != std::string::npos ? full_str.substr(0, eos_char_pos)
                                                            : drop_last_utf8_code_point(full_str);

    float confidence = 0.0F;
    const auto it = std::find(pred_ids.begin(), pred_ids.end(), eos_id);
    if (it != pred_ids.end()) {
        const auto eos_idx = static_cast<std::size_t>(it - pred_ids.begin());
        float prod = 1.0F;
        for (std::size_t k = 0; k <= eos_idx; ++k)
            prod *= max_probs[k];
        confidence = prod;
    }
    return {std::move(clipped), confidence};
}

} // namespace

std::string utf8_replace_invalid(std::string_view bytes) {
    std::string output;
    output.reserve(bytes.size());
    std::size_t index = 0;
    while (index < bytes.size()) {
        const auto lead = static_cast<unsigned char>(bytes[index]);
        if (lead < 0x80) {
            output.push_back(static_cast<char>(lead));
            ++index;
            continue;
        }
        std::size_t length = 0;
        unsigned char low = 0x80, high = 0xBF;
        if (lead >= 0xC2 && lead <= 0xDF) {
            length = 2;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            length = 3;
            low = lead == 0xE0 ? 0xA0 : 0x80;
            high = lead == 0xED ? 0x9F : 0xBF;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            length = 4;
            low = lead == 0xF0 ? 0x90 : 0x80;
            high = lead == 0xF4 ? 0x8F : 0xBF;
        }
        std::size_t valid = length == 0 ? 0 : 1;
        while (valid > 0 && valid < length && index + valid < bytes.size()) {
            const auto next = static_cast<unsigned char>(bytes[index + valid]);
            const auto lower = valid == 1 ? low : static_cast<unsigned char>(0x80);
            const auto upper = valid == 1 ? high : static_cast<unsigned char>(0xBF);
            if (next < lower || next > upper)
                break;
            ++valid;
        }
        if (length != 0 && valid == length) {
            output.append(bytes.substr(index, length));
            index += length;
        } else {
            output.append(kReplacement);
            index += std::max<std::size_t>(valid, 1);
        }
    }
    return output;
}

MultiGranularityDecoder::MultiGranularityDecoder(std::vector<std::string> char_tokens,
                                                 std::vector<std::string> bpe_tokens,
                                                 std::vector<std::string> wp_tokens) {
    constexpr std::size_t kMaxTokenBytes = 4096;
    if (char_tokens.size() < 2 || char_tokens[static_cast<std::size_t>(kCharEosId)] != kCharEosStr)
        throw std::invalid_argument("mgp_str character vocabulary is invalid");
    std::unordered_set<std::string> seen_char;
    seen_char.reserve(char_tokens.size());
    for (auto& token : char_tokens) {
        if (token.empty() || token.size() > kMaxTokenBytes || !seen_char.insert(token).second)
            throw std::invalid_argument(
                "mgp_str character vocabulary contains an empty, oversized, or duplicate token");
        token = strip_ascii_spaces(token);
    }
    char_tokens_ = std::move(char_tokens);

    if (bpe_tokens.size() != kBpeVocabSize ||
        bpe_tokens[static_cast<std::size_t>(kBpeEosId)] != kBpeEosStr ||
        bpe_tokens[kBpeEotId] != kBpeEotStr)
        throw std::invalid_argument("mgp_str BPE vocabulary does not match GPT-2");
    bpe_bytes_.resize(bpe_tokens.size());
    bpe_literal_.assign(bpe_tokens.size(), false);
    std::unordered_set<std::string> seen_bpe;
    seen_bpe.reserve(bpe_tokens.size());
    std::array<bool, 256> seen_single_byte{};
    seen_single_byte.fill(false);
    // GPT-2 256-entry ByteLevel symbol table (adapted from openai/gpt-2; see
    // families/mgp_str/NOTICE).
    std::array<std::uint8_t, 256> canon_byte_for_id{};
    {
        std::size_t idx = 0;
        auto push_printable = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b)
                canon_byte_for_id[idx++] = static_cast<std::uint8_t>(b);
        };
        push_printable(33, 126);
        push_printable(161, 172);
        push_printable(174, 255);
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            if (!printable)
                canon_byte_for_id[idx++] = static_cast<std::uint8_t>(b);
        }
    }
    for (std::size_t i = 0; i < bpe_tokens.size(); ++i) {
        if (bpe_tokens[i].empty() || bpe_tokens[i].size() > kMaxTokenBytes ||
            !seen_bpe.insert(bpe_tokens[i]).second)
            throw std::invalid_argument(
                "mgp_str BPE vocabulary contains an empty, oversized, or duplicate token");
        if (i == kBpeEotId) {
            bpe_bytes_[i] = bpe_tokens[i];
            bpe_literal_[i] = true;
            continue;
        }
        const auto mapped = bpe_token_to_bytes(bpe_tokens[i]);
        if (!mapped)
            throw std::invalid_argument("mgp_str BPE token outside GPT-2 byte table at id " +
                                        std::to_string(i));
        if (i < 256 && (mapped->size() != 1 ||
                        static_cast<std::uint8_t>((*mapped)[0]) != canon_byte_for_id[i]))
            throw std::invalid_argument(
                "mgp_str BPE vocabulary is missing required byte token in canonical order");
        if (mapped->size() == 1)
            seen_single_byte[static_cast<unsigned char>((*mapped)[0])] = true;
        bpe_bytes_[i] = *mapped;
    }
    for (std::size_t b = 0; b < 256; ++b) {
        if (!seen_single_byte[b])
            throw std::invalid_argument("mgp_str BPE vocabulary is missing required byte token");
    }

    if (wp_tokens.size() != kWpVocabSize || wp_tokens[0] != "[PAD]" || wp_tokens[100] != "[UNK]" ||
        wp_tokens[101] != "[CLS]" || wp_tokens[static_cast<std::size_t>(kWpEosId)] != kWpEosStr ||
        wp_tokens[103] != "[MASK]")
        throw std::invalid_argument("mgp_str WordPiece vocabulary does not match BERT uncased");
    std::unordered_set<std::string> seen_wp;
    seen_wp.reserve(wp_tokens.size());
    for (const auto& token : wp_tokens) {
        if (token.empty() || token.size() > kMaxTokenBytes || !decode_utf8_points(token) ||
            !seen_wp.insert(token).second)
            throw std::invalid_argument(
                "mgp_str WordPiece vocabulary contains an invalid, oversized, or duplicate token");
    }
    wp_tokens_ = std::move(wp_tokens);
}

std::string MultiGranularityDecoder::decode_char_ids(const std::vector<std::int32_t>& ids) const {
    std::string out;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= char_tokens_.size())
            throw std::out_of_range("mgp_str character token id out of range");
        out.append(char_tokens_[static_cast<std::size_t>(id)]);
    }
    return out;
}

std::string MultiGranularityDecoder::decode_bpe_ids(const std::vector<std::int32_t>& ids) const {
    std::string out;
    std::string byte_buffer;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= bpe_bytes_.size())
            throw std::out_of_range("mgp_str BPE token id out of range");
        const auto idx = static_cast<std::size_t>(id);
        if (bpe_literal_[idx]) {
            if (!byte_buffer.empty()) {
                out.append(utf8_replace_invalid(byte_buffer));
                byte_buffer.clear();
            }
            out.append(bpe_bytes_[idx]);
        } else {
            byte_buffer.append(bpe_bytes_[idx]);
        }
    }
    if (!byte_buffer.empty())
        out.append(utf8_replace_invalid(byte_buffer));
    return out;
}

std::string MultiGranularityDecoder::decode_wp_ids(const std::vector<std::int32_t>& ids) const {
    std::string out;
    for (std::size_t pos = 0; pos < ids.size(); ++pos) {
        const auto id = ids[pos];
        if (id < 0 || static_cast<std::size_t>(id) >= wp_tokens_.size())
            throw std::out_of_range("mgp_str WordPiece token id out of range");
        std::string_view token = wp_tokens_[static_cast<std::size_t>(id)];
        if (pos > 0 && token.size() >= 2 && token[0] == '#' && token[1] == '#')
            token.remove_prefix(2);
        for (const char ch : token) {
            if (ch != ' ')
                out.push_back(ch);
        }
    }
    return out;
}

DecodedOutput MultiGranularityDecoder::decode_logits(const float* char_logits,
                                                     const float* bpe_logits,
                                                     const float* wp_logits,
                                                     std::int32_t max_token_length) const {
    const auto char_res = decode_one_head(
        char_logits, max_token_length, char_tokens_.size(), kCharEosId, kCharEosStr,
        [this](const std::vector<std::int32_t>& ids) { return decode_char_ids(ids); });
    const auto bpe_res = decode_one_head(
        bpe_logits, max_token_length, bpe_bytes_.size(), kBpeEosId, kBpeEosStr,
        [this](const std::vector<std::int32_t>& ids) { return decode_bpe_ids(ids); });
    const auto wp_res = decode_one_head(
        wp_logits, max_token_length, wp_tokens_.size(), kWpEosId, kWpEosStr,
        [this](const std::vector<std::int32_t>& ids) { return decode_wp_ids(ids); });

    const std::array<const HeadCandidate*, 3> candidates{&char_res, &bpe_res, &wp_res};
    std::size_t winner = 0;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        if (candidates[i]->score > candidates[winner]->score)
            winner = i;
    }

    return {
        candidates[winner]->text,
        candidates[winner]->score,
        char_res.text,
        bpe_res.text,
        wp_res.text,
    };
}

} // namespace trtmc::mgp_str

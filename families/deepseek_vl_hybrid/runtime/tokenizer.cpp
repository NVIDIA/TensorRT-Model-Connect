/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/runtime/tokenizer.h"

#include "families/deepseek_vl_hybrid/runtime/json.h"

#include <algorithm>
#include <memory>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unordered_map>

namespace trtmc::deepseek_vl_hybrid {
namespace {

std::unordered_map<std::uint32_t, unsigned char> byte_decoder() {
    std::unordered_map<std::uint32_t, unsigned char> result;
    std::uint32_t extra = 256;
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        result.emplace(direct ? byte : extra++, static_cast<unsigned char>(byte));
    }
    return result;
}

bool continuation(unsigned char byte) {
    return (byte & 192) == 128;
}

int valid_prefix(std::string_view bytes, std::size_t position) {
    const auto first = static_cast<unsigned char>(bytes[position]);
    if (first < 128)
        return 1;
    const auto length = first >= 194 && first <= 223   ? 2
                        : first >= 224 && first <= 239 ? 3
                        : first >= 240 && first <= 244 ? 4
                                                       : 0;
    if (!length)
        return -1;
    for (int i = 1; i < length; ++i) {
        if (position + i >= bytes.size())
            return -static_cast<int>(bytes.size() - position);
        const auto byte = static_cast<unsigned char>(bytes[position + i]);
        if (!continuation(byte) || (i == 1 && first == 224 && byte < 160) ||
            (i == 1 && first == 237 && byte >= 160) || (i == 1 && first == 240 && byte < 144) ||
            (i == 1 && first == 244 && byte >= 144))
            return -i;
    }
    return length;
}

std::uint32_t read_codepoint(std::string_view text, std::size_t& position) {
    const auto first = static_cast<unsigned char>(text[position++]);
    if (first < 128)
        return first;
    if (const auto length = valid_prefix(text, position - 1); length < 0)
        throw std::runtime_error("DeepSeek-VL Hybrid tokenizer contains malformed UTF-8");
    const int continuation = first < 224 ? 1 : first < 240 ? 2 : 3;
    std::uint32_t value = first & ((1U << (6 - continuation)) - 1);
    for (int i = 0; i < continuation; ++i) {
        if (position >= text.size() || (static_cast<unsigned char>(text[position]) & 192) != 128)
            throw std::runtime_error("DeepSeek-VL Hybrid tokenizer contains malformed UTF-8");
        value = (value << 6) | (static_cast<unsigned char>(text[position++]) & 63);
    }
    return value;
}

std::string token_bytes(std::string_view text,
                        const std::unordered_map<std::uint32_t, unsigned char>& decoder) {
    std::string result;
    for (std::size_t position = 0; position < text.size();) {
        const auto found = decoder.find(read_codepoint(text, position));
        if (found == decoder.end())
            throw std::runtime_error(
                "DeepSeek-VL Hybrid requires the checkpoint ByteLevel vocabulary");
        result.push_back(static_cast<char>(found->second));
    }
    return result;
}

// Match the ByteLevel decoder's replacement policy for a truncated UTF-8 tail.
std::string replace_invalid_utf8(std::string_view bytes) {
    std::string result;
    for (std::size_t position = 0; position < bytes.size();) {
        const auto length = valid_prefix(bytes, position);
        if (length < 0) {
            result += "\xef\xbf\xbd";
            position += static_cast<std::size_t>(-length);
        } else {
            result.append(bytes.substr(position, static_cast<std::size_t>(length)));
            position += static_cast<std::size_t>(length);
        }
    }
    return result;
}

using Json = nlohmann::json;

constexpr std::string_view kPatterns[] = {
    R"ds([\r\n])ds",
    R"ds(\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+)ds",
    R"ds(\s?[!-/:-~！-／：-～‘-‟　-。]+)ds",
    R"ds(\s+$)ds",
    R"ds([一-龥ࠀ-一가-퟿]+)ds",
};

std::vector<icu::UnicodeString> split_regex(const std::vector<icu::UnicodeString>& parts,
                                            std::string_view expression) {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexPattern> pattern(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(icu::StringPiece(expression.data(), expression.size())), 0,
        status));
    if (U_FAILURE(status) || !pattern)
        throw std::runtime_error("Failed to prepare DeepSeek-VL Hybrid tokenizer split");
    std::vector<icu::UnicodeString> result;
    for (const auto& part : parts) {
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(part, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("Failed to start DeepSeek-VL Hybrid tokenizer split");
        std::int32_t end = 0;
        while (matcher->find(status)) {
            const auto start = matcher->start(status);
            const auto next = matcher->end(status);
            if (U_FAILURE(status))
                throw std::runtime_error("DeepSeek-VL Hybrid tokenizer split failed");
            if (start > end)
                result.emplace_back(part, end, start - end);
            result.emplace_back(part, start, next - start);
            end = next;
        }
        if (U_FAILURE(status))
            throw std::runtime_error("DeepSeek-VL Hybrid tokenizer split failed");
        if (end < part.length())
            result.emplace_back(part, end, part.length() - end);
    }
    return result;
}

std::vector<icu::UnicodeString> split_suffix(const std::vector<icu::UnicodeString>& parts) {
    std::vector<icu::UnicodeString> result;
    for (const auto& part : parts) {
        auto end = part.length();
        while (end > 0) {
            const auto prev = part.moveIndex32(end, -1);
            if (!u_isUWhiteSpace(part.char32At(prev)))
                break;
            end = prev;
        }
        if (end > 0)
            result.emplace_back(part, 0, end);
        if (end < part.length())
            result.emplace_back(part, end);
    }
    return result;
}

std::int32_t read_id(const Json& value, std::int32_t begin, std::int32_t end) {
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() < static_cast<unsigned>(begin) ||
        value.get<std::uint64_t>() >= static_cast<unsigned>(end))
        throw std::runtime_error("DeepSeek-VL Hybrid tokenizer vocabulary ID is out of range");
    return value.get<std::int32_t>();
}

void validate_layout(const Json& json) {
    if (json.at("version") != "1.0")
        throw std::runtime_error("DeepSeek-VL Hybrid tokenizer version must be 1.0");
    const auto& normalizer = json.at("normalizer");
    const auto& model = json.at("model");
    const auto& decoder = json.at("decoder");
    if (normalizer.at("type") != "Sequence" || normalizer.at("normalizers") != Json::array() ||
        model.at("type") != "BPE" || model.at("dropout") != nullptr ||
        model.at("unk_token") != nullptr || model.at("byte_fallback") != false ||
        model.at("continuing_subword_prefix") != nullptr ||
        model.at("end_of_word_suffix") != nullptr || model.value("ignore_merges", false) ||
        decoder.at("type") != "ByteLevel")
        throw std::runtime_error("DeepSeek-VL Hybrid requires its ByteLevel BPE tokenizer");
    const auto& pre = json.at("pre_tokenizer");
    const auto& parts = pre.at("pretokenizers");
    if (pre.at("type") != "Sequence" || !parts.is_array() || parts.size() != 7)
        throw std::runtime_error("DeepSeek-VL Hybrid tokenizer pre-split format is invalid");
    for (std::size_t i = 0; i < std::size(kPatterns); ++i) {
        const auto& part = parts[i];
        const auto& regex = part.at("pattern").at("Regex").get_ref<const std::string&>();
        const bool expected = i == 0 ? regex == "[\r\n]" : regex == kPatterns[i];
        if (part.at("type") != "Split" || part.at("behavior") != "Isolated" ||
            part.at("invert") != false || !expected)
            throw std::runtime_error("DeepSeek-VL Hybrid tokenizer contains an unexpected split");
    }
    if (parts[5].at("type") != "Digits" || parts[5].at("individual_digits") != true ||
        parts[6].at("type") != "ByteLevel" || parts[6].at("add_prefix_space") != false ||
        parts[6].at("use_regex") != false)
        throw std::runtime_error("DeepSeek-VL Hybrid tokenizer has incompatible byte encoding");
}

} // namespace

Tokenizer::Tokenizer(std::string_view document) {
    const auto json = parse_unique_json(document);
    validate_layout(json);
    const auto& model = json.at("model");
    const auto& vocab = model.at("vocab");
    const auto& added = json.at("added_tokens");
    const auto& merges = model.at("merges");
    if (!vocab.is_object() || vocab.size() != kBosToken || !added.is_array() ||
        added.size() != kImageTokenId - kBosToken + 1 || !merges.is_array() ||
        merges.size() > vocab.size())
        throw std::runtime_error(
            "DeepSeek-VL Hybrid tokenizer vocabularies have incompatible sizes");
    bytes_.resize(kBosToken);
    single_.fill(-1);
    const auto decoder = byte_decoder();
    for (const auto& item : vocab.items()) {
        const auto id = read_id(item.value(), 0, kBosToken);
        if (item.key().empty() || !bytes_[id].empty())
            throw std::runtime_error(
                "DeepSeek-VL Hybrid tokenizer repeats a vocabulary ID or has an empty token");
        bytes_[id] = token_bytes(item.key(), decoder);
        if (bytes_[id].size() == 1)
            single_[static_cast<unsigned char>(bytes_[id].front())] = id;
    }
    // The tokenizer reassigns invalid UTF-8 lead bytes as literal added tokens.
    const auto require_bytes = [&](unsigned begin, unsigned end) {
        for (auto byte = begin; byte <= end; ++byte)
            if (single_[byte] < 0)
                throw std::runtime_error("DeepSeek-VL Hybrid vocabulary omits a valid UTF-8 byte");
    };
    require_bytes(0, 191);
    require_bytes(194, 244);
    added_.resize(added.size());
    added_bytes_.resize(added.size());
    for (const auto& item : added) {
        const auto id = read_id(item.at("id"), kBosToken, kImageTokenId + 1) - kBosToken;
        auto content = item.at("content").get<std::string>();
        const bool control = id < 2 || id == kImageTokenId - kBosToken;
        if (item.at("special") != control || item.at("single_word") != false ||
            item.at("lstrip") != false || item.at("rstrip") != false ||
            item.at("normalized") != (id != kImageTokenId - kBosToken) || content.empty() ||
            !added_[id].empty() || std::find(added_.begin(), added_.end(), content) != added_.end())
            throw std::runtime_error(
                "DeepSeek-VL Hybrid tokenizer has an incompatible added token");
        if (!control)
            added_bytes_[id] = token_bytes(content, decoder);
        added_[id] = std::move(content);
    }
    if (added_.front() != "<｜begin▁of▁sentence｜>" ||
        added_[kEosToken - kBosToken] != "<｜end▁of▁sentence｜>" ||
        added_.back() != "<image_placeholder>")
        throw std::runtime_error("DeepSeek-VL Hybrid tokenizer has incorrect chat control tokens");
    const bool pairs = !merges.empty() && merges.front().is_array();
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        std::string left, right;
        const auto& merge = merges[rank];
        if (pairs && merge.is_array() && merge.size() == 2) {
            left = merge[0].get<std::string>();
            right = merge[1].get<std::string>();
        } else if (!pairs && merge.is_string()) {
            const auto& rule = merge.get_ref<const std::string&>();
            const auto space = rule.find(' ');
            if (space == std::string::npos || rule.find(' ', space + 1) != std::string::npos)
                throw std::runtime_error(
                    "DeepSeek-VL Hybrid tokenizer merge must contain two tokens");
            left = rule.substr(0, space);
            right = rule.substr(space + 1);
        } else {
            throw std::runtime_error("DeepSeek-VL Hybrid tokenizer merge must contain two tokens");
        }
        const auto key =
            pair(vocab.at(left).get<std::int32_t>(), vocab.at(right).get<std::int32_t>());
        if (!rules_.try_emplace(key, Rule{rank, vocab.at(left + right).get<std::int32_t>()}).second)
            throw std::runtime_error("DeepSeek-VL Hybrid tokenizer repeats a merge");
    }
}

std::uint64_t Tokenizer::pair(std::int32_t left, std::int32_t right) {
    return static_cast<std::uint64_t>(left) << 32 | static_cast<std::uint32_t>(right);
}

void Tokenizer::merge(std::string_view bytes, std::vector<std::int32_t>& ids,
                      std::size_t limit) const {
    if (bytes.empty())
        return;
    struct Node {
        std::int32_t token;
        std::size_t previous, next, version = 0;
        bool active = true;
    };
    using Candidate = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> candidates;
    const auto size = bytes.size();
    std::vector<Node> nodes;
    nodes.reserve(size);
    for (std::size_t i = 0; i < size; ++i)
        nodes.push_back(
            {single_[static_cast<unsigned char>(bytes[i])], i == 0 ? size : i - 1, i + 1});
    const auto enqueue = [&](std::size_t left) {
        if (left == size || nodes[left].next == size)
            return;
        const auto right = nodes[left].next;
        const auto rule = rules_.find(pair(nodes[left].token, nodes[right].token));
        if (rule != rules_.end())
            candidates.emplace(rule->second.rank, left, nodes[left].version, nodes[right].version);
    };
    for (std::size_t i = 0; i + 1 < size; ++i)
        enqueue(i);
    while (!candidates.empty()) {
        const auto [rank, left, lv, rv] = candidates.top();
        candidates.pop();
        auto& first = nodes[left];
        if (!first.active || first.version != lv || first.next == size)
            continue;
        auto& second = nodes[first.next];
        if (second.version != rv)
            continue;
        const auto rule = rules_.find(pair(first.token, second.token));
        if (rule == rules_.end() || rule->second.rank != rank)
            continue;
        first.token = rule->second.token;
        first.next = second.next;
        first.version++;
        second.active = false;
        if (first.next != size)
            nodes[first.next].previous = left;
        enqueue(first.previous);
        enqueue(left);
    }
    for (std::size_t i = 0; i < size; i = nodes[i].next) {
        if (ids.size() >= limit)
            throw std::invalid_argument("DeepSeek-VL Hybrid prompt exceeds its token budget");
        ids.push_back(nodes[i].token);
    }
}

std::string_view rstrip_unicode(std::string_view text) {
    std::size_t last = 0;
    for (std::size_t index = 0; index < text.size();) {
        if (valid_prefix(text, index) < 0)
            throw std::invalid_argument("DeepSeek-VL Hybrid question must be valid UTF-8");
        const auto codepoint = read_codepoint(text, index);
        if (!u_isUWhiteSpace(static_cast<UChar32>(codepoint)) &&
            !(codepoint >= 0x1c && codepoint <= 0x1f))
            last = index;
    }
    return text.substr(0, last);
}

void Tokenizer::encode_plain(std::string_view text, std::vector<std::int32_t>& ids,
                             std::size_t limit) const {
    if (text.empty())
        return;
    std::vector<icu::UnicodeString> pieces{icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())))};
    for (std::size_t index = 0; index < std::size(kPatterns); ++index)
        pieces = index == 3 ? split_suffix(pieces) : split_regex(pieces, kPatterns[index]);
    pieces = split_regex(pieces, R"(\p{N})");
    for (const auto& part : pieces) {
        std::string bytes;
        part.toUTF8String(bytes);
        merge(bytes, ids, limit);
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    if (text.size() > 8192)
        throw std::invalid_argument("DeepSeek-VL Hybrid text exceeds the byte limit");
    for (std::size_t index = 0; index < text.size();) {
        const auto length = valid_prefix(text, index);
        if (length <= 0)
            throw std::invalid_argument("DeepSeek-VL Hybrid text must be valid UTF-8");
        index += static_cast<std::size_t>(length);
    }
    std::vector<std::size_t> next;
    next.reserve(added_.size());
    for (const auto& token : added_)
        next.push_back(text.find(token));

    std::vector<std::int32_t> ids;
    std::size_t offset = 0;
    while (offset < text.size()) {
        auto position = text.size();
        std::size_t matched = 0;
        for (std::size_t index = 0; index < added_.size(); ++index) {
            // Keep matches that the last token did not consume.
            if (next[index] < offset)
                next[index] = text.find(added_[index], offset);
            if (next[index] < position ||
                (next[index] == position && added_[index].size() > added_[matched].size())) {
                position = next[index];
                matched = index;
            }
        }
        encode_plain(text.substr(offset, position - offset), ids, limit);
        if (position == text.size())
            break;
        if (added_bytes_[matched].empty())
            throw std::invalid_argument(
                "DeepSeek-VL Hybrid text may not contain chat control tokens");
        if (ids.size() >= limit)
            throw std::invalid_argument("DeepSeek-VL Hybrid prompt exceeds its token budget");
        ids.push_back(kBosToken + static_cast<std::int32_t>(matched));
        offset = position + added_[matched].size();
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || id >= kVocabularySize)
            throw std::invalid_argument(
                "DeepSeek-VL Hybrid generated token ID is outside its head");
        if (id < kBosToken)
            bytes += bytes_[id];
        else if (id <= kImageTokenId)
            bytes += added_bytes_[id - kBosToken];
    }
    return replace_invalid_utf8(bytes);
}

} // namespace trtmc::deepseek_vl_hybrid

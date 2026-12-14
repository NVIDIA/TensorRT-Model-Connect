/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/tokenizer.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <vector>

namespace trtmc::kandinsky {
namespace {

constexpr std::string_view kBosToken = "<|startoftext|>";
constexpr std::string_view kEosToken = "<|endoftext|>";
constexpr std::string_view kPadToken = "!";
constexpr std::string_view kSuffix = "</w>";
constexpr std::string_view kSplit =
    R"(<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+)";
constexpr std::string_view kByteLevel =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
constexpr std::size_t kMaxTokenizerBytes = 4 * 1024 * 1024;

std::array<std::string, 256> byte_symbols() {
    std::array<std::string, 256> symbols;
    int index = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool visible =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174);
        icu::UnicodeString(static_cast<UChar32>(visible ? byte : index++))
            .toUTF8String(symbols[byte]);
    }
    return symbols;
}

std::uint64_t pair_key(int left, int right) {
    return static_cast<std::uint64_t>(left) * kVocabSize + right;
}

struct Merge {
    int rank;
    int result;
};

struct Symbol {
    int id;
    int previous;
    int next;
};

struct CandidateMerge {
    int rank;
    int left;
    int right;
    int result;
    bool operator>(const CandidateMerge& other) const {
        return std::tie(rank, left) > std::tie(other.rank, other.left);
    }
};

void check_icu(UErrorCode status) {
    if (U_FAILURE(status))
        throw std::runtime_error(std::string("Kandinsky prior Unicode processing failed: ") +
                                 u_errorName(status));
}

void validate_text(std::string_view text) {
    if (text.size() > kMaxTextBytes)
        throw std::invalid_argument("Kandinsky prior candidate exceeds 4096 UTF-8 bytes");
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto length = static_cast<int32_t>(text.size());
    int32_t position = 0;
    while (position < length) {
        UChar32 character;
        U8_NEXT(bytes, position, length, character);
        if (character < 0)
            throw std::invalid_argument("Kandinsky prior candidate is not valid UTF-8");
    }
}

} // namespace

struct ClipTokenizer::Data {
    const icu::Normalizer2* nfc = nullptr;
    std::unique_ptr<icu::RegexPattern> split;
    std::unique_ptr<icu::RegexPattern> whitespace;
    std::unique_ptr<icu::RegexPattern> byte_level;
    std::array<int, 256> byte_ids;
    std::array<int, 256> last_byte_ids;
    std::unordered_map<std::uint64_t, Merge> merges;

    explicit Data(std::string_view source) {
        if (source.empty() || source.size() > kMaxTokenizerBytes)
            throw std::invalid_argument("Kandinsky prior tokenizer section has an invalid size");
        const auto json = nlohmann::json::parse(source);
        const auto& model = json.at("model");
        const auto& vocab = model.at("vocab");
        const auto& rules = model.at("merges");
        const auto& processor = json.at("post_processor");
        if (json.at("version") != "1.0" || model.at("type") != "BPE" ||
            model.at("dropout") != nullptr || model.at("unk_token") != kEosToken ||
            model.at("continuing_subword_prefix") != "" ||
            model.at("end_of_word_suffix") != kSuffix || model.at("fuse_unk") != false ||
            processor.at("type") != "RobertaProcessing" ||
            processor.at("cls") != nlohmann::json::array({kBosToken, kBeginText}) ||
            processor.at("sep") != nlohmann::json::array({kEosToken, kEndText}) ||
            !vocab.is_object() || vocab.size() != kVocabSize || !rules.is_array() ||
            rules.size() > kVocabSize)
            throw std::invalid_argument(
                "Kandinsky prior tokenizer configuration does not match the profile");
        using Json = nlohmann::json;
        const Json expected_normalizer = {
            {"type", "Sequence"},
            {"normalizers",
             Json::array({
                 {{"type", "NFC"}},
                 {{"type", "Replace"}, {"pattern", {{"Regex", R"(\s+)"}}}, {"content", " "}},
                 {{"type", "Lowercase"}},
             })}};
        const Json expected_pretokenizer = {{"type", "Sequence"},
                                            {"pretokenizers", Json::array({
                                                                  {{"type", "Split"},
                                                                   {"pattern", {{"Regex", kSplit}}},
                                                                   {"behavior", "Removed"},
                                                                   {"invert", true}},
                                                                  {{"type", "ByteLevel"},
                                                                   {"add_prefix_space", false},
                                                                   {"trim_offsets", true},
                                                                   {"use_regex", true}},
                                                              })}};
        const Json expected_decoder = {
            {"type", "ByteLevel"},
            {"add_prefix_space", true},
            {"trim_offsets", true},
            {"use_regex", true},
        };
        const auto added = [](int id, std::string_view content, bool normalized) -> Json {
            return {{"id", id},        {"content", content}, {"single_word", false},
                    {"lstrip", false}, {"rstrip", false},    {"normalized", normalized},
                    {"special", true}};
        };
        if (json.at("normalizer") != expected_normalizer ||
            json.at("pre_tokenizer") != expected_pretokenizer ||
            json.at("decoder") != expected_decoder ||
            json.at("added_tokens") !=
                Json::array({added(0, kPadToken, false), added(kBeginText, kBosToken, true),
                             added(kEndText, kEosToken, true)}))
            throw std::invalid_argument("Unsupported Kandinsky prior tokenizer preprocessing");

        std::vector<bool> seen(kVocabSize);
        std::unordered_map<std::string, int> token_ids;
        token_ids.reserve(vocab.size());
        for (const auto& entry : vocab.items()) {
            if (!entry.value().is_number_unsigned() || entry.value() >= kVocabSize ||
                entry.key().empty() || entry.key().size() > 2 * kMaxTextBytes)
                throw std::invalid_argument(
                    "Kandinsky prior tokenizer has an invalid vocabulary entry");
            const int id = entry.value().get<int>();
            if (seen[id])
                throw std::invalid_argument("Kandinsky prior tokenizer repeats a vocabulary ID");
            seen[id] = true;
            token_ids.emplace(entry.key(), id);
        }
        const auto id_for = [&](const std::string& token) {
            const auto found = token_ids.find(token);
            if (found == token_ids.end())
                throw std::invalid_argument(
                    "Kandinsky prior tokenizer token is absent from the vocabulary");
            return found->second;
        };
        if (id_for(std::string(kBosToken)) != kBeginText ||
            id_for(std::string(kEosToken)) != kEndText || id_for(std::string(kPadToken)) != 0)
            throw std::invalid_argument("Kandinsky prior tokenizer has incompatible boundary IDs");
        const auto symbols = byte_symbols();
        for (std::size_t i = 0; i < symbols.size(); ++i) {
            byte_ids[i] = id_for(symbols[i]);
            last_byte_ids[i] = id_for(symbols[i] + std::string(kSuffix));
        }
        merges.reserve(rules.size());
        int rank = 0;
        const bool paired_rules = !rules.empty() && rules.front().is_array();
        for (const auto& value : rules) {
            std::string left, right;
            if (paired_rules && value.is_array() && value.size() == 2) {
                left = value[0].get<std::string>();
                right = value[1].get<std::string>();
            } else if (!paired_rules && value.is_string()) {
                const auto& rule = value.get_ref<const std::string&>();
                const auto delimiter = rule.find(' ');
                if (delimiter != std::string::npos &&
                    rule.find(' ', delimiter + 1) == std::string::npos) {
                    left = rule.substr(0, delimiter);
                    right = rule.substr(delimiter + 1);
                }
            }
            if (left.empty() || right.empty())
                throw std::invalid_argument("Kandinsky prior tokenizer has an invalid BPE merge");
            if (!merges
                     .emplace(pair_key(id_for(left), id_for(right)),
                              Merge{rank++, id_for(left + right)})
                     .second)
                throw std::invalid_argument("Kandinsky prior tokenizer repeats a BPE merge");
        }

        UErrorCode status = U_ZERO_ERROR;
        const icu::UnicodeString split_expression = icu::UnicodeString::fromUTF8(kSplit);
        split.reset(icu::RegexPattern::compile(split_expression, 0, status));
        whitespace.reset(icu::RegexPattern::compile(icu::UnicodeString("\\s+"), 0, status));
        byte_level.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kByteLevel), 0, status));
        nfc = icu::Normalizer2::getNFCInstance(status);
        check_icu(status);
    }

    void encode_piece(std::string_view bytes, std::vector<int>& ids) const {
        if (bytes.empty())
            return;
        const int length = static_cast<int>(bytes.size());
        std::vector<Symbol> symbols;
        symbols.reserve(bytes.size());
        for (int i = 0; i < length; ++i) {
            const auto byte = static_cast<std::uint8_t>(bytes[i]);
            symbols.push_back({i + 1 == length ? last_byte_ids[byte] : byte_ids[byte], i - 1,
                               i + 1 == length ? -1 : i + 1});
        }
        std::priority_queue<CandidateMerge, std::vector<CandidateMerge>,
                            std::greater<CandidateMerge>>
            queue;
        const auto queue_pair = [&](int left) {
            if (left < 0 || symbols[left].next < 0)
                return;
            const int right = symbols[left].next;
            const auto match = merges.find(pair_key(symbols[left].id, symbols[right].id));
            if (match != merges.end())
                queue.push({match->second.rank, left, right, match->second.result});
        };
        for (int i = 0; i + 1 < length; ++i)
            queue_pair(i);
        while (!queue.empty()) {
            const auto item = queue.top();
            queue.pop();
            auto& left = symbols[item.left];
            auto& right = symbols[item.right];
            if (left.id < 0 || right.id < 0 || left.next != item.right)
                continue;
            const auto match = merges.find(pair_key(left.id, right.id));
            if (match == merges.end() || match->second.rank != item.rank)
                continue;
            left.id = item.result;
            left.next = right.next;
            if (left.next >= 0)
                symbols[left.next].previous = item.left;
            right.id = -1;
            queue_pair(left.previous);
            queue_pair(item.left);
        }
        for (int i = 0; i >= 0 && ids.size() < kTextLength - 1; i = symbols[i].next)
            ids.push_back(symbols[i].id);
    }

    void encode_normalized(const icu::UnicodeString& text, std::vector<int>& ids) const {
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString normalized;
        nfc->normalize(text, normalized, status);
        std::unique_ptr<icu::RegexMatcher> whitespace_match(
            whitespace->matcher(normalized, status));
        check_icu(status);
        const auto compact = whitespace_match->replaceAll(icu::UnicodeString(" "), status);
        check_icu(status);
        icu::UnicodeString lower;
        // Tokenizers lowercases each Unicode scalar independently. Lowercasing
        // the entire word would produce context-dependent Greek final sigma.
        for (int32_t i = 0; i < compact.length();) {
            const auto character = compact.char32At(i);
            lower.append(icu::UnicodeString(character).toLower(icu::Locale::getRoot()));
            i += U16_LENGTH(character);
        }
        const auto bos = icu::UnicodeString::fromUTF8(kBosToken);
        const auto eos = icu::UnicodeString::fromUTF8(kEosToken);
        int32_t cursor = 0;
        while (cursor < lower.length() && ids.size() < kTextLength - 1) {
            const auto first_bos = lower.indexOf(bos, cursor);
            const auto first_eos = lower.indexOf(eos, cursor);
            const bool is_bos = first_bos >= 0 && (first_eos < 0 || first_bos < first_eos);
            const auto special = is_bos ? first_bos : first_eos;
            const auto end = special < 0 ? lower.length() : special;
            const auto segment = lower.tempSubStringBetween(cursor, end);
            std::unique_ptr<icu::RegexMatcher> matcher(split->matcher(segment, status));
            check_icu(status);
            while (ids.size() < kTextLength - 1 && matcher->find(status)) {
                const auto piece = matcher->group(status);
                std::unique_ptr<icu::RegexMatcher> bytes_match(byte_level->matcher(piece, status));
                check_icu(status);
                while (ids.size() < kTextLength - 1 && bytes_match->find(status)) {
                    std::string bytes;
                    bytes_match->group(status).toUTF8String(bytes);
                    encode_piece(bytes, ids);
                }
            }
            check_icu(status);
            if (special < 0 || ids.size() == kTextLength - 1)
                break;
            ids.push_back(is_bos ? kBeginText : kEndText);
            cursor = special + (is_bos ? bos.length() : eos.length());
        }
    }
};

ClipTokenizer::ClipTokenizer(std::string_view json) : data_(std::make_unique<Data>(json)) {}
ClipTokenizer::~ClipTokenizer() = default;

TextInput ClipTokenizer::encode(std::string_view text) const {
    validate_text(text);
    const auto source = icu::UnicodeString::fromUTF8(text);
    const auto pad = icu::UnicodeString::fromUTF8(kPadToken);
    std::vector<int> ids{kBeginText};
    int32_t cursor = 0;
    while (cursor < source.length() && ids.size() < kTextLength - 1) {
        const int32_t special = source.indexOf(pad, cursor);
        const int32_t end = special < 0 ? source.length() : special;
        data_->encode_normalized(source.tempSubStringBetween(cursor, end), ids);
        if (special < 0 || ids.size() == kTextLength - 1)
            break;
        ids.push_back(0);
        cursor = special + pad.length();
    }
    ids.push_back(kEndText);
    TextInput result;
    result.ids.fill(0);
    result.length = static_cast<std::int32_t>(ids.size());
    std::copy(ids.begin(), ids.end(), result.ids.begin());
    result.eos_index = static_cast<int>(std::find(ids.begin(), ids.end(), kEndText) - ids.begin());
    return result;
}

} // namespace trtmc::kandinsky

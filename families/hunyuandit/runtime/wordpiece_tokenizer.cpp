/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuandit/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <utility>

namespace trtmc::hunyuandit {
namespace {

using nlohmann::json;
constexpr std::size_t kVocabSize = 47020;
constexpr int32_t kCls = 101;
constexpr int32_t kSep = 102;
constexpr int32_t kUnknown = 100;
constexpr std::array<std::pair<std::string_view, int32_t>, 5> kSpecial{{
    {"[PAD]", 0},
    {"[UNK]", kUnknown},
    {"[CLS]", kCls},
    {"[SEP]", kSep},
    {"[MASK]", 103},
}};

void require(bool condition, const char* reason) {
    if (!condition)
        throw std::invalid_argument(std::string("HunyuanDiT BERT tokenizer: ") + reason);
}

bool chinese(UChar32 cp) {
    return (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x4e00 && cp <= 0x9fff) ||
           (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x20000 && cp <= 0x2a6df) ||
           (cp >= 0x2a700 && cp <= 0x2b73f) || (cp >= 0x2b740 && cp <= 0x2b81f) ||
           (cp >= 0x2b920 && cp <= 0x2ceaf) || (cp >= 0x2f800 && cp <= 0x2fa1f);
}

bool punctuation(UChar32 cp) {
    if (cp < 128)
        return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
               (cp >= 123 && cp <= 126);
    return u_ispunct(cp);
}

icu::UnicodeString normalize(std::string_view text) {
    require(text.size() <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()),
            "prompt is too long to normalize");
    const auto length = static_cast<int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
    icu::UnicodeString cleaned;
    for (int32_t pos = 0; pos < length;) {
        UChar32 cp;
        U8_NEXT(bytes, pos, length, cp);
        require(cp >= 0, "prompt is not valid UTF-8");
        // The published BertNormalizer retains unassigned Unicode scalars.
        const auto kind = u_charType(cp);
        if (u_isUWhiteSpace(cp) &&
            (kind != U_CONTROL_CHAR || cp == '\t' || cp == '\n' || cp == '\r')) {
            cleaned.append(u' ');
        } else if (cp != 0xfffd && kind != U_CONTROL_CHAR && kind != U_FORMAT_CHAR &&
                   kind != U_PRIVATE_USE_CHAR) {
            if (chinese(cp))
                cleaned.append(u' ').append(cp).append(u' ');
            else
                cleaned.append(cp);
        }
    }

    UErrorCode status = U_ZERO_ERROR;
    const auto* nfd = icu::Normalizer2::getNFDInstance(status);
    require(U_SUCCESS(status) && nfd != nullptr, "could not initialize Unicode normalization");
    icu::UnicodeString decomposed;
    nfd->normalize(cleaned, decomposed, status);
    require(U_SUCCESS(status), "Unicode normalization failed");
    icu::UnicodeString result;
    for (int32_t pos = 0; pos < decomposed.length();) {
        const auto cp = decomposed.char32At(pos);
        pos += U16_LENGTH(cp);
        if (u_charType(cp) != U_NON_SPACING_MARK)
            result.append(icu::UnicodeString(cp).toLower(icu::Locale::getRoot()));
    }
    return result;
}

class WordPieceTokenizer final : public ITokenizer {
  public:
    explicit WordPieceTokenizer(const json& root) {
        const json normalizer{{"type", "BertNormalizer"},
                              {"clean_text", true},
                              {"handle_chinese_chars", true},
                              {"strip_accents", nullptr},
                              {"lowercase", true}};
        const json pre{{"type", "BertPreTokenizer"}};
        require(root.at("normalizer") == normalizer && root.at("pre_tokenizer") == pre,
                "unsupported normalization or pre-tokenization");
        const json frame = json::array({{{"SpecialToken", {{"id", "[CLS]"}, {"type_id", 0}}}},
                                        {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
                                        {{"SpecialToken", {{"id", "[SEP]"}, {"type_id", 0}}}}});
        const auto& post = root.at("post_processor");
        require(post.at("type") == "TemplateProcessing" && post.at("single") == frame,
                "unsupported single-prompt template");
        const auto& model = root.at("model");
        const auto& chars = model.at("max_input_chars_per_word");
        require(model.at("type") == "WordPiece" && model.at("unk_token") == "[UNK]" &&
                    model.at("continuing_subword_prefix") == "##" && chars.is_number_integer() &&
                    chars == 100,
                "unsupported WordPiece configuration");
        const auto& vocab = model.at("vocab");
        require(vocab.is_object() && vocab.size() == kVocabSize, "invalid vocabulary size");
        vocab_.reserve(vocab.size());
        std::vector<bool> seen(kVocabSize);
        for (auto it = vocab.begin(); it != vocab.end(); ++it) {
            require(it->is_number_integer() && *it >= 0 && *it < kVocabSize,
                    "invalid vocabulary token or id");
            const auto id = it->get<int32_t>();
            require(!seen[id], "duplicate vocabulary id");
            seen[id] = true;
            vocab_.emplace(it.key(), id);
        }

        const auto& added = root.at("added_tokens");
        require(added.is_array() && added.size() == kSpecial.size(), "unexpected special tokens");
        for (const auto& [token, id] : kSpecial) {
            require(vocab_.at(std::string(token)) == id, "special token id mismatch");
            const json expected{
                {"content", token},     {"id", id},        {"special", true}, {"normalized", false},
                {"single_word", false}, {"lstrip", false}, {"rstrip", false}};
            const auto match = std::find_if(added.begin(), added.end(), [&](const json& item) {
                return item == expected && item.at("id").is_number_integer();
            });
            require(match != added.end(), "unsupported added token");
        }
        const auto& post_tokens = post.at("special_tokens");
        for (const auto& [token, id] : {kSpecial[2], kSpecial[3]}) {
            const auto& entry = post_tokens.at(std::string(token));
            const auto& ids = entry.at("ids");
            require(ids.is_array() && ids.size() == 1 && ids[0].is_number_integer() &&
                        ids[0] == id && entry.at("id") == token &&
                        entry.at("tokens") == json::array({token}),
                    "invalid template special token");
        }
    }

    TokenizedPrompt encode_padded(const std::string& text) const override {
        require(text.size() <= kMaxPromptBytes, "prompt exceeds 64 KiB");
        std::vector<int32_t> ids{kCls};
        const std::string_view input(text);
        std::size_t start = 0;
        for (std::size_t pos = 0; pos < input.size() && ids.size() < kBertTokenCount - 1; ++pos) {
            if (input[pos] != '[')
                continue;
            for (const auto& [special, id] : kSpecial) {
                if (input.substr(pos, special.size()) == special) {
                    encode_text(input.substr(start, pos - start), ids);
                    if (ids.size() < kBertTokenCount - 1)
                        ids.push_back(id);
                    start = pos + special.size();
                    pos = start - 1;
                    break;
                }
            }
        }
        if (ids.size() < kBertTokenCount - 1)
            encode_text(input.substr(start), ids);
        if (ids.size() >= kBertTokenCount)
            ids.resize(kBertTokenCount - 1);
        ids.push_back(kSep);
        const auto count = ids.size();
        std::vector<std::int32_t> mask(kBertTokenCount, 0);
        std::fill_n(mask.begin(), count, 1);
        ids.resize(kBertTokenCount, 0);
        return {std::move(ids), std::move(mask), count};
    }

  private:
    void encode_word(const icu::UnicodeString& word, std::vector<int32_t>& ids) const {
        if (word.isEmpty())
            return;
        if (word.countChar32() > 100) {
            ids.push_back(kUnknown);
            return;
        }
        const auto start_size = ids.size();
        for (int32_t start = 0; start < word.length();) {
            int32_t end = word.length();
            for (; end > start; end = word.moveIndex32(end, -1)) {
                std::string piece = start == 0 ? "" : "##";
                word.tempSubStringBetween(start, end).toUTF8String(piece);
                const auto found = vocab_.find(piece);
                if (found != vocab_.end()) {
                    ids.push_back(found->second);
                    break;
                }
            }
            if (end == start) {
                ids.resize(start_size);
                ids.push_back(kUnknown);
                return;
            }
            start = end;
        }
    }

    void encode_text(std::string_view text, std::vector<int32_t>& ids) const {
        const auto normalized = normalize(text);
        icu::UnicodeString word;
        for (int32_t pos = 0; pos < normalized.length() && ids.size() < kBertTokenCount - 1;) {
            const auto cp = normalized.char32At(pos);
            pos += U16_LENGTH(cp);
            if (u_isUWhiteSpace(cp) || punctuation(cp)) {
                encode_word(word, ids);
                word.remove();
                if (punctuation(cp))
                    encode_word(icu::UnicodeString(cp), ids);
            } else {
                word.append(cp);
            }
        }
        if (ids.size() < kBertTokenCount - 1)
            encode_word(word, ids);
    }

    std::unordered_map<std::string, int32_t> vocab_;
};

} // namespace

std::unique_ptr<ITokenizer> CreateWordPieceTokenizer(const char* data, std::size_t len) {
    return std::make_unique<WordPieceTokenizer>(json::parse(data, data + len));
}

} // namespace trtmc::hunyuandit

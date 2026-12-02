/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mm_grounding_dino/runtime/tokenizer.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc {
namespace {

// ─── UTF-8 helpers ───

inline char32_t utf8_to_char32(const std::string& s, size_t& pos) {
    UChar32 cp;
    U8_NEXT(s.data(), pos, s.size(), cp);
    return cp < 0 ? 0xFFFD : static_cast<char32_t>(cp);
}

inline std::string char32_to_utf8(char32_t cp) {
    std::string r;
    if (cp <= 0x7F) {
        r.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        r.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        r.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        r.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return r;
}

// ─── Unicode character classification (range-table lookup) ───

struct UnicodeRange {
    char32_t lo, hi;
};

inline bool in_ranges(char32_t cp, const UnicodeRange* ranges, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (cp >= ranges[i].lo && cp <= ranges[i].hi)
            return true;
    }
    return false;
}

inline bool is_control_char(char32_t cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r')
        return false;
    switch (u_charType(cp)) {
    case U_CONTROL_CHAR:
    case U_FORMAT_CHAR:
    case U_PRIVATE_USE_CHAR:
    case U_SURROGATE:
    case U_UNASSIGNED:
        return true;
    default:
        return false;
    }
}

inline bool is_whitespace(char32_t cp) {
    return u_isUWhiteSpace(cp);
}

inline bool is_punctuation(char32_t cp) {
    const bool ascii = (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
                       (cp >= 123 && cp <= 126);
    return ascii || u_ispunct(cp);
}

constexpr UnicodeRange kCjkRanges[] = {
    {0x4E00, 0x9FFF},   {0x3400, 0x4DBF},   {0x20000, 0x2A6DF}, {0x2A700, 0x2B73F},
    {0x2B740, 0x2B81F}, {0x2B820, 0x2CEAF}, {0xF900, 0xFAFF},   {0x2F800, 0x2FA1F},
};

inline bool is_cjk_char(char32_t cp) {
    return in_ranges(cp, kCjkRanges, sizeof(kCjkRanges) / sizeof(kCjkRanges[0]));
}

struct BertNormalizerConfig {
    bool clean_text = true;
    bool handle_chinese_chars = true;
    bool lowercase = false;
    bool strip_accents_flag = false;
    bool strip_accents_set = false; // whether strip_accents was explicitly set
};

std::string bert_clean_text(const std::string& text) {
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        const char32_t cp = utf8_to_char32(text, pos);
        if (cp != 0 && cp != 0xFFFD && !is_control_char(cp))
            result += is_whitespace(cp) ? " " : char32_to_utf8(cp);
    }
    return result;
}

std::string bert_handle_chinese(const std::string& text) {
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        char32_t cp = utf8_to_char32(text, pos);
        if (is_cjk_char(cp)) {
            result += ' ';
            result += char32_to_utf8(cp);
            result += ' ';
        } else {
            result += char32_to_utf8(cp);
        }
    }
    return result;
}

std::string bert_lowercase(const std::string& text) {
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        icu::UnicodeString character{static_cast<UChar32>(utf8_to_char32(text, pos))};
        character.toLower(icu::Locale::getRoot()).toUTF8String(result);
    }
    return result;
}

std::string bert_strip_accents(const std::string& text) {
    UErrorCode error = U_ZERO_ERROR;
    const auto* nfd = icu::Normalizer2::getNFDInstance(error);
    if (U_FAILURE(error))
        throw std::runtime_error("Unable to initialize Unicode NFD normalization");
    const auto decomposed = nfd->normalize(icu::UnicodeString::fromUTF8(text), error);
    if (U_FAILURE(error))
        throw std::runtime_error("Unable to normalize WordPiece input");

    std::string result;
    for (int32_t offset = 0; offset < decomposed.length();) {
        const UChar32 cp = decomposed.char32At(offset);
        if (u_charType(cp) != U_NON_SPACING_MARK)
            result += char32_to_utf8(cp);
        offset += U16_LENGTH(cp);
    }
    return result;
}

std::string bert_normalize(const std::string& text, const BertNormalizerConfig& cfg) {
    std::string result = text;
    if (cfg.clean_text)
        result = bert_clean_text(result);
    if (cfg.handle_chinese_chars)
        result = bert_handle_chinese(result);
    // strip_accents: if explicitly set, use that; otherwise strip when lowercase is true
    bool do_strip = cfg.strip_accents_set ? cfg.strip_accents_flag : cfg.lowercase;
    if (do_strip)
        result = bert_strip_accents(result);
    if (cfg.lowercase)
        result = bert_lowercase(result);
    return result;
}

// ─── BertPreTokenizer ───
// Splits on whitespace and punctuation. Each punctuation char becomes its own token.

std::vector<std::string> bert_pre_tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    size_t pos = 0;

    while (pos < text.size()) {
        size_t start = pos;
        char32_t cp = utf8_to_char32(text, pos);

        if (is_whitespace(cp)) {
            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
            continue;
        }

        if (is_punctuation(cp)) {
            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
            tokens.push_back(text.substr(start, pos - start));
            continue;
        }

        current += text.substr(start, pos - start);
    }

    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }

    return tokens;
}

// ─── WordPieceTokenizer ───

class WordPieceTokenizer final : public ITokenizer {
  public:
    static std::unique_ptr<WordPieceTokenizer> Create(const char* json_data, std::size_t json_size,
                                                      bool add_special_tokens) {
        auto tok = std::unique_ptr<WordPieceTokenizer>(new WordPieceTokenizer());
        tok->mAddSpecialTokens = add_special_tokens;
        tok->parse_tokenizer_json(json_data, json_size);
        return tok;
    }

    std::vector<int32_t> encode(const std::string& text) const override {
        if (text.empty()) {
            if (!mAddSpecialTokens)
                return {};
            return make_special_frame({});
        }

        std::vector<int32_t> ids;
        size_t start = 0;
        while (start < text.size()) {
            size_t next = std::string::npos;
            int32_t special_id = -1;
            size_t special_size = 0;
            for (int32_t id : mRawSpecialIds) {
                const auto& token = mIdToToken[id];
                const auto pos = text.find(token, start);
                if (pos < next || (pos == next && token.size() > special_size)) {
                    next = pos;
                    special_id = id;
                    special_size = token.size();
                }
            }
            encode_text(text.substr(start, next == std::string::npos ? next : next - start), ids);
            if (next == std::string::npos)
                break;
            ids.push_back(special_id);
            start = next + special_size;
        }

        if (mAddSpecialTokens) {
            ids = make_special_frame(ids);
        }
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string result;
        bool first = true;
        for (int32_t id : ids) {
            if (mDecodeSkipIds.count(id))
                continue;
            std::string token = token_for_id(id);
            if (token.empty())
                continue;

            if (!first && token.compare(0, mDecoderPrefix.size(), mDecoderPrefix) == 0) {
                token.erase(0, mDecoderPrefix.size());
            } else if (!first) {
                token.insert(0, 1, ' ');
            }
            if (mDecoderCleanup)
                cleanup_wordpiece(token);
            result += token;
            first = false;
        }
        return result;
    }

    int32_t id_for_token(std::string_view token) const override {
        auto it = mTokenToId.find(std::string(token));
        return it != mTokenToId.end() ? it->second : -1;
    }

    std::string token_for_id(int32_t id) const override {
        if (id >= 0 && static_cast<size_t>(id) < mIdToToken.size()) {
            return mIdToToken[id];
        }
        return "";
    }

  private:
    WordPieceTokenizer() = default;

    static void cleanup_wordpiece(std::string& token) {
        // The Hugging Face WordPiece decoder cleans each fragment before joining.
        constexpr std::pair<std::string_view, std::string_view> replacements[] = {
            {" .", "."},   {" ?", "?"},     {" !", "!"},     {" ,", ","},
            {" ' ", "'"},  {" n't", "n't"}, {" 'm", "'m"},   {" do not", " don't"},
            {" 's", "'s"}, {" 've", "'ve"}, {" 're", "'re"},
        };
        for (const auto& [source, target] : replacements) {
            std::size_t offset = 0;
            while ((offset = token.find(source, offset)) != std::string::npos) {
                token.replace(offset, source.size(), target);
                offset += target.size();
            }
        }
    }

    // ─── Greedy longest-match WordPiece encoding ───

    void encode_text(const std::string& text, std::vector<int32_t>& ids) const {
        auto words = bert_pre_tokenize(bert_normalize(text, mNormConfig));
        for (const auto& word : words)
            tokenize_word(word, ids);
    }

    void tokenize_word(const std::string& word, std::vector<int32_t>& ids) const {
        if (word.empty())
            return;

        // Count UTF-8 codepoints for max_input_chars_per_word check
        size_t char_count = 0;
        {
            size_t p = 0;
            while (p < word.size()) {
                utf8_to_char32(word, p);
                ++char_count;
            }
        }
        if (static_cast<int32_t>(char_count) > mMaxCharsPerWord) {
            ids.push_back(mUnkId);
            return;
        }

        std::vector<int32_t> sub_ids;
        size_t start = 0;

        while (start < word.size()) {
            size_t end = word.size();
            bool found = false;

            while (end > start) {
                std::string substr = word.substr(start, end - start);
                if (start > 0)
                    substr = mContinuingPrefix + substr;

                auto it = mTokenToId.find(substr);
                if (it != mTokenToId.end()) {
                    sub_ids.push_back(it->second);
                    found = true;
                    start = end;
                    break;
                }

                // Shrink by one UTF-8 codepoint from the end
                end = shrink_utf8(word, start, end);
            }

            if (!found) {
                ids.push_back(mUnkId);
                return;
            }
        }

        ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
    }

    // Shrink end position by one UTF-8 codepoint
    static size_t shrink_utf8(const std::string& s, size_t start, size_t end) {
        if (end <= start)
            return start;
        // Walk backwards to find the start of the last codepoint
        size_t pos = end - 1;
        while (pos > start && (static_cast<unsigned char>(s[pos]) & 0xC0) == 0x80) {
            --pos;
        }
        return pos;
    }

    std::vector<int32_t> make_special_frame(std::vector<int32_t> ids) const {
        std::vector<int32_t> result;
        if (mClsId >= 0)
            result.push_back(mClsId);
        result.insert(result.end(), ids.begin(), ids.end());
        if (mSepId >= 0)
            result.push_back(mSepId);
        return result;
    }

    // ─── JSON parsing ───

    void parse_tokenizer_json(const char* json_data, std::size_t json_size) {
        nlohmann::json j;
        try {
            j = nlohmann::json::parse(json_data, json_data + json_size);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Failed to parse tokenizer.json: ") + e.what());
        }

        validate_model(j);
        parse_model_config(j);
        const auto& decoder = j.at("decoder");
        if (!decoder.is_object() || decoder.value("type", "") != "WordPiece")
            throw std::runtime_error("Expected a WordPiece decoder");
        mDecoderPrefix = decoder.at("prefix").get<std::string>();
        mDecoderCleanup = decoder.at("cleanup").get<bool>();
        parse_vocab(j);
        parse_normalizer(j);
        if (j.contains("pre_tokenizer") && !j["pre_tokenizer"].is_null() &&
            j["pre_tokenizer"].value("type", "") != "BertPreTokenizer")
            throw std::runtime_error("Expected a BertPreTokenizer");
        parse_added_tokens(j);
        resolve_special_ids();
        parse_post_processor(j);
        if (mUnkId < 0 || mClsId < 0 || mSepId < 0)
            throw std::runtime_error("WordPiece requires UNK, CLS and SEP tokens");
    }

    static void validate_model(const nlohmann::json& j) {
        if (!j.contains("model"))
            throw std::runtime_error("Invalid tokenizer.json: missing model");

        auto& model = j["model"];

        if (model.value("type", "") != "WordPiece")
            throw std::runtime_error("Expected a WordPiece tokenizer");
        if (!model.contains("vocab") || !model["vocab"].is_object())
            throw std::runtime_error("Invalid tokenizer.json: model.vocab must be an object");
    }

    void parse_model_config(const nlohmann::json& j) {
        auto& model = j["model"];
        mUnkToken = model.value("unk_token", "[UNK]");
        mContinuingPrefix = model.value("continuing_subword_prefix", "##");
        if (model.contains("max_input_chars_per_word")) {
            const auto& limit = model.at("max_input_chars_per_word");
            if (!limit.is_number_unsigned() || limit == 0 ||
                limit.get<std::uint64_t>() > std::numeric_limits<std::int32_t>::max())
                throw std::runtime_error("Invalid WordPiece input length limit");
            mMaxCharsPerWord = limit.get<std::int32_t>();
        }
    }

    void parse_vocab(const nlohmann::json& j) {
        auto& vocab_obj = j["model"]["vocab"];
        size_t vocab_size = vocab_obj.size();
        mIdToToken.resize(vocab_size);

        for (const auto& [token, id] : vocab_obj.items()) {
            if (token.empty() || !id.is_number_unsigned() || id.get<std::uint64_t>() >= vocab_size)
                throw std::runtime_error("WordPiece vocabulary id is out of range");
            const auto token_id = id.get<std::int32_t>();
            if (!mIdToToken[token_id].empty())
                throw std::runtime_error("Duplicate WordPiece vocabulary id");
            mIdToToken[token_id] = token;
            mTokenToId[token] = token_id;
        }
    }

    void parse_normalizer(const nlohmann::json& j) {
        if (!j.contains("normalizer") || j["normalizer"].is_null())
            return;
        auto& norm = j["normalizer"];
        if (norm.value("type", "") != "BertNormalizer")
            throw std::runtime_error("Expected a BertNormalizer");

        mNormConfig.clean_text = norm.value("clean_text", true);
        mNormConfig.handle_chinese_chars = norm.value("handle_chinese_chars", true);
        mNormConfig.lowercase = norm.value("lowercase", false);
        if (norm.contains("strip_accents") && !norm["strip_accents"].is_null()) {
            mNormConfig.strip_accents_flag = norm["strip_accents"].get<bool>();
            mNormConfig.strip_accents_set = true;
        }
    }

    void parse_added_tokens(const nlohmann::json& j) {
        if (!j.contains("added_tokens"))
            return;
        for (auto& tok : j["added_tokens"]) {
            std::string content = tok.at("content").get<std::string>();
            const auto& encoded_id = tok.at("id");
            if (!encoded_id.is_number_unsigned() ||
                encoded_id.get<std::uint64_t>() >= mIdToToken.size())
                throw std::runtime_error("Added token id is outside the WordPiece vocabulary");
            const auto id = encoded_id.get<std::int32_t>();
            if (mIdToToken[id] != content)
                throw std::runtime_error("Added token id disagrees with the WordPiece vocabulary");

            if (tok.value("special", false)) {
                mSpecialIds.insert(id);
                // BERT's raw special tokens must bypass lowercasing and punctuation splitting.
                if (id >= 0 && !content.empty() && !tok.value("normalized", false) &&
                    !tok.value("single_word", false))
                    mRawSpecialIds.push_back(id);
            }
        }
    }

    void resolve_special_ids() {
        auto find_id = [this](const std::string& token) -> int32_t {
            auto it = mTokenToId.find(token);
            return it != mTokenToId.end() ? it->second : -1;
        };

        mUnkId = find_id(mUnkToken);

        // All special tokens (for general use)
        if (mUnkId >= 0)
            mSpecialIds.insert(mUnkId);
    }

    // Extract ID from a post_processor cls/sep array: ["<token>", id]
    int32_t extract_pp_id(const nlohmann::json& pp, const char* key) const {
        if (!pp.contains(key))
            return -1;
        const auto& entry = pp.at(key);
        if (!entry.is_array() || entry.size() != 2 || !entry[1].is_number_unsigned() ||
            entry[1].get<std::uint64_t>() >= mIdToToken.size())
            throw std::runtime_error("Invalid WordPiece post-processor token id");
        const auto id = entry[1].get<std::int32_t>();
        if (entry[0] != mIdToToken[id])
            throw std::runtime_error("WordPiece post-processor token disagrees with vocabulary");
        return id;
    }

    // Try to find CLS/SEP from post_processor (BERT, RoBERTa, Template styles)
    void parse_cls_sep_from_post_processor(const nlohmann::json& j) {
        if (!j.contains("post_processor") || j["post_processor"].is_null())
            return;
        auto& pp = j["post_processor"];
        std::string pp_type = pp.value("type", "");
        // All known styles use the same cls/sep array format
        if (pp_type == "TemplateProcessing" || pp_type == "BertProcessing" ||
            pp_type == "RobertaProcessing") {
            mClsId = extract_pp_id(pp, "cls");
            mSepId = extract_pp_id(pp, "sep");
        }
    }

    // Resolve remaining special token IDs and build skip sets
    void resolve_pad_mask_and_skip_sets() {
        auto find_id = [this](const std::string& a, const std::string& b) -> int32_t {
            auto it = mTokenToId.find(a);
            if (it != mTokenToId.end())
                return it->second;
            it = mTokenToId.find(b);
            return it != mTokenToId.end() ? it->second : -1;
        };

        if (mClsId < 0)
            mClsId = find_id("[CLS]", "<s>");
        if (mSepId < 0)
            mSepId = find_id("[SEP]", "</s>");
        mPadId = find_id("[PAD]", "<pad>");
        mMaskId = find_id("[MASK]", "<mask>");

        for (int32_t id : {mClsId, mSepId, mPadId}) {
            if (id >= 0) {
                mSpecialIds.insert(id);
                mDecodeSkipIds.insert(id);
            }
        }
        if (mMaskId >= 0)
            mSpecialIds.insert(mMaskId);
    }

    void parse_post_processor(const nlohmann::json& j) {
        parse_cls_sep_from_post_processor(j);
        resolve_pad_mask_and_skip_sets();
    }

    // ─── Data members ───

    std::vector<std::string> mIdToToken;
    std::unordered_map<std::string, int32_t> mTokenToId;
    std::unordered_set<int32_t> mSpecialIds;
    std::vector<int32_t> mRawSpecialIds;
    std::unordered_set<int32_t> mDecodeSkipIds; // tokens to filter during decode

    std::string mUnkToken = "[UNK]";
    std::string mContinuingPrefix = "##";
    std::string mDecoderPrefix = "##";
    bool mDecoderCleanup = true;
    int32_t mMaxCharsPerWord = 100;
    bool mAddSpecialTokens = true;

    BertNormalizerConfig mNormConfig;

    int32_t mClsId = -1;
    int32_t mSepId = -1;
    int32_t mPadId = -1;
    int32_t mMaskId = -1;
    int32_t mUnkId = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateMMGroundingDinoTokenizer(const char* tokenizer_json_data,
                                                           std::size_t tokenizer_json_size,
                                                           bool add_special_tokens) {
    return WordPieceTokenizer::Create(tokenizer_json_data, tokenizer_json_size, add_special_tokens);
}

} // namespace trtmc

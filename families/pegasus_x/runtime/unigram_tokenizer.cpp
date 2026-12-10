/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pegasus_x/runtime/bundle_json.h"
#include "families/pegasus_x/runtime/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/ubrk.h>
#include <unicode/utext.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::pegasus_x {
namespace {

// ─── UTF-8 helpers ───

// Return the byte length of the UTF-8 codepoint starting at s[pos].
inline size_t utf8_char_len(const std::string& s, size_t pos) {
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80)
        return 1;
    if ((c & 0xE0) == 0xC0)
        return 2;
    if ((c & 0xF0) == 0xE0)
        return 3;
    if ((c & 0xF8) == 0xF0)
        return 4;
    return 1;
}

class PrecompiledNormalizer {
  public:
    explicit PrecompiledNormalizer(const std::string& encoded) {
        const auto bytes = decode_base64(encoded);
        if (bytes.size() <= 4)
            throw std::runtime_error("Invalid Precompiled charsmap header");
        const size_t trie_bytes = read_u32(bytes, 0);
        if (trie_bytes < 1024 || trie_bytes % 1024 != 0 || trie_bytes >= bytes.size() - 4)
            throw std::runtime_error("Invalid Precompiled charsmap trie size");
        mUnits.reserve(trie_bytes / 4);
        for (size_t pos = 4; pos < 4 + trie_bytes; pos += 4)
            mUnits.push_back(read_u32(bytes, pos));
        mReplacements.assign(bytes.begin() + 4 + trie_bytes, bytes.end());
        if (mReplacements.back() != '\0')
            throw std::runtime_error("Invalid Precompiled charsmap string pool");
        if (label(mUnits[0]) != 0 || (mUnits[0] & 256) != 0 || offset(mUnits[0]) == 0)
            throw std::runtime_error("Invalid Precompiled charsmap root");
        for (size_t i = 0; i < mUnits.size(); ++i) {
            const auto unit = mUnits[i];
            if (label(unit) <= 255) {
                const auto child = i ^ offset(unit);
                if ((child | 255) >= mUnits.size())
                    throw std::runtime_error("Invalid Precompiled charsmap trie offset");
                if ((unit & 256) != 0 && (mUnits[child] & 0x80000000U) == 0)
                    throw std::runtime_error("Invalid Precompiled charsmap leaf");
            } else if ((unit & 0x7fffffffU) >= mReplacements.size()) {
                throw std::runtime_error("Invalid Precompiled charsmap replacement offset");
            }
        }
    }

    std::string normalize(const std::string& text) const {
        if (text.empty())
            return {};
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<UText, decltype(&utext_close)> input(
            utext_openUTF8(nullptr, text.data(), static_cast<std::int64_t>(text.size()), &status),
            utext_close);
        std::unique_ptr<UBreakIterator, decltype(&ubrk_close)> boundaries(
            ubrk_open(UBRK_CHARACTER, "", nullptr, 0, &status), ubrk_close);
        if (U_FAILURE(status) || !input || !boundaries)
            throw std::runtime_error("Could not initialize PEGASUS-X text segmentation");
        ubrk_setUText(boundaries.get(), input.get(), &status);
        if (U_FAILURE(status))
            throw std::runtime_error("Could not segment PEGASUS-X source text");

        std::string result;
        result.reserve(text.size());
        auto start = ubrk_first(boundaries.get());
        for (auto end = ubrk_next(boundaries.get()); end != UBRK_DONE;
             start = end, end = ubrk_next(boundaries.get())) {
            const auto grapheme = std::string_view(text).substr(start, end - start);
            if (grapheme.size() < 6) {
                if (const auto* replacement = lookup(grapheme)) {
                    result += replacement;
                    continue;
                }
            }
            for (auto cursor = start; cursor < end;) {
                const auto length = utf8_char_len(text, cursor);
                const auto scalar = std::string_view(text).substr(cursor, length);
                if (const auto* replacement = lookup(scalar))
                    result += replacement;
                else
                    result.append(scalar);
                cursor += static_cast<std::int32_t>(length);
            }
        }
        return result;
    }

  private:
    const char* lookup(std::string_view text) const {
        auto node = offset(mUnits[0]);
        for (auto character : text) {
            const auto byte = static_cast<unsigned char>(character);
            if (byte == 0)
                break;
            node ^= byte;
            const auto unit = mUnits[node];
            if (label(unit) != byte)
                break;
            node ^= offset(unit);
            if ((unit & 256) != 0)
                return mReplacements.data() + (mUnits[node] & 0x7fffffffU);
        }
        return nullptr;
    }

    static uint32_t label(uint32_t unit) { return unit & 0x800000ffU; }
    static uint32_t offset(uint32_t unit) { return (unit >> 10) << ((unit & 512) >> 6); }

    static uint32_t read_u32(const std::vector<unsigned char>& bytes, size_t pos) {
        return uint32_t(bytes[pos]) | (uint32_t(bytes[pos + 1]) << 8) |
               (uint32_t(bytes[pos + 2]) << 16) | (uint32_t(bytes[pos + 3]) << 24);
    }

    static std::vector<unsigned char> decode_base64(const std::string& encoded) {
        const std::string alphabet =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        if (encoded.empty() || encoded.size() % 4 != 0)
            throw std::runtime_error("Invalid Precompiled charsmap base64 length");
        std::vector<unsigned char> bytes;
        bytes.reserve(encoded.size() / 4 * 3);
        for (size_t i = 0; i < encoded.size(); i += 4) {
            uint32_t value = 0;
            size_t padding = 0;
            for (size_t j = 0; j < 4; ++j) {
                const auto character = encoded[i + j];
                value <<= 6;
                if (character == '=') {
                    if (i + 4 != encoded.size() || j < 2)
                        throw std::runtime_error("Invalid Precompiled charsmap base64 padding");
                    ++padding;
                } else {
                    const auto digit = alphabet.find(character);
                    if (padding != 0 || digit == std::string::npos)
                        throw std::runtime_error("Invalid Precompiled charsmap base64 character");
                    value |= static_cast<uint32_t>(digit);
                }
            }
            if ((padding == 1 && (value & 255) != 0) || (padding == 2 && (value & 65535) != 0))
                throw std::runtime_error("Invalid Precompiled charsmap base64 trailing bits");
            bytes.push_back(static_cast<unsigned char>(value >> 16));
            if (padding < 2)
                bytes.push_back(static_cast<unsigned char>(value >> 8));
            if (padding == 0)
                bytes.push_back(static_cast<unsigned char>(value));
        }
        return bytes;
    }

    std::vector<uint32_t> mUnits;
    std::string mReplacements;
};

static const std::string kMetaspaceChar = "\xe2\x96\x81"; // ▁ U+2581

bool is_space(std::string_view codepoint) {
    if (codepoint.size() == 1) {
        const auto c = codepoint.front();
        return c == ' ' || (c >= '\t' && c <= '\r');
    }
    // Unicode White_Space as used by the checkpoint's WhitespaceSplit stage.
    if (codepoint == "\xc2\x85" || codepoint == "\xc2\xa0" || codepoint == "\xe1\x9a\x80" ||
        codepoint == "\xe2\x80\xa8" || codepoint == "\xe2\x80\xa9" || codepoint == "\xe2\x80\xaf" ||
        codepoint == "\xe2\x81\x9f" || codepoint == "\xe3\x80\x80")
        return true;
    return codepoint.size() == 3 && codepoint.substr(0, 2) == "\xe2\x80" &&
           static_cast<unsigned char>(codepoint.back()) >= 0x80 &&
           static_cast<unsigned char>(codepoint.back()) <= 0x8a;
}

std::vector<std::string> whitespace_split(const std::string& text) {
    std::vector<std::string> words;
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size();) {
        const auto length = std::min(utf8_char_len(text, i), text.size() - i);
        const auto next = i + length;
        if (is_space(std::string_view(text).substr(i, length))) {
            if (i > start)
                words.emplace_back(text.substr(start, i - start));
            start = next;
        }
        i = next;
    }
    if (start < text.size())
        words.emplace_back(text.substr(start));
    return words;
}

struct TrieNode {
    std::unordered_map<char, int> children;
    int token_id = -1; // -1 = not a token end
    double score = 0.0;
};

class Trie {
  public:
    Trie() { mNodes.emplace_back(); } // root node

    void insert(const std::string& token, int id, double score) {
        int node = 0;
        for (char c : token) {
            auto it = mNodes[node].children.find(c);
            if (it == mNodes[node].children.end()) {
                int next = static_cast<int>(mNodes.size());
                mNodes.emplace_back();
                mNodes[node].children[c] = next;
                node = next;
            } else {
                node = it->second;
            }
        }
        mNodes[node].token_id = id;
        mNodes[node].score = score;
    }

    // Find all tokens that match a prefix of text starting at offset.
    // Returns vector of (token_id, byte_length, score).
    struct Match {
        int token_id;
        size_t length;
        double score;
    };

    void find_prefixes(const std::string& text, size_t offset, std::vector<Match>& out) const {
        out.clear();
        int node = 0;
        for (size_t i = offset; i < text.size(); ++i) {
            char c = text[i];
            auto it = mNodes[node].children.find(c);
            if (it == mNodes[node].children.end())
                break;
            node = it->second;
            if (mNodes[node].token_id >= 0) {
                out.push_back({mNodes[node].token_id, i - offset + 1, mNodes[node].score});
            }
        }
    }

  private:
    std::vector<TrieNode> mNodes;
};

// ─── Viterbi algorithm for Unigram tokenization ───

struct ViterbiNode {
    double score;
    int token_id;
    size_t prev_pos; // byte position of previous node
};

std::vector<int32_t> viterbi_encode(const std::string& text, const Trie& trie, int32_t unk_id,
                                    double unk_score) {
    if (text.empty())
        return {};

    size_t n = text.size();
    // best[i] = best path score to reach byte position i
    std::vector<ViterbiNode> best(n + 1, {-std::numeric_limits<double>::infinity(), -1, 0});
    best[0].score = 0.0f;

    std::vector<Trie::Match> matches;

    for (size_t i = 0; i < n; ++i) {
        if (best[i].score == -std::numeric_limits<double>::infinity())
            continue;

        trie.find_prefixes(text, i, matches);

        for (const auto& m : matches) {
            size_t end = i + m.length;
            double new_score = best[i].score + m.score;
            if (new_score > best[end].score) {
                best[end].score = new_score;
                best[end].token_id = m.token_id;
                best[end].prev_pos = i;
            }
        }

        // Advance by one UTF-8 codepoint after emitting UNK.
        const size_t end = i + std::min(utf8_char_len(text, i), n - i);
        const double new_score = best[i].score + unk_score;
        if (new_score > best[end].score &&
            std::none_of(matches.begin(), matches.end(),
                         [&](auto m) { return m.length == end - i; })) {
            best[end].score = new_score;
            best[end].token_id = unk_id;
            best[end].prev_pos = i;
        }
    }

    // Backtrack to find the best path
    std::vector<int32_t> ids;
    size_t pos = n;
    while (pos > 0) {
        if (best[pos].token_id < 0) {
            // Unreachable after emitting UNK.
            ids.push_back(unk_id);
            break;
        }
        const auto id = best[pos].token_id;
        if (id != unk_id || ids.empty() || ids.back() != unk_id)
            ids.push_back(id);
        pos = best[pos].prev_pos;
    }

    std::reverse(ids.begin(), ids.end());
    return ids;
}

// ─── UnigramTokenizer ───

class UnigramTokenizer final : public ITokenizer {
  public:
    static std::unique_ptr<UnigramTokenizer> Create(const char* json_data, std::size_t json_size,
                                                    int32_t vocab_size, bool add_special_tokens) {
        auto tok = std::unique_ptr<UnigramTokenizer>(new UnigramTokenizer());
        tok->mAddSpecialTokens = add_special_tokens;
        tok->parse_tokenizer_json(json_data, json_size, vocab_size);
        return tok;
    }

    std::vector<int32_t> encode(const std::string& text) const override {
        if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
            throw std::invalid_argument("PEGASUS-X text exceeds the UTF-8 indexing limit");
        const auto size = static_cast<std::int32_t>(text.size());
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
        for (std::int32_t pos = 0; pos < size;) {
            UChar32 scalar;
            U8_NEXT(bytes, pos, size, scalar);
            if (scalar < 0)
                throw std::invalid_argument("PEGASUS-X source text must be valid UTF-8");
        }

        std::vector<int32_t> ids;
        size_t start = 0;
        for (size_t pos = 0; pos < text.size(); ++pos) {
            if (text[pos] != '<')
                continue;
            const auto remaining = std::string_view(text).substr(pos);
            const auto match =
                std::find_if(mAddedMatches.begin(), mAddedMatches.end(), [&](const auto& token) {
                    return remaining.substr(0, token.first.size()) == token.first;
                });
            if (match == mAddedMatches.end())
                continue;
            encode_plain(text.substr(start, pos - start), ids);
            ids.push_back(match->second);
            start = pos + match->first.size();
            pos = start - 1;
        }
        encode_plain(text.substr(start), ids);
        if (mAddSpecialTokens)
            ids.push_back(mEosId);
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string result;
        bool first = true;
        for (int32_t id : ids) {
            if (mDecodeSkipIds.count(id) != 0)
                continue;
            const auto token = token_for_id(id);
            for (std::size_t pos = 0; pos < token.size();) {
                if (token.compare(pos, kMetaspaceChar.size(), kMetaspaceChar) == 0) {
                    if (!first)
                        result += ' ';
                    pos += kMetaspaceChar.size();
                } else {
                    result += token[pos++];
                }
            }
            first = false;
        }
        return result;
    }

    int32_t id_for_token(std::string_view token) const override {
        auto it = mTokenToId.find(std::string(token));
        return it != mTokenToId.end() ? it->second : -1;
    }

    std::string token_for_id(int32_t id) const override {
        if (const auto added = mAddedTokens.find(id); added != mAddedTokens.end())
            return added->second;
        if (id >= 0 && static_cast<size_t>(id) < mIdToToken.size()) {
            return mIdToToken[id];
        }
        return "";
    }

  private:
    UnigramTokenizer() = default;

    void encode_plain(const std::string& text, std::vector<int32_t>& ids) const {
        const auto normalized = mPrecompiled->normalize(text);
        for (const auto& word : whitespace_split(normalized)) {
            const auto piece = word.compare(0, kMetaspaceChar.size(), kMetaspaceChar) == 0
                                   ? word
                                   : kMetaspaceChar + word;
            std::size_t start = 0;
            while (start < piece.size()) {
                const auto next = piece.find(kMetaspaceChar, start + kMetaspaceChar.size());
                const auto part =
                    piece.substr(start, next == std::string::npos ? next : next - start);
                const auto part_ids = viterbi_encode(part, mTrie, mUnkId, mUnkScore);
                ids.insert(ids.end(), part_ids.begin(), part_ids.end());
                if (next == std::string::npos)
                    break;
                start = next;
            }
        }
    }

    void parse_tokenizer_json(const char* json_data, std::size_t json_size, int32_t vocab_size) {
        const auto json = parse_bundle_json({json_data, json_size});
        validate_model(json);
        parse_vocab(json, vocab_size);
        parse_normalizer(json);
        parse_pre_tokenizer(json);
        parse_added_tokens(json, vocab_size);
        parse_post_processor(json);
        build_trie();
    }

    static void validate_model(const nlohmann::json& j) {
        if (!j.contains("model"))
            throw std::runtime_error("Invalid tokenizer.json: missing model");

        auto& model = j["model"];

        if (model.value("type", "") != "Unigram" || model.value("byte_fallback", false) ||
            !model.contains("vocab") || !model["vocab"].is_array())
            throw std::runtime_error("Invalid tokenizer.json: model.vocab must be an array");
    }

    void parse_vocab(const nlohmann::json& j, int32_t vocab_size) {
        auto& vocab = j["model"]["vocab"];
        if (vocab_size <= 0 || vocab.empty() ||
            vocab.size() != static_cast<std::size_t>(vocab_size))
            throw std::runtime_error(
                "PEGASUS-X Unigram vocabulary exceeds the model vocabulary or is empty");
        const auto unk_id = j["model"].at("unk_id");
        if (!unk_id.is_number_integer() || unk_id.get<uint64_t>() >= vocab.size())
            throw std::runtime_error(
                "PEGASUS-X Unigram unk_id is outside the tokenizer vocabulary");
        mUnkId = unk_id.get<int32_t>();
        mIdToToken.resize(vocab.size());

        for (size_t i = 0; i < vocab.size(); ++i) {
            auto& entry = vocab[i];
            if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string() ||
                !entry[1].is_number())
                throw std::runtime_error("Invalid PEGASUS-X Unigram vocabulary row " +
                                         std::to_string(i));
            std::string token = entry[0].get<std::string>();
            const auto score = entry[1].get<double>();
            if (!std::isfinite(score))
                throw std::runtime_error("Invalid PEGASUS-X Unigram score at row " +
                                         std::to_string(i));

            mIdToToken[i] = token;
            mTokenToId[token] = static_cast<int32_t>(i);
            mScores.push_back(score);
        }

        // UNK score: must be worse than ANY real vocab token for Viterbi
        mUnkScore = *std::min_element(mScores.begin(), mScores.end()) - 10.0;
    }

    void build_trie() {
        for (size_t i = 0; i < mIdToToken.size(); ++i) {
            const auto& token = mIdToToken[i];
            if (!token.empty()) {
                mTrie.insert(token, static_cast<int>(i), mScores[i]);
            }
        }
    }

    void parse_normalizer(const nlohmann::json& json) {
        const auto& spec = json.at("normalizer");
        const auto& steps = spec.at("normalizers");
        if (spec.at("type") != "Sequence" || steps.size() != 2 ||
            steps.at(0).at("type") != "Precompiled" || steps.at(1).at("type") != "Replace" ||
            steps.at(1).at("pattern").at("Regex") != " {2,}" || steps.at(1).at("content") != " ")
            throw std::invalid_argument("Invalid PEGASUS-X normalization pipeline");
        mPrecompiled =
            std::make_unique<PrecompiledNormalizer>(steps.at(0).at("precompiled_charsmap"));
    }

    static bool is_metaspace(const nlohmann::json& spec) {
        return spec.at("type") == "Metaspace" && spec.at("replacement") == kMetaspaceChar &&
               spec.value("prepend_scheme", std::string("always")) == "always" &&
               spec.value("add_prefix_space", true) && spec.value("split", true);
    }

    static void parse_pre_tokenizer(const nlohmann::json& json) {
        const auto& spec = json.at("pre_tokenizer");
        const auto& steps = spec.at("pretokenizers");
        if (spec.at("type") != "Sequence" || steps.size() != 2 ||
            steps.at(0).at("type") != "WhitespaceSplit" || !is_metaspace(steps.at(1)) ||
            !is_metaspace(json.at("decoder")))
            throw std::invalid_argument("Invalid PEGASUS-X whitespace or metaspace pipeline");
    }

    void parse_added_tokens(const nlohmann::json& j, int32_t vocab_size) {
        for (const auto& token : j.at("added_tokens")) {
            const auto& id = token.at("id");
            if (!id.is_number_integer() || id.get<uint64_t>() >= static_cast<uint64_t>(vocab_size))
                throw std::runtime_error("PEGASUS-X added token ID is outside the vocabulary");
            const auto token_id = id.get<int32_t>();
            const auto content = token.at("content").get<std::string>();
            if (content.empty() || content.front() != '<' || token.value("single_word", false) ||
                token.value("normalized", true) || token.value("lstrip", false) ||
                token.value("rstrip", false) || !token.value("special", false))
                throw std::invalid_argument("Unsupported PEGASUS-X added token");
            const auto existing = mTokenToId.find(content);
            if (existing == mTokenToId.end() || existing->second != token_id ||
                !mAddedTokens.emplace(token_id, content).second)
                throw std::invalid_argument("Inconsistent PEGASUS-X added token");
            mAddedMatches.emplace_back(content, token_id);
            mDecodeSkipIds.insert(token_id);
        }
        std::sort(mAddedMatches.begin(), mAddedMatches.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    void parse_post_processor(const nlohmann::json& json) {
        const auto& spec = json.at("post_processor");
        const auto& frame = spec.at("single");
        if (spec.at("type") != "TemplateProcessing" || frame.size() != 2 ||
            frame.at(0).at("Sequence").at("id") != "A" ||
            frame.at(1).at("SpecialToken").at("id") != "</s>")
            throw std::invalid_argument("Invalid PEGASUS-X EOS framing");
        mEosId = id_for_token("</s>");
        if (mDecodeSkipIds.count(mEosId) == 0 ||
            spec.at("special_tokens").at("</s>").at("ids") != nlohmann::json::array({mEosId}))
            throw std::invalid_argument("Inconsistent PEGASUS-X EOS token");
    }

    // ─── Data members ───

    std::vector<std::string> mIdToToken;
    std::unordered_map<int32_t, std::string> mAddedTokens;
    std::vector<double> mScores;
    std::unordered_map<std::string, int32_t> mTokenToId;
    std::unordered_set<int32_t> mDecodeSkipIds;
    std::vector<std::pair<std::string, int32_t>> mAddedMatches;
    Trie mTrie;

    int32_t mUnkId = 0;
    double mUnkScore = -100.0;
    bool mAddSpecialTokens = true;
    std::unique_ptr<PrecompiledNormalizer> mPrecompiled;
    int32_t mEosId = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* tokenizer_json_data,
                                                   std::size_t tokenizer_json_size,
                                                   int32_t vocab_size, bool add_special_tokens) {
    return UnigramTokenizer::Create(tokenizer_json_data, tokenizer_json_size, vocab_size,
                                    add_special_tokens);
}

} // namespace trtmc::pegasus_x

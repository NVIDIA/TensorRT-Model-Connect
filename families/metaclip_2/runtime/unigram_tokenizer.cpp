/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/metaclip_2/runtime/strict_json.h"
#include "families/metaclip_2/runtime/tokenizer.h"
#include "families/metaclip_2/runtime/unicode_grapheme.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::metaclip_2 {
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

constexpr std::size_t kMaxQueryBytes = 65'536;
constexpr std::size_t kMaxVocabulary = 901'629;

void validate_query(std::string_view text) {
    if (text.size() > kMaxQueryBytes)
        throw std::invalid_argument("MetaCLIP 2 queries may contain at most 65,536 bytes");
    for (std::size_t pos = 0; pos < text.size();) {
        const auto lead = static_cast<unsigned char>(text[pos]);
        if (lead < 0x80) {
            ++pos;
            continue;
        }
        std::size_t width;
        std::uint32_t codepoint;
        if (lead >= 0xc2 && lead <= 0xdf) {
            width = 2;
            codepoint = lead & 0x1f;
        } else if (lead >= 0xe0 && lead <= 0xef) {
            width = 3;
            codepoint = lead & 0x0f;
        } else if (lead >= 0xf0 && lead <= 0xf4) {
            width = 4;
            codepoint = lead & 0x07;
        } else {
            throw std::invalid_argument("MetaCLIP 2 query must be valid UTF-8");
        }
        if (width > text.size() - pos)
            throw std::invalid_argument("MetaCLIP 2 query contains truncated UTF-8");
        for (std::size_t i = 1; i < width; ++i) {
            const auto byte = static_cast<unsigned char>(text[pos + i]);
            if ((byte & 0xc0) != 0x80)
                throw std::invalid_argument("MetaCLIP 2 query must be valid UTF-8");
            codepoint = (codepoint << 6) | (byte & 0x3f);
        }
        const std::uint32_t minimum = width == 2 ? 0x80 : (width == 3 ? 0x800 : 0x10000);
        if (codepoint < minimum || codepoint > 0x10ffff ||
            (codepoint >= 0xd800 && codepoint <= 0xdfff))
            throw std::invalid_argument("MetaCLIP 2 query must be valid UTF-8");
        pos += width;
    }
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
        validate_replacements();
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
            } else {
                const auto replacement = unit & 0x7fffffffU;
                if (replacement >= mReplacements.size() ||
                    (static_cast<unsigned char>(mReplacements[replacement]) & 0xc0) == 0x80)
                    throw std::runtime_error("Invalid Precompiled charsmap replacement offset");
            }
        }
    }

    std::string normalize(const std::string& text) const {
        std::string result;
        result.reserve(text.size());
        for (size_t pos = 0; pos < text.size();) {
            const auto end = unicode::grapheme_end(text, pos);
            size_t replacement = 0;
            if (end - pos < 6 && transform(text, pos, end, replacement)) {
                result.append(mReplacements.data() + replacement);
                pos = end;
                continue;
            }
            while (pos < end) {
                const auto next = unicode::codepoint_end(text, pos);
                if (transform(text, pos, next, replacement))
                    result.append(mReplacements.data() + replacement);
                else
                    result.append(text, pos, next - pos);
                pos = next;
            }
        }
        return result;
    }

  private:
    bool transform(const std::string& text, size_t start, size_t end, size_t& replacement) const {
        size_t node = offset(mUnits[0]);
        for (size_t pos = start; pos < end; ++pos) {
            const auto byte = static_cast<unsigned char>(text[pos]);
            if (byte == 0)
                break;
            node ^= byte;
            const auto unit = mUnits[node];
            if (label(unit) != byte)
                break;
            node ^= offset(unit);
            if ((unit & 256) != 0) {
                replacement = mUnits[node] & 0x7fffffffU;
                return true;
            }
        }
        return false;
    }

    void validate_replacements() const {
        for (size_t pos = 0; pos < mReplacements.size();) {
            const auto first = static_cast<unsigned char>(mReplacements[pos]);
            const size_t length = first < 0x80                     ? 1
                                  : first >= 0xc2 && first <= 0xdf ? 2
                                  : first >= 0xe0 && first <= 0xef ? 3
                                  : first >= 0xf0 && first <= 0xf4 ? 4
                                                                   : 0;
            if (length == 0 || length > mReplacements.size() - pos)
                throw std::runtime_error("Invalid Precompiled replacement UTF-8");
            for (size_t i = 1; i < length; ++i) {
                if ((static_cast<unsigned char>(mReplacements[pos + i]) & 0xc0) != 0x80)
                    throw std::runtime_error("Invalid Precompiled replacement UTF-8");
            }
            const auto cp = unicode::codepoint(mReplacements, pos, pos + length);
            if ((length == 3 && cp < 0x800) || (length == 4 && cp < 0x10000) ||
                (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)
                throw std::runtime_error("Invalid Precompiled replacement UTF-8");
            pos += length;
        }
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

std::string collapse_spaces(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    for (const char byte : text) {
        if (byte != ' ' || result.empty() || result.back() != ' ')
            result.push_back(byte);
    }
    return result;
}

static const std::string kMetaspaceChar = "\xe2\x96\x81"; // ▁ U+2581

bool whitespace_at(const std::string& text, size_t pos) {
    const auto end = unicode::codepoint_end(text, pos);
    const auto cp = unicode::codepoint(text, pos, end);
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

std::string metaspace_pre_tokenize(const std::string& text) {
    std::string result;
    result.reserve(text.size() + 8);
    if (!text.empty() && text[0] != ' ' &&
        text.compare(0, kMetaspaceChar.size(), kMetaspaceChar) != 0) {
        result += kMetaspaceChar;
    }
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == ' ') {
            result += kMetaspaceChar;
        } else {
            result += text[i];
        }
    }
    return result;
}

// ─── Trie for efficient vocab prefix lookup ───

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
    best[0].score = 0.0;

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
        size_t char_len = utf8_char_len(text, i);
        size_t end = i + char_len;
        if (end <= n) {
            double new_score = best[i].score + unk_score;
            if (new_score > best[end].score) {
                best[end].score = new_score;
                best[end].token_id = unk_id;
                best[end].prev_pos = i;
            }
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
        if (best[pos].token_id != unk_id || ids.empty() || ids.back() != unk_id)
            ids.push_back(best[pos].token_id);
        pos = best[pos].prev_pos;
    }

    std::reverse(ids.begin(), ids.end());
    return ids;
}

// ─── UnigramTokenizer ───

class UnigramTokenizer final : public ITokenizer {
  public:
    static std::unique_ptr<UnigramTokenizer> Create(const char* json_data, std::size_t json_size,
                                                    bool add_special_tokens) {
        auto tok = std::unique_ptr<UnigramTokenizer>(new UnigramTokenizer());
        tok->mAddSpecialTokens = add_special_tokens;
        tok->parse_tokenizer_json(json_data, json_size);
        return tok;
    }

    std::vector<int32_t> encode(std::string_view text, std::size_t payload_limit) const override {
        validate_query(text);
        if (text.empty() || payload_limit == 0) {
            return mAddSpecialTokens ? make_special_frame({}) : std::vector<int32_t>{};
        }

        std::vector<int32_t> ids;
        for (const auto& raw : split_added_tokens(std::string(text), false)) {
            if (raw.id >= 0) {
                ids.push_back(raw.id);
                if (ids.size() == payload_limit)
                    return mAddSpecialTokens ? make_special_frame(ids) : ids;
                continue;
            }
            for (const auto& segment : split_added_tokens(normalize_text(raw.text), true)) {
                if (segment.id >= 0) {
                    ids.push_back(segment.id);
                    if (ids.size() == payload_limit)
                        return mAddSpecialTokens ? make_special_frame(ids) : ids;
                    continue;
                }
                const auto transformed = metaspace_pre_tokenize(segment.text);
                size_t pos = 0;
                while (pos < transformed.size()) {
                    const auto prefix =
                        transformed.compare(pos, kMetaspaceChar.size(), kMetaspaceChar) == 0
                            ? kMetaspaceChar.size()
                            : 0;
                    const auto end = transformed.find(kMetaspaceChar, pos + prefix);
                    const auto piece = transformed.substr(pos, end - pos);
                    auto word_ids = viterbi_encode(piece, mTrie, mUnkId, mUnkScore);
                    const auto count = std::min(word_ids.size(), payload_limit - ids.size());
                    ids.insert(ids.end(), word_ids.begin(), word_ids.begin() + count);
                    if (ids.size() == payload_limit)
                        return mAddSpecialTokens ? make_special_frame(ids) : ids;
                    pos = end == std::string::npos ? transformed.size() : end;
                }
            }
        }

        if (mAddSpecialTokens)
            ids = make_special_frame(ids);
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string result;
        for (int32_t id : ids) {
            if (mDecodeSkipIds.count(id))
                continue;
            std::string token = token_for_id(id);
            result += token;
        }
        // Remove metaspace characters and clean up
        return decode_metaspace(result);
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
    UnigramTokenizer() = default;

    struct AddedToken {
        std::string content;
        int32_t id;
        bool normalized, lstrip, rstrip;
    };

    struct Segment {
        std::string text;
        int32_t id;
    };

    struct NormalizerStep {
        enum class Type { Precompiled, CollapseSpaces };
        Type type;
        std::unique_ptr<PrecompiledNormalizer> precompiled;
    };

    std::string normalize_text(const std::string& text) const {
        std::string normalized = text;
        for (const auto& step : mNormalizerSteps) {
            if (step.type == NormalizerStep::Type::Precompiled)
                normalized = step.precompiled->normalize(normalized);
            else
                normalized = collapse_spaces(normalized);
        }
        return normalized;
    }

    const AddedToken* added_token_at(const std::string& text, size_t pos, bool normalized) const {
        const AddedToken* best = nullptr;
        for (const auto& token : mAddedTokens) {
            if (token.normalized == normalized &&
                (!best || token.content.size() > best->content.size()) &&
                text.compare(pos, token.content.size(), token.content) == 0) {
                best = &token;
            }
        }
        return best;
    }

    std::vector<Segment> split_added_tokens(const std::string& text, bool normalized) const {
        std::vector<Segment> segments;
        size_t pos = 0;
        size_t search_pos = 0;
        while (search_pos < text.size()) {
            const AddedToken* best = nullptr;
            size_t start = search_pos;
            for (; start < text.size(); ++start) {
                best = added_token_at(text, start, normalized);
                if (best)
                    break;
            }
            if (!best) {
                break;
            }
            search_pos = start + best->content.size();
            size_t content_end = start;
            if (best->lstrip) {
                content_end = pos;
                for (size_t cursor = pos; cursor < start;) {
                    const auto next = unicode::codepoint_end(text, cursor);
                    if (!whitespace_at(text, cursor))
                        content_end = next;
                    cursor = next;
                }
            }
            size_t stop = search_pos;
            if (best->rstrip) {
                while (stop < text.size() && whitespace_at(text, stop))
                    stop = unicode::codepoint_end(text, stop);
            }
            if (content_end > stop)
                throw std::runtime_error("Unigram added-token strip ranges overlap out of order");
            if (content_end > pos)
                segments.push_back({text.substr(pos, content_end - pos), -1});
            if (content_end < stop)
                segments.push_back({{}, best->id});
            pos = stop;
        }
        if (pos < text.size())
            segments.push_back({text.substr(pos), -1});
        return segments;
    }

    static std::string decode_metaspace(const std::string& text) {
        std::string result;
        size_t pos = 0;
        while (pos < text.size()) {
            if (pos + kMetaspaceChar.size() <= text.size() &&
                text.compare(pos, kMetaspaceChar.size(), kMetaspaceChar) == 0) {
                if (!result.empty())
                    result += ' ';
                pos += kMetaspaceChar.size();
            } else {
                result += text[pos];
                ++pos;
            }
        }
        return result;
    }

    std::vector<int32_t> make_special_frame(std::vector<int32_t> ids) const {
        std::vector<int32_t> result;
        if (mBosId >= 0)
            result.push_back(mBosId);
        result.insert(result.end(), ids.begin(), ids.end());
        if (mEosId >= 0)
            result.push_back(mEosId);
        return result;
    }

    // ─── JSON parsing ───

    void parse_tokenizer_json(const char* json_data, std::size_t json_size) {
        nlohmann::json j;
        try {
            j = parse_json(json_data, json_data + json_size);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Failed to parse tokenizer.json: ") + e.what());
        }

        for (const auto* setting : {"truncation", "padding"}) {
            const auto spec = j.find(setting);
            if (spec != j.end() && !spec->is_null() &&
                (!spec->is_object() || spec->value("direction", "Right") != "Right"))
                throw std::runtime_error(
                    "MetaCLIP 2 requires right-sided token padding and truncation");
        }
        validate_model(j);
        parse_vocab(j);
        build_trie();
        parse_normalizer(j);
        parse_pre_tokenizer(j);
        parse_added_tokens(j);
        parse_post_processor(j);
    }

    static void validate_model(const nlohmann::json& j) {
        if (!j.contains("model"))
            throw std::runtime_error("Invalid tokenizer.json: missing model");

        auto& model = j["model"];

        if (model.value("type", "") != "Unigram" || model.value("byte_fallback", false) ||
            !model.contains("vocab") || !model["vocab"].is_array() || model["vocab"].empty() ||
            model["vocab"].size() > kMaxVocabulary)
            throw std::runtime_error("MetaCLIP 2 requires a bounded Unigram vocabulary");
    }

    void parse_vocab(const nlohmann::json& j) {
        auto& vocab = j["model"]["vocab"];
        mIdToToken.resize(vocab.size());
        const auto& unknown = j["model"].at("unk_id");
        if (!unknown.is_number_unsigned() || unknown.get<std::uint64_t>() != 3 || vocab.size() <= 3)
            throw std::runtime_error("MetaCLIP 2 requires unknown token ID 3");
        mUnkId = unknown.get<int32_t>();

        for (size_t i = 0; i < vocab.size(); ++i) {
            const auto& entry = vocab[i];
            if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string() ||
                !entry[1].is_number())
                throw std::runtime_error("invalid MetaCLIP 2 vocabulary entry shape");
            std::string token = entry[0].get<std::string>();
            double score = entry[1].get<double>();

            if (token.empty() || !std::isfinite(score) ||
                !mTokenToId.emplace(token, static_cast<int32_t>(i)).second)
                throw std::runtime_error("Invalid or duplicate MetaCLIP 2 vocabulary entry");
            mIdToToken[i] = std::move(token);
            mScores.push_back(score);
        }

        if (mIdToToken[mUnkId] != "<unk>")
            throw std::runtime_error("MetaCLIP 2 requires <unk> at token ID 3");

        // UNK score: must be worse than ANY real vocab token for Viterbi
        double min_score = 0.0;
        for (double s : mScores) {
            if (s < min_score)
                min_score = s;
        }
        mUnkScore = min_score - 10.0;
    }

    void build_trie() {
        for (size_t i = 0; i < mIdToToken.size(); ++i) {
            const auto& token = mIdToToken[i];
            if (!token.empty()) {
                mTrie.insert(token, static_cast<int>(i), mScores[i]);
            }
        }
    }

    void apply_normalizer_config(const nlohmann::json& norm) {
        const std::string ntype = norm.value("type", "");
        if (ntype == "Precompiled") {
            if (!norm.contains("precompiled_charsmap") ||
                !norm.at("precompiled_charsmap").is_string())
                throw std::runtime_error("Precompiled normalizer requires precompiled_charsmap");
            mNormalizerSteps.push_back(
                {NormalizerStep::Type::Precompiled,
                 std::make_unique<PrecompiledNormalizer>(norm.at("precompiled_charsmap"))});
            return;
        }
        if (ntype == "Replace" && norm.at("pattern") == nlohmann::json{{"Regex", " {2,}"}} &&
            norm.at("content") == " ") {
            mNormalizerSteps.push_back({NormalizerStep::Type::CollapseSpaces, nullptr});
            return;
        }
        throw std::runtime_error("Unsupported MetaCLIP 2 tokenizer normalizer: " + ntype);
    }

    void parse_normalizer(const nlohmann::json& j) {
        if (!j.contains("normalizer") || j["normalizer"].is_null())
            return;
        const auto& norm = j["normalizer"];
        if (norm.value("type", "") == "Sequence" && norm.contains("normalizers")) {
            for (const auto& sub : norm["normalizers"])
                apply_normalizer_config(sub);
            return;
        }
        apply_normalizer_config(norm);
    }

    void parse_metaspace(const nlohmann::json& spec) {
        if (spec.value("replacement", kMetaspaceChar) != kMetaspaceChar ||
            spec.value("prepend_scheme", std::string("always")) != "always" ||
            !spec.value("add_prefix_space", true) || !spec.value("split", true))
            throw std::runtime_error("Unsupported MetaCLIP 2 Metaspace options");
    }

    void parse_pre_tokenizer(const nlohmann::json& j) {
        const auto& spec = j.at("pre_tokenizer");
        if (!spec.is_object() || spec.value("type", "") != "Metaspace")
            throw std::runtime_error("MetaCLIP 2 requires Metaspace pre-tokenization");
        parse_metaspace(spec);
    }

    void parse_added_tokens(const nlohmann::json& j) {
        if (!j.contains("added_tokens"))
            return;
        std::unordered_set<std::int32_t> seen;
        for (const auto& token : j.at("added_tokens")) {
            const auto& id_field = token.at("id");
            if (!id_field.is_number_unsigned() ||
                id_field.get<std::uint64_t>() >= mIdToToken.size())
                throw std::runtime_error("Added MetaCLIP 2 token ID is outside the vocabulary");
            const auto id = id_field.get<std::int32_t>();
            const auto content = token.at("content").get<std::string>();
            if (content != mIdToToken[id] || !seen.insert(id).second)
                throw std::runtime_error("Added MetaCLIP 2 token conflicts with the vocabulary");
            if (token.value("single_word", false))
                throw std::runtime_error("Unigram single_word added tokens are not supported");
            const bool normalized = token.value("normalized", !token.value("special", false));
            auto pattern = normalized ? normalize_text(content) : content;
            if (pattern.empty())
                throw std::runtime_error("Unigram added token normalizes to an empty string");
            mAddedTokens.push_back({std::move(pattern), id, normalized,
                                    token.value("lstrip", false), token.value("rstrip", false)});
        }
    }

    void parse_post_processor(const nlohmann::json& j) {
        const auto& processor = j.at("post_processor");
        static const auto frame = nlohmann::json::parse(R"([
            {"SpecialToken":{"id":"<s>","type_id":0}},
            {"Sequence":{"id":"A","type_id":0}},
            {"SpecialToken":{"id":"</s>","type_id":0}}
        ])");
        static const auto special = nlohmann::json::parse(R"({
            "<s>":{"id":"<s>","ids":[0],"tokens":["<s>"]},
            "</s>":{"id":"</s>","ids":[2],"tokens":["</s>"]}
        })");
        if (!processor.is_object() || processor.value("type", "") != "TemplateProcessing" ||
            processor.at("single") != frame || processor.at("special_tokens") != special)
            throw std::runtime_error("Unsupported MetaCLIP 2 single-sequence token template");
        if (id_for_token("<s>") != 0 || id_for_token("<pad>") != 1 || id_for_token("</s>") != 2)
            throw std::runtime_error("MetaCLIP 2 vocabulary has unexpected special token IDs");
        mBosId = 0;
        mEosId = 2;
        mDecodeSkipIds.insert({0, 1, 2});
    }

    // ─── Data members ───

    std::vector<std::string> mIdToToken;
    std::vector<double> mScores;
    std::unordered_map<std::string, int32_t> mTokenToId;
    std::unordered_set<int32_t> mDecodeSkipIds;
    std::vector<AddedToken> mAddedTokens;
    Trie mTrie;

    int32_t mUnkId = 0;
    double mUnkScore = -100.0;
    bool mAddSpecialTokens = true;
    std::vector<NormalizerStep> mNormalizerSteps;

    int32_t mBosId = -1;
    int32_t mEosId = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* tokenizer_json_data,
                                                   std::size_t tokenizer_json_size,
                                                   bool add_special_tokens) {
    return UnigramTokenizer::Create(tokenizer_json_data, tokenizer_json_size, add_special_tokens);
}

} // namespace trtmc::metaclip_2

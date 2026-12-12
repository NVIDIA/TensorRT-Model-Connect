/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/videoprism/runtime/frontend.h"
#include "families/videoprism/runtime/strict_json.h"
#include "families/videoprism/runtime/unicode_grapheme.h"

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

namespace trtmc::videoprism {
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

constexpr std::size_t kMaxQueryBytes = 4096;
constexpr std::size_t kEmbeddingVocabulary = 32000;
constexpr std::size_t kTokenizerVocabulary = 32100;

void validate_query(std::string_view text) {
    if (text.size() > kMaxQueryBytes)
        throw std::invalid_argument("VideoPrism queries may contain at most 4,096 bytes");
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
            throw std::invalid_argument("VideoPrism query must be valid UTF-8");
        }
        if (width > text.size() - pos)
            throw std::invalid_argument("VideoPrism query contains truncated UTF-8");
        for (std::size_t i = 1; i < width; ++i) {
            const auto byte = static_cast<unsigned char>(text[pos + i]);
            if ((byte & 0xc0) != 0x80)
                throw std::invalid_argument("VideoPrism query must be valid UTF-8");
            codepoint = (codepoint << 6) | (byte & 0x3f);
        }
        const std::uint32_t minimum = width == 2 ? 0x80 : (width == 3 ? 0x800 : 0x10000);
        if (codepoint < minimum || codepoint > 0x10ffff ||
            (codepoint >= 0xd800 && codepoint <= 0xdfff))
            throw std::invalid_argument("VideoPrism query must be valid UTF-8");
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

static const std::string kMetaspaceChar = "\xe2\x96\x81"; // ▁ U+2581

bool whitespace_at(const std::string& text, size_t pos) {
    const auto end = unicode::codepoint_end(text, pos);
    const auto cp = unicode::codepoint(text, pos, end);
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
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
        if (end <= n && std::none_of(matches.begin(), matches.end(), [char_len](const auto& match) {
                return match.length == char_len;
            })) {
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

} // namespace

struct Tokenizer::Data {
    explicit Data(std::string_view json) {
        if (json.empty() || json.size() > kMaxTokenizerBytes)
            throw std::invalid_argument("VideoPrism tokenizer size is invalid");
        const auto spec = parse_json(json.begin(), json.end());
        const auto& model = spec.at("model");
        const auto& vocab = model.at("vocab");
        if (model.value("type", "") != "Unigram" || !model.at("unk_id").is_number_unsigned() ||
            model.at("unk_id") != 2 || model.value("byte_fallback", false) || !vocab.is_array() ||
            vocab.size() != kTokenizerVocabulary)
            throw std::invalid_argument(
                "VideoPrism tokenizer requires its 32,100-token Unigram model");
        const auto& padding = spec.at("padding");
        if (padding.at("direction") != "Right" || !padding.at("pad_id").is_number_unsigned() ||
            padding.at("pad_id") != 0 || !padding.at("strategy").at("Fixed").is_number_unsigned() ||
            padding.at("strategy").at("Fixed") != kTokens || !spec.at("truncation").is_null() ||
            !spec.at("post_processor").is_null())
            throw std::invalid_argument("Unexpected VideoPrism tokenizer padding or token framing");

        const auto& pre = spec.at("pre_tokenizer");
        const auto& sequence = pre.at("pretokenizers");
        if (pre.at("type") != "Sequence" || !sequence.is_array() || sequence.size() != 2 ||
            sequence[0].at("type") != "WhitespaceSplit" || sequence[1].at("type") != "Metaspace" ||
            sequence[1].at("replacement") != kMetaspaceChar ||
            sequence[1].at("prepend_scheme") != "always" || sequence[1].at("split") != true)
            throw std::invalid_argument("Unexpected VideoPrism pre-tokenization settings");

        const auto& norm = spec.at("normalizer");
        if (norm.at("type") != "Precompiled")
            throw std::invalid_argument("VideoPrism requires the Precompiled normalizer");
        normalizer = std::make_unique<PrecompiledNormalizer>(norm.at("precompiled_charsmap"));

        std::unordered_set<std::string> names;
        double minimum_score = std::numeric_limits<double>::infinity();
        for (std::size_t id = 0; id < vocab.size(); ++id) {
            const auto& entry = vocab[id];
            if (!entry.is_array() || entry.size() != 2 || !entry[1].is_number())
                throw std::invalid_argument("Invalid VideoPrism vocabulary entry");
            const auto token = entry[0].get<std::string>();
            const auto score = entry[1].get<double>();
            if (token.empty() || !std::isfinite(score) || !names.insert(token).second)
                throw std::invalid_argument("Invalid or duplicate VideoPrism vocabulary entry");
            if (id < kEmbeddingVocabulary)
                trie.insert(token, static_cast<int>(id), score);
            minimum_score = std::min(minimum_score, score);
        }
        unknown_score = minimum_score - 10;
        const auto& added = spec.at("added_tokens");
        if (!added.is_array() || added.size() > 128)
            throw std::invalid_argument("Invalid VideoPrism special token list");
        for (const auto& token : added) {
            const auto& encoded_id = token.at("id");
            if (!encoded_id.is_number_unsigned() || encoded_id >= kTokenizerVocabulary)
                throw std::invalid_argument("Invalid VideoPrism special token ID");
            const auto id = encoded_id.get<std::int32_t>();
            const auto value = token.at("content").get<std::string>();
            if (value.empty() || value.front() != '<' || token.at("normalized") != false ||
                token.at("single_word") != false || token.at("lstrip") != false ||
                token.at("rstrip") != false || token.at("special") != true ||
                (vocab[id][0] != value) || !special.emplace(value, id).second)
                throw std::invalid_argument("Invalid VideoPrism special token");
        }
    }

    void tokenize_chunk(std::string_view raw, std::vector<std::int32_t>& ids) const {
        const auto text = normalizer->normalize(std::string(raw));
        for (std::size_t pos = 0; pos < text.size() && ids.size() < kTokens;) {
            if (whitespace_at(text, pos)) {
                pos = unicode::codepoint_end(text, pos);
                continue;
            }
            const auto start = pos;
            do {
                pos = unicode::codepoint_end(text, pos);
            } while (pos < text.size() && !whitespace_at(text, pos));
            auto word = text.substr(start, pos - start);
            if (word.compare(0, kMetaspaceChar.size(), kMetaspaceChar) != 0)
                word.insert(0, kMetaspaceChar);
            for (std::size_t part = 0; part < word.size() && ids.size() < kTokens;) {
                const auto search =
                    part + (word.compare(part, kMetaspaceChar.size(), kMetaspaceChar) == 0
                                ? kMetaspaceChar.size()
                                : 0);
                const auto end = word.find(kMetaspaceChar, search);
                const auto pieces =
                    viterbi_encode(word.substr(part, end - part), trie, 2, unknown_score);
                ids.insert(ids.end(), pieces.begin(),
                           pieces.begin() + std::min(pieces.size(), kTokens - ids.size()));
                part = end == std::string::npos ? word.size() : end;
            }
        }
    }

    std::unique_ptr<PrecompiledNormalizer> normalizer;
    Trie trie;
    double unknown_score{};
    std::unordered_map<std::string, std::int32_t> special;
};

Tokenizer::Tokenizer(std::string_view json) : data_(std::make_unique<Data>(json)) {}

Tokenizer::~Tokenizer() = default;

TextInput Tokenizer::encode(std::string_view text) const {
    validate_query(text);
    std::vector<std::int32_t> ids;
    std::size_t previous = 0;
    for (std::size_t position = 0; position < text.size() && ids.size() < kTokens;) {
        std::string_view match;
        std::int32_t special_id{};
        if (text[position] == '<') {
            for (const auto& [token, id] : data_->special) {
                if (token.size() > match.size() &&
                    text.compare(position, token.size(), token) == 0) {
                    match = token;
                    special_id = id;
                }
            }
        }
        if (match.empty()) {
            ++position;
            continue;
        }
        data_->tokenize_chunk(text.substr(previous, position - previous), ids);
        if (ids.size() < kTokens) {
            if (special_id >= static_cast<std::int32_t>(kEmbeddingVocabulary))
                throw std::invalid_argument("VideoPrism special token has no model embedding");
            ids.push_back(special_id);
        }
        position += match.size();
        previous = position;
    }
    data_->tokenize_chunk(text.substr(previous), ids);

    TextInput result;
    std::copy(ids.begin(), ids.end(), result.ids.begin());
    std::fill(result.padding.begin() + ids.size(), result.padding.end() - 1,
              std::numeric_limits<float>::lowest());
    return result;
}

} // namespace trtmc::videoprism

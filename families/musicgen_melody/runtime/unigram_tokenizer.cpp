/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/musicgen_melody/runtime/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::musicgen_melody {
namespace {

constexpr std::size_t kMaxVocabSize = 1'000'000;

bool is_continuation(unsigned char b) {
    return (b & 0xC0U) == 0x80U;
}

// Decode one UTF-8 scalar value, validating continuation bytes, overlong forms,
// surrogates, and Unicode range. Malformed bytes advance by exactly 1 byte and
// yield U+FFFD without consuming valid following characters.
std::pair<char32_t, std::size_t> decode_utf8(const std::string& s, std::size_t pos) {
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80U)
        return {static_cast<char32_t>(c0), 1};
    if (c0 >= 0xC2U && c0 <= 0xDFU && pos + 1 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if (is_continuation(c1)) {
            const char32_t cp =
                (static_cast<char32_t>(c0 & 0x1FU) << 6) | static_cast<char32_t>(c1 & 0x3FU);
            return {cp, 2};
        }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && pos + 2 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if (is_continuation(c1) && is_continuation(c2)) {
            const char32_t cp = (static_cast<char32_t>(c0 & 0x0FU) << 12) |
                                (static_cast<char32_t>(c1 & 0x3FU) << 6) |
                                static_cast<char32_t>(c2 & 0x3FU);
            if (cp >= 0x800U && !(cp >= 0xD800U && cp <= 0xDFFFU))
                return {cp, 3};
        }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && pos + 3 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
        if (is_continuation(c1) && is_continuation(c2) && is_continuation(c3)) {
            const char32_t cp = (static_cast<char32_t>(c0 & 0x07U) << 18) |
                                (static_cast<char32_t>(c1 & 0x3FU) << 12) |
                                (static_cast<char32_t>(c2 & 0x3FU) << 6) |
                                static_cast<char32_t>(c3 & 0x3FU);
            if (cp >= 0x10000U && cp <= 0x10FFFFU)
                return {cp, 4};
        }
    }
    return {0xFFFDU, 1};
}

inline char32_t utf8_to_char32(const std::string& s, std::size_t& pos) {
    const auto [cp, len] = decode_utf8(s, pos);
    pos += len;
    return cp;
}

inline std::size_t utf8_char_len(const std::string& s, std::size_t pos) {
    return decode_utf8(s, pos).second;
}

inline std::string char32_to_utf8(char32_t cp) {
    std::string r;
    if (cp <= 0x7FU) {
        r.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        r.push_back(static_cast<char>(0xC0U | ((cp >> 6) & 0x1FU)));
        r.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        r.push_back(static_cast<char>(0xE0U | ((cp >> 12) & 0x0FU)));
        r.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        r.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0x10FFFFU) {
        r.push_back(static_cast<char>(0xF0U | ((cp >> 18) & 0x07U)));
        r.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        r.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        r.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return r;
}

std::int32_t require_int32(const nlohmann::json& value, std::int64_t min_val, std::int64_t max_val,
                           const char* label) {
    if (!value.is_number_integer())
        throw std::runtime_error(std::string("Invalid tokenizer integer field: ") + label);
    if (value.is_number_unsigned()) {
        const auto u = value.get<std::uint64_t>();
        if (min_val > 0 && u < static_cast<std::uint64_t>(min_val))
            throw std::runtime_error(std::string("Tokenizer field below range: ") + label);
        if (max_val < 0 || u > static_cast<std::uint64_t>(max_val))
            throw std::runtime_error(std::string("Tokenizer field above range: ") + label);
        return static_cast<std::int32_t>(u);
    }
    const auto v = value.get<std::int64_t>();
    if (v < min_val || v > max_val)
        throw std::runtime_error(std::string("Tokenizer field out of range: ") + label);
    return static_cast<std::int32_t>(v);
}

bool require_bool_field(const nlohmann::json& obj, const char* key, bool default_val) {
    auto it = obj.find(key);
    if (it == obj.end())
        return default_val;
    if (!it->is_boolean())
        throw std::runtime_error(std::string("Invalid tokenizer boolean field: ") + key);
    return it->get<bool>();
}

std::string require_string_field(const nlohmann::json& obj, const char* key,
                                 const std::string& default_val) {
    auto it = obj.find(key);
    if (it == obj.end())
        return default_val;
    if (!it->is_string())
        throw std::runtime_error(std::string("Invalid tokenizer string field: ") + key);
    return it->get<std::string>();
}

class PrecompiledNormalizer {
  public:
    static constexpr std::size_t kMaxEncodedBytes = 16 * 1024 * 1024;
    static constexpr std::size_t kDefaultMaxOutputBytes = 4 * 1024 * 1024;

    void load(const std::string& encoded) {
        if (encoded.empty() || encoded.size() > kMaxEncodedBytes || encoded.size() % 4 == 1)
            throw std::runtime_error("Invalid MusicGen Melody normalization base64 length");
        const std::string alphabet =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::vector<unsigned char> bytes;
        bytes.reserve((encoded.size() * 3) / 4);
        std::uint32_t value = 0;
        int bits = 0;
        bool seen_pad = false;
        std::size_t pad_count = 0;
        for (const unsigned char byte : encoded) {
            if (byte == '=') {
                seen_pad = true;
                ++pad_count;
                if (pad_count > 2)
                    throw std::runtime_error("Invalid MusicGen Melody normalization base64 pad");
                continue;
            }
            if (seen_pad)
                throw std::runtime_error("Trailing data after base64 padding in normalizer");
            const auto digit = alphabet.find(byte);
            if (digit == std::string::npos)
                throw std::runtime_error("Invalid MusicGen Melody normalization base64");
            value = (value << 6) | static_cast<std::uint32_t>(digit);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                bytes.push_back(static_cast<unsigned char>(value >> bits));
            }
        }
        const auto word = [&](std::size_t offset) -> std::uint32_t {
            if (offset + 4 > bytes.size())
                throw std::runtime_error("Truncated MusicGen Melody normalization map");
            return std::uint32_t(bytes[offset]) | (std::uint32_t(bytes[offset + 1]) << 8) |
                   (std::uint32_t(bytes[offset + 2]) << 16) |
                   (std::uint32_t(bytes[offset + 3]) << 24);
        };
        const auto size = word(0);
        if (size == 0 || size % 4 != 0 || size > bytes.size() - 4)
            throw std::runtime_error("Invalid MusicGen Melody normalization trie size");
        units_.clear();
        units_.reserve(size / 4);
        for (std::size_t pos = 4; pos < size + 4; pos += 4)
            units_.push_back(word(pos));
        pool_.assign(reinterpret_cast<const char*>(bytes.data() + size + 4),
                     bytes.size() - size - 4);
    }

    std::string normalize(const std::string& text,
                          std::size_t max_output_bytes = kDefaultMaxOutputBytes) const {
        if (units_.empty())
            throw std::runtime_error("MusicGen Melody normalization map is missing");
        if (text.size() > max_output_bytes)
            throw std::invalid_argument("Prompt exceeds normalized output byte budget");
        std::string output;
        output.reserve(text.size());
        for (std::size_t pos = 0; pos < text.size();) {
            const std::size_t cluster_end = next_grapheme_end(text, pos);
            const std::size_t cluster_len = cluster_end - pos;
            if (cluster_len < 6) {
                std::size_t replacement = 0;
                if (lookup_first_prefix(text, pos, cluster_end, replacement) != 0) {
                    append_pool_string(output, replacement, max_output_bytes);
                    pos = cluster_end;
                    continue;
                }
            }
            // Clusters of 6+ bytes (or unmatched clusters) normalize one scalar at a time,
            // matching HuggingFace spm_precompiled's Precompiled::transform.
            for (std::size_t sp = pos; sp < cluster_end;) {
                const auto [cp, char_len] = decode_utf8(text, sp);
                std::size_t replacement = 0;
                if (lookup_first_prefix(text, sp, sp + char_len, replacement) != 0) {
                    append_pool_string(output, replacement, max_output_bytes);
                } else {
                    const std::string scalar = char32_to_utf8(cp);
                    if (scalar.size() > max_output_bytes - output.size())
                        throw std::invalid_argument("Normalized prompt exceeds byte budget");
                    output += scalar;
                }
                sp += char_len;
            }
            pos = cluster_end;
        }
        return output;
    }

  private:
    static bool is_grapheme_extend(char32_t cp) {
        return cp == 0x200CU || cp == 0x200DU || (cp >= 0x0300U && cp <= 0x036FU) ||
               (cp >= 0x0483U && cp <= 0x0489U) || (cp >= 0x0591U && cp <= 0x05BDU) ||
               cp == 0x05BFU || cp == 0x05C1U || cp == 0x05C2U || cp == 0x05C4U || cp == 0x05C5U ||
               cp == 0x05C7U || (cp >= 0x0610U && cp <= 0x061AU) ||
               (cp >= 0x064BU && cp <= 0x065FU) || cp == 0x0670U ||
               (cp >= 0x06D6U && cp <= 0x06DCU) || (cp >= 0x06DFU && cp <= 0x06E4U) ||
               cp == 0x06E7U || cp == 0x06E8U || (cp >= 0x06EAU && cp <= 0x06EDU) ||
               (cp >= 0x1AB0U && cp <= 0x1AFFU) || (cp >= 0x1DC0U && cp <= 0x1DFFU) ||
               (cp >= 0x20D0U && cp <= 0x20FFU) || (cp >= 0xFE00U && cp <= 0xFE0FU) ||
               (cp >= 0xFE20U && cp <= 0xFE2FU);
    }

    static std::size_t next_grapheme_end(const std::string& text, std::size_t pos) {
        const auto [first_cp, first_len] = decode_utf8(text, pos);
        (void)first_cp;
        std::size_t end = pos + first_len;
        while (end < text.size()) {
            const auto [cp, len] = decode_utf8(text, end);
            if (!is_grapheme_extend(cp))
                break;
            end += len;
        }
        return end;
    }

    std::size_t lookup_first_prefix(const std::string& text, std::size_t start, std::size_t limit,
                                    std::size_t& replacement) const {
        std::size_t node = offset(units_[0]);
        for (std::size_t i = start; i < limit; ++i) {
            node ^= static_cast<unsigned char>(text[i]);
            if (node >= units_.size())
                break;
            const auto unit = units_[node];
            if ((unit & 0x800000ffU) != static_cast<unsigned char>(text[i]))
                break;
            node ^= offset(unit);
            if (node >= units_.size())
                throw std::runtime_error("Invalid MusicGen Melody normalization trie offset");
            if (unit & 0x100U) {
                replacement = units_[node] & 0x7fffffffU;
                return i - start + 1;
            }
        }
        return 0;
    }

    void append_pool_string(std::string& output, std::size_t replacement,
                            std::size_t max_output_bytes) const {
        const auto end = pool_.find('\0', replacement);
        if (replacement >= pool_.size() || end == std::string::npos)
            throw std::runtime_error("Invalid MusicGen Melody normalization string offset");
        const std::size_t add_len = end - replacement;
        if (add_len > max_output_bytes - output.size())
            throw std::invalid_argument("Normalized prompt exceeds byte budget");
        output.append(pool_, replacement, add_len);
    }

    static std::uint32_t offset(std::uint32_t unit) {
        return (unit >> 10) << ((unit & 0x200U) >> 6);
    }
    std::vector<std::uint32_t> units_;
    std::string pool_;
};

static const std::string kMetaspaceChar = "\xe2\x96\x81";

std::vector<std::string> whitespace_split(const std::string& text) {
    std::vector<std::string> words;
    std::size_t pos = 0, start = std::string::npos;
    while (pos < text.size()) {
        const auto before = pos;
        const auto cp = utf8_to_char32(text, pos);
        const bool space = (cp >= 0x09U && cp <= 0x0DU) || cp == 0x20U || cp == 0x85U ||
                           cp == 0xA0U || cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) ||
                           cp == 0x2028U || cp == 0x2029U || cp == 0x202FU || cp == 0x205FU ||
                           cp == 0x3000U;
        if (space && start != std::string::npos) {
            words.push_back(text.substr(start, before - start));
            start = std::string::npos;
        } else if (!space && start == std::string::npos) {
            start = before;
        }
    }
    if (start != std::string::npos)
        words.push_back(text.substr(start));
    return words;
}

struct TrieNode {
    std::unordered_map<char, int> children;
    int token_id = -1;
    double score = 0.0;
};

class Trie {
  public:
    Trie() { mNodes.emplace_back(); }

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

    struct Match {
        int token_id;
        std::size_t length;
        double score;
    };

    void find_prefixes(const std::string& text, std::size_t offset, std::vector<Match>& out) const {
        out.clear();
        int node = 0;
        for (std::size_t i = offset; i < text.size(); ++i) {
            auto it = mNodes[node].children.find(text[i]);
            if (it == mNodes[node].children.end())
                break;
            node = it->second;
            if (mNodes[node].token_id >= 0)
                out.push_back({mNodes[node].token_id, i - offset + 1, mNodes[node].score});
        }
    }

  private:
    std::vector<TrieNode> mNodes;
};

struct ViterbiNode {
    double score;
    int token_id;
    std::size_t prev_pos;
};

std::vector<std::int32_t> viterbi_encode(const std::string& text, const Trie& trie,
                                         std::int32_t unk_id, double unk_score) {
    if (text.empty())
        return {};
    const std::size_t n = text.size();
    std::vector<ViterbiNode> best(n + 1, {-std::numeric_limits<double>::infinity(), -1, 0});
    best[0].score = 0.0;

    std::vector<Trie::Match> matches;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(best[i].score))
            continue;
        trie.find_prefixes(text, i, matches);
        for (const auto& m : matches) {
            const std::size_t end = i + m.length;
            const double new_score = best[i].score + m.score;
            if (new_score > best[end].score) {
                best[end].score = new_score;
                best[end].token_id = m.token_id;
                best[end].prev_pos = i;
            }
        }
        const std::size_t char_len = utf8_char_len(text, i);
        const std::size_t end = i + char_len;
        if (end <= n) {
            const double new_score = best[i].score + unk_score;
            if (new_score > best[end].score) {
                best[end].score = new_score;
                best[end].token_id = unk_id;
                best[end].prev_pos = i;
            }
        }
    }

    std::vector<std::int32_t> ids;
    std::size_t pos = n;
    while (pos > 0) {
        if (best[pos].token_id < 0) {
            ids.push_back(unk_id);
            break;
        }
        ids.push_back(best[pos].token_id);
        pos = best[pos].prev_pos;
    }
    std::reverse(ids.begin(), ids.end());
    ids.erase(std::unique(
                  ids.begin(), ids.end(),
                  [unk_id](std::int32_t a, std::int32_t b) { return a == unk_id && b == unk_id; }),
              ids.end());
    return ids;
}

class UnigramTokenizer final : public ITokenizer {
  public:
    static std::unique_ptr<UnigramTokenizer> Create(const char* json_data, std::size_t json_size,
                                                    bool add_special_tokens) {
        auto tok = std::unique_ptr<UnigramTokenizer>(new UnigramTokenizer());
        tok->mAddSpecialTokens = add_special_tokens;
        tok->parse_tokenizer_json(json_data, json_size);
        return tok;
    }

    std::vector<std::int32_t> encode(const std::string& text) const override {
        return encode_impl(text, 0);
    }

    std::vector<std::int32_t> encode_bounded(const std::string& text,
                                             std::size_t max_tokens) const override {
        if (max_tokens == 0)
            throw std::invalid_argument("max_tokens must be positive");
        constexpr std::size_t kMaxBytesPerToken = 256;
        if (text.size() > max_tokens * kMaxBytesPerToken)
            throw std::invalid_argument("Prompt exceeds maximum byte budget for token limit");
        return encode_impl(text, max_tokens);
    }

    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string result;
        for (std::int32_t id : ids)
            result += token_for_id(id);
        return decode_metaspace(result);
    }

    std::int32_t id_for_token(std::string_view token) const override {
        auto it = mTokenToId.find(std::string(token));
        return it != mTokenToId.end() ? it->second : -1;
    }

    std::string token_for_id(std::int32_t id) const override {
        if (id >= 0 && static_cast<std::size_t>(id) < mIdToToken.size())
            return mIdToToken[static_cast<std::size_t>(id)];
        return "";
    }

    std::size_t vocab_size() const override { return mIdToToken.size(); }

  private:
    UnigramTokenizer() = default;

    std::vector<std::int32_t> encode_impl(const std::string& text, std::size_t max_tokens) const {
        const std::size_t special_overhead =
            mAddSpecialTokens
                ? static_cast<std::size_t>((mBosId >= 0 ? 1 : 0) + (mEosId >= 0 ? 1 : 0))
                : 0;
        if (max_tokens > 0 && special_overhead > max_tokens)
            throw std::invalid_argument("Prompt token limit cannot fit required special tokens");
        const std::size_t content_budget = max_tokens > 0 ? max_tokens - special_overhead
                                                          : std::numeric_limits<std::size_t>::max();
        std::vector<std::int32_t> ids;
        if (max_tokens > 0)
            ids.reserve(content_budget);
        std::size_t position = 0;
        while (position < text.size()) {
            std::size_t next = text.size();
            const std::pair<std::string, std::int32_t>* match = nullptr;
            for (const auto& token : mAddedTokens) {
                const auto found = text.find(token.first, position);
                if (found < next || (found == next && match != nullptr &&
                                     token.first.size() > match->first.size())) {
                    next = found;
                    match = &token;
                }
            }
            append_plain_text(text.substr(position, next - position), ids, content_budget);
            if (match == nullptr)
                break;
            if (ids.size() >= content_budget)
                throw std::invalid_argument("Prompt exceeds maximum token budget");
            ids.push_back(match->second);
            position = next + match->first.size();
        }
        return mAddSpecialTokens ? make_special_frame(std::move(ids)) : ids;
    }

    void append_plain_text(const std::string& text, std::vector<std::int32_t>& ids,
                           std::size_t content_budget) const {
        const std::size_t norm_limit =
            content_budget == std::numeric_limits<std::size_t>::max()
                ? PrecompiledNormalizer::kDefaultMaxOutputBytes
                : std::min<std::size_t>(PrecompiledNormalizer::kDefaultMaxOutputBytes,
                                        std::max<std::size_t>(content_budget, 1) *
                                            std::size_t{256});
        const std::string normalized =
            mUsePrecompiled ? mNormalizer.normalize(text, norm_limit) : text;
        for (const auto& word : whitespace_split(normalized)) {
            if (ids.size() >= content_budget)
                throw std::invalid_argument("Prompt exceeds maximum token budget");
            const auto piece = word.rfind(kMetaspaceChar, 0) == 0 ? word : kMetaspaceChar + word;
            const auto word_ids = viterbi_encode(piece, mTrie, mUnkId, mUnkScore);
            if (word_ids.size() > content_budget - ids.size())
                throw std::invalid_argument("Prompt exceeds maximum token budget");
            ids.insert(ids.end(), word_ids.begin(), word_ids.end());
        }
    }

    static std::string decode_metaspace(const std::string& text) {
        std::string result;
        std::size_t pos = 0;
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

    std::vector<std::int32_t> make_special_frame(std::vector<std::int32_t> ids) const {
        std::vector<std::int32_t> result;
        if (mBosId >= 0)
            result.push_back(mBosId);
        result.insert(result.end(), ids.begin(), ids.end());
        if (mEosId >= 0)
            result.push_back(mEosId);
        return result;
    }

    struct DuplicateKeyChecker : nlohmann::json_sax<nlohmann::json> {
        std::vector<std::unordered_set<std::string>> scopes;
        bool duplicate = false;
        bool null() override { return true; }
        bool boolean(bool) override { return true; }
        bool number_integer(number_integer_t) override { return true; }
        bool number_unsigned(number_unsigned_t) override { return true; }
        bool number_float(number_float_t, const string_t&) override { return true; }
        bool string(string_t&) override { return true; }
        bool binary(binary_t&) override { return true; }
        bool start_object(std::size_t) override {
            scopes.emplace_back();
            return true;
        }
        bool key(string_t& val) override {
            if (!scopes.empty() && !scopes.back().insert(val).second) {
                duplicate = true;
                return false;
            }
            return true;
        }
        bool end_object() override {
            if (!scopes.empty())
                scopes.pop_back();
            return true;
        }
        bool start_array(std::size_t) override { return true; }
        bool end_array() override { return true; }
        bool parse_error(std::size_t, const std::string&,
                         const nlohmann::detail::exception&) override {
            return false;
        }
    };

    void parse_tokenizer_json(const char* json_data, std::size_t json_size) {
        if (json_data == nullptr || json_size == 0)
            throw std::runtime_error("Invalid tokenizer.json: empty buffer");
        if (std::find(json_data, json_data + json_size, '\0') != json_data + json_size)
            throw std::runtime_error("Invalid tokenizer.json: embedded NUL byte");
        DuplicateKeyChecker checker;
        if (!nlohmann::json::sax_parse(json_data, json_data + json_size, &checker)) {
            if (checker.duplicate)
                throw std::runtime_error("Invalid tokenizer.json: duplicate JSON object key");
            throw std::runtime_error("Failed to parse tokenizer.json");
        }
        nlohmann::json j;
        try {
            j = nlohmann::json::parse(json_data, json_data + json_size);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Failed to parse tokenizer.json: ") + e.what());
        }
        if (!j.is_object())
            throw std::runtime_error("Invalid tokenizer.json: root must be an object");
        validate_model(j);
        parse_vocab(j);
        build_trie();
        parse_normalizer(j);
        parse_pre_tokenizer(j);
        parse_added_tokens(j);
        parse_post_processor(j);
        resolve_special_ids();
    }

    static void validate_model(const nlohmann::json& j) {
        auto it = j.find("model");
        if (it == j.end() || !it->is_object())
            throw std::runtime_error("Invalid tokenizer.json: missing model object");
        const auto& model = *it;
        if (require_string_field(model, "type", "") != "Unigram")
            throw std::runtime_error("Invalid tokenizer.json: model.type must be Unigram");
        auto vit = model.find("vocab");
        if (vit == model.end() || !vit->is_array() || vit->empty() || vit->size() > kMaxVocabSize)
            throw std::runtime_error("Invalid tokenizer.json: invalid model.vocab");
    }

    void parse_vocab(const nlohmann::json& j) {
        const auto& model = j.at("model");
        const auto& vocab = model.at("vocab");
        const std::size_t n = vocab.size();
        mIdToToken.resize(n);
        mScores.reserve(n);
        if (model.contains("unk_id")) {
            mUnkId = require_int32(model.at("unk_id"), 0, static_cast<std::int64_t>(n - 1),
                                   "model.unk_id");
        } else {
            mUnkId = 0;
        }
        double min_score = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& entry = vocab[i];
            if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string() ||
                !entry[1].is_number())
                throw std::runtime_error("Invalid tokenizer.json: malformed vocab entry");
            const std::string token = entry[0].get<std::string>();
            const double score = entry[1].get<double>();
            if (!std::isfinite(score))
                throw std::runtime_error("Invalid tokenizer.json: non-finite vocab score");
            mIdToToken[i] = token;
            mTokenToId[token] = static_cast<std::int32_t>(i);
            mScores.push_back(score);
            if (score < min_score)
                min_score = score;
        }
        mUnkScore = min_score - 10.0;
    }

    void build_trie() {
        for (std::size_t i = 0; i < mIdToToken.size(); ++i) {
            if (!mIdToToken[i].empty())
                mTrie.insert(mIdToToken[i], static_cast<int>(i), mScores[i]);
        }
    }

    void apply_normalizer_config(const nlohmann::json& norm) {
        if (!norm.is_object())
            throw std::runtime_error("Invalid MusicGen Melody normalizer object");
        const std::string ntype = require_string_field(norm, "type", "");
        if (ntype == "Precompiled") {
            auto it = norm.find("precompiled_charsmap");
            if (it == norm.end() || !it->is_string())
                throw std::runtime_error("Missing precompiled_charsmap string");
            mUsePrecompiled = true;
            mNormalizer.load(it->get<std::string>());
            return;
        }
        throw std::runtime_error("Unsupported MusicGen Melody normalizer type: " + ntype);
    }

    void parse_normalizer(const nlohmann::json& j) {
        auto it = j.find("normalizer");
        if (it == j.end() || it->is_null())
            return;
        if (!it->is_object())
            throw std::runtime_error("Invalid MusicGen Melody normalizer");
        const auto& norm = *it;
        if (require_string_field(norm, "type", "") == "Sequence") {
            auto sit = norm.find("normalizers");
            if (sit == norm.end() || !sit->is_array() || sit->size() != 1)
                throw std::runtime_error("Unsupported MusicGen Melody normalizer sequence");
            apply_normalizer_config(sit->at(0));
            return;
        }
        apply_normalizer_config(norm);
    }

    void parse_pre_tokenizer(const nlohmann::json& j) {
        auto pit = j.find("pre_tokenizer");
        if (pit == j.end() || !pit->is_object() ||
            require_string_field(*pit, "type", "") != "Sequence")
            throw std::runtime_error("Unsupported MusicGen Melody pre-tokenizer type");
        auto sit = pit->find("pretokenizers");
        if (sit == pit->end() || !sit->is_array() || sit->size() != 2 || !(*sit)[0].is_object() ||
            !(*sit)[1].is_object() ||
            require_string_field((*sit)[0], "type", "") != "WhitespaceSplit" ||
            require_string_field((*sit)[1], "type", "") != "Metaspace")
            throw std::runtime_error("Unsupported MusicGen Melody pre-tokenizer sequence");
        const auto& metaspace = (*sit)[1];
        if (require_string_field(metaspace, "replacement", kMetaspaceChar) != kMetaspaceChar ||
            !require_bool_field(metaspace, "add_prefix_space", true) ||
            require_string_field(metaspace, "prepend_scheme", "always") != "always" ||
            !require_bool_field(metaspace, "split", true))
            throw std::runtime_error("Unsupported MusicGen Melody Metaspace settings");
    }

    void parse_added_tokens(const nlohmann::json& j) {
        auto ait = j.find("added_tokens");
        if (ait == j.end() || ait->is_null())
            return;
        if (!ait->is_array())
            throw std::runtime_error("Invalid tokenizer.json: added_tokens must be an array");
        const std::size_t base_count = mIdToToken.size();
        const std::int64_t max_allowed_id = static_cast<std::int64_t>(base_count + ait->size());
        std::unordered_set<std::int32_t> seen_ids;
        std::unordered_set<std::string> seen_content;
        std::vector<std::int32_t> extra_ids;
        std::vector<std::pair<std::string, std::int32_t>> parsed;
        parsed.reserve(ait->size());
        for (const auto& tok : *ait) {
            if (!tok.is_object())
                throw std::runtime_error("Invalid tokenizer.json: added_token must be object");
            for (const char* flag : {"lstrip", "rstrip", "normalized", "single_word"}) {
                if (require_bool_field(tok, flag, false))
                    throw std::runtime_error(
                        std::string("Unsupported MusicGen Melody added-token flag: ") + flag);
            }
            if (!tok.contains("id"))
                throw std::runtime_error("Invalid tokenizer.json: added_token missing id");
            const std::int32_t tok_id =
                require_int32(tok.at("id"), 0, max_allowed_id, "added_tokens.id");
            const std::string content = require_string_field(tok, "content", "");
            if (content.empty())
                throw std::runtime_error("Invalid tokenizer.json: empty added_token content");
            if (!seen_ids.insert(tok_id).second || !seen_content.insert(content).second)
                throw std::runtime_error("Invalid tokenizer.json: duplicate added_token");
            if (static_cast<std::size_t>(tok_id) >= base_count)
                extra_ids.push_back(tok_id);
            parsed.emplace_back(content, tok_id);
        }
        if (!extra_ids.empty()) {
            std::sort(extra_ids.begin(), extra_ids.end());
            for (std::size_t i = 0; i < extra_ids.size(); ++i) {
                if (static_cast<std::size_t>(extra_ids[i]) != base_count + i)
                    throw std::runtime_error(
                        "Invalid tokenizer.json: non-contiguous added_token IDs");
            }
            mIdToToken.resize(base_count + extra_ids.size());
            mScores.resize(base_count + extra_ids.size(), 0.0);
        }
        for (const auto& [content, tok_id] : parsed) {
            mIdToToken[static_cast<std::size_t>(tok_id)] = content;
            mTokenToId[content] = tok_id;
            mAddedTokens.emplace_back(content, tok_id);
        }
    }

    void extract_template_bos_eos(const nlohmann::json& pp) {
        auto sit = pp.find("single");
        if (sit == pp.end() || !sit->is_array())
            throw std::runtime_error("Invalid TemplateProcessing: missing single array");
        const auto st_map_it = pp.find("special_tokens");
        const bool has_st_map = st_map_it != pp.end() && !st_map_it->is_null();
        if (has_st_map && !st_map_it->is_object())
            throw std::runtime_error("Invalid TemplateProcessing: special_tokens must be object");
        int sequence_count = 0;
        for (const auto& item : *sit) {
            if (!item.is_object() || item.size() != 1)
                throw std::runtime_error("Invalid TemplateProcessing item");
            if (item.contains("Sequence")) {
                ++sequence_count;
                if (sequence_count > 1)
                    throw std::runtime_error(
                        "TemplateProcessing single may contain only one Sequence");
                continue;
            }
            if (item.contains("SpecialToken")) {
                const auto& st = item.at("SpecialToken");
                if (!st.is_object())
                    throw std::runtime_error("Invalid TemplateProcessing SpecialToken");
                const std::string tok_str = require_string_field(st, "id", "");
                std::int32_t resolved_id = -1;
                if (has_st_map) {
                    auto mit = st_map_it->find(tok_str);
                    if (mit == st_map_it->end() || !mit->is_object())
                        throw std::runtime_error(
                            "TemplateProcessing SpecialToken missing from special_tokens: " +
                            tok_str);
                    auto ids_it = mit->find("ids");
                    if (ids_it == mit->end() || !ids_it->is_array() || ids_it->size() != 1)
                        throw std::runtime_error(
                            "TemplateProcessing special_tokens entry must map to a single ID");
                    resolved_id = require_int32((*ids_it)[0], 0,
                                                static_cast<std::int64_t>(mIdToToken.size() - 1),
                                                "special_tokens.ids[0]");
                } else {
                    auto it = mTokenToId.find(tok_str);
                    if (it == mTokenToId.end())
                        throw std::runtime_error("Unknown TemplateProcessing SpecialToken: " +
                                                 tok_str);
                    resolved_id = it->second;
                }
                if (sequence_count == 0) {
                    if (mBosId >= 0)
                        throw std::runtime_error(
                            "TemplateProcessing allows at most one leading SpecialToken");
                    mBosId = resolved_id;
                } else {
                    if (mEosId >= 0)
                        throw std::runtime_error(
                            "TemplateProcessing allows at most one trailing SpecialToken");
                    mEosId = resolved_id;
                }
                continue;
            }
            throw std::runtime_error("Unsupported TemplateProcessing operation");
        }
        if (sequence_count != 1)
            throw std::runtime_error("TemplateProcessing single must contain exactly one Sequence");
    }

    std::int32_t extract_pp_id(const nlohmann::json& pp, const char* key) const {
        auto it = pp.find(key);
        if (it == pp.end() || !it->is_array() || it->size() < 2)
            throw std::runtime_error(std::string("Invalid RobertaProcessing field: ") + key);
        return require_int32((*it)[1], 0, static_cast<std::int64_t>(mIdToToken.size() - 1), key);
    }

    void parse_post_processor(const nlohmann::json& j) {
        auto pit = j.find("post_processor");
        if (pit == j.end() || pit->is_null())
            return;
        if (!pit->is_object())
            throw std::runtime_error("Invalid post_processor object");
        const auto& pp = *pit;
        const std::string ptype = require_string_field(pp, "type", "");
        if (ptype == "TemplateProcessing") {
            extract_template_bos_eos(pp);
        } else if (ptype == "RobertaProcessing") {
            mBosId = extract_pp_id(pp, "cls");
            mEosId = extract_pp_id(pp, "sep");
        } else {
            throw std::runtime_error("Unsupported MusicGen Melody post_processor type: " + ptype);
        }
    }

    void resolve_special_ids() {
        auto find_id = [this](const std::string& a, const std::string& b) -> std::int32_t {
            auto it = mTokenToId.find(a);
            if (it != mTokenToId.end())
                return it->second;
            it = mTokenToId.find(b);
            return it != mTokenToId.end() ? it->second : -1;
        };
        if (mBosId < 0)
            mBosId = find_id("<s>", "[CLS]");
        if (mEosId < 0)
            mEosId = find_id("</s>", "[SEP]");
    }

    std::vector<std::string> mIdToToken;
    std::vector<double> mScores;
    std::unordered_map<std::string, std::int32_t> mTokenToId;
    std::vector<std::pair<std::string, std::int32_t>> mAddedTokens;
    Trie mTrie;

    std::int32_t mUnkId = 0;
    double mUnkScore = -100.0;
    bool mAddSpecialTokens = true;
    bool mUsePrecompiled = false;
    PrecompiledNormalizer mNormalizer;

    std::int32_t mBosId = -1;
    std::int32_t mEosId = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* tokenizer_json_data,
                                                   std::size_t tokenizer_json_size,
                                                   bool add_special_tokens) {
    return UnigramTokenizer::Create(tokenizer_json_data, tokenizer_json_size, add_special_tokens);
}

} // namespace trtmc::musicgen_melody

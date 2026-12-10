/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/tokenizer.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::kandinsky {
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

size_t next_codepoint(const std::string& text, size_t offset) {
    return std::min(text.size(), offset + utf8_char_len(text, offset));
}

// ─── Metaspace Pre-tokenizer ───
// Replaces spaces with ▁ (U+2581) and optionally adds prefix space.

static const std::string kMetaspaceChar = "\xe2\x96\x81"; // ▁ U+2581

bool whitespace_at(const std::string& text, size_t pos) {
    auto offset = static_cast<int32_t>(pos);
    UChar32 cp = 0;
    U8_NEXT(reinterpret_cast<const std::uint8_t*>(text.data()), offset,
            static_cast<int32_t>(text.size()), cp);
    return cp >= 0 && u_isUWhiteSpace(cp);
}

std::vector<std::string> whitespace_split(const std::string& text) {
    std::vector<std::string> words;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && whitespace_at(text, i))
            i = next_codepoint(text, i);
        if (i >= text.size())
            break;
        size_t start = i;
        while (i < text.size() && !whitespace_at(text, i))
            i = next_codepoint(text, i);
        words.push_back(text.substr(start, i - start));
    }
    return words;
}

std::string metaspace_pre_tokenize(const std::string& text, bool add_prefix_space) {
    std::string result;
    result.reserve(text.size() + 8);
    if (add_prefix_space && !text.empty() && text[0] != ' ' &&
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

    std::vector<int32_t> encode(const std::string& text) const override {
        if (text.empty()) {
            return mAddSpecialTokens ? make_special_frame({}) : std::vector<int32_t>{};
        }

        std::vector<int32_t> ids;
        for (const auto& raw : split_added_tokens(text, false)) {
            if (raw.id >= 0) {
                ids.push_back(raw.id);
                continue;
            }
            for (const auto& segment : split_added_tokens(normalize_text(raw.text), true)) {
                if (segment.id >= 0) {
                    ids.push_back(segment.id);
                    continue;
                }
                const auto words = mWhitespaceSplit ? whitespace_split(segment.text)
                                                    : std::vector<std::string>{segment.text};
                for (const auto& word : words) {
                    const auto transformed = metaspace_pre_tokenize(word, mAddPrefixSpace);
                    size_t pos = 0;
                    while (pos < transformed.size()) {
                        const auto prefix =
                            transformed.compare(pos, kMetaspaceChar.size(), kMetaspaceChar) == 0
                                ? kMetaspaceChar.size()
                                : 0;
                        const auto end = mMetaspaceSplit
                                             ? transformed.find(kMetaspaceChar, pos + prefix)
                                             : std::string::npos;
                        const auto piece = transformed.substr(pos, end - pos);
                        auto word_ids = viterbi_encode(piece, mTrie, mUnkId, mUnkScore);
                        ids.insert(ids.end(), word_ids.begin(), word_ids.end());
                        pos = end == std::string::npos ? transformed.size() : end;
                    }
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

    static std::string normalize_text(std::string text) {
        size_t last = 0;
        for (size_t i = 0; i < text.size(); i = next_codepoint(text, i)) {
            if (!whitespace_at(text, i))
                last = next_codepoint(text, i);
        }
        text.resize(last);
        constexpr std::string_view pattern = " {2,}";
        for (size_t i = text.find(pattern); i != std::string::npos;
             i = text.find(pattern, i + kMetaspaceChar.size()))
            text.replace(i, pattern.size(), kMetaspaceChar);
        return text;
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
                    const auto next = next_codepoint(text, cursor);
                    if (!whitespace_at(text, cursor))
                        content_end = next;
                    cursor = next;
                }
            }
            size_t stop = search_pos;
            if (best->rstrip) {
                while (stop < text.size() && whitespace_at(text, stop))
                    stop = next_codepoint(text, stop);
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
            j = nlohmann::json::parse(json_data, json_data + json_size);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Failed to parse tokenizer.json: ") + e.what());
        }

        validate_model(j);
        parse_vocab(j);
        build_trie();
        parse_normalizer(j);
        parse_pre_tokenizer(j);
        parse_added_tokens(j);
        parse_post_processor(j);
        resolve_special_ids();
        if (id_for_token("<s>") != 0 || id_for_token("<pad>") != 1 || id_for_token("</s>") != 2)
            throw std::runtime_error("Kandinsky XLM-R special token IDs do not match the model");
    }

    static void validate_model(const nlohmann::json& j) {
        if (!j.contains("model"))
            throw std::runtime_error("Invalid tokenizer.json: missing model");

        auto& model = j["model"];

        if (model.at("type") != "Unigram" || model.at("byte_fallback") != false ||
            model.at("unk_id") != 3 || !model.at("vocab").is_array() ||
            model.at("vocab").size() != 250002)
            throw std::runtime_error("Invalid Kandinsky Unigram vocabulary profile");
    }

    void parse_vocab(const nlohmann::json& j) {
        auto& vocab = j["model"]["vocab"];
        mIdToToken.resize(vocab.size());
        mUnkId = j["model"].value("unk_id", 0);

        for (size_t i = 0; i < vocab.size(); ++i) {
            auto& entry = vocab[i];
            if (!entry.is_array() || entry.size() != 2 || !entry.at(0).is_string() ||
                !entry.at(1).is_number())
                throw std::runtime_error("Invalid Kandinsky Unigram vocabulary entry shape");
            std::string token = entry.at(0).get<std::string>();
            double score = entry.at(1).get<double>();

            if (token.empty() || !std::isfinite(score) ||
                !mTokenToId.emplace(token, static_cast<int32_t>(i)).second)
                throw std::runtime_error("Invalid Kandinsky Unigram vocabulary entry");
            mIdToToken[i] = std::move(token);
            mScores.push_back(score);
        }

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

    static void parse_normalizer(const nlohmann::json& j) {
        const nlohmann::json expected = {
            {"type", "Sequence"},
            {"normalizers", nlohmann::json::array(
                                {{{"type", "Strip"}, {"strip_left", false}, {"strip_right", true}},
                                 {{"type", "Replace"},
                                  {"pattern", {{"String", " {2,}"}}},
                                  {"content", kMetaspaceChar}}})},
        };
        if (j.at("normalizer") != expected)
            throw std::runtime_error("Unsupported Kandinsky XLM-R normalizer");
    }

    void parse_pre_tokenizer(const nlohmann::json& j) {
        const nlohmann::json expected = {
            {"type", "Sequence"},
            {"pretokenizers", nlohmann::json::array({{{"type", "WhitespaceSplit"}},
                                                     {{"type", "Metaspace"},
                                                      {"replacement", kMetaspaceChar},
                                                      {"prepend_scheme", "always"},
                                                      {"split", true}}})},
        };
        if (j.at("pre_tokenizer") != expected)
            throw std::runtime_error("Unsupported Kandinsky Unigram pre-tokenizer");
        mWhitespaceSplit = true;
    }

    void parse_added_tokens(const nlohmann::json& j) {
        int32_t previous = -1;
        for (const auto& tok : j.at("added_tokens")) {
            const auto& raw_id = tok.at("id");
            if (!raw_id.is_number_unsigned() || raw_id.get<std::uint64_t>() >= mIdToToken.size())
                throw std::runtime_error("Kandinsky Unigram added token ID is out of range");
            const auto id = raw_id.get<int32_t>();
            const auto content = tok.at("content").get<std::string>();
            if (id <= previous || id_for_token(content) != id || content.empty() ||
                tok.at("single_word") != false)
                throw std::runtime_error("Invalid Kandinsky Unigram added token");
            previous = id;
            const bool normalized = tok.at("normalized").get<bool>();
            auto pattern = normalized ? normalize_text(content) : content;
            if (pattern.empty())
                throw std::runtime_error(
                    "Kandinsky Unigram added token normalized to an empty string");
            mAddedTokens.push_back({std::move(pattern), id, normalized,
                                    tok.at("lstrip").get<bool>(), tok.at("rstrip").get<bool>()});
        }
    }

    // Extract BOS/EOS from TemplateProcessing "single" array
    void extract_template_bos_eos(const nlohmann::json& pp) {
        if (!pp.contains("single") || !pp["single"].is_array())
            return;
        bool seen_sequence = false;
        for (auto& item : pp["single"]) {
            if (item.contains("Sequence")) {
                seen_sequence = true;
                continue;
            }
            if (!item.contains("SpecialToken"))
                continue;
            std::string tok_str = item["SpecialToken"].value("id", "");
            auto it = mTokenToId.find(tok_str);
            if (it == mTokenToId.end())
                continue;
            if (!seen_sequence && mBosId < 0)
                mBosId = it->second;
            else
                mEosId = it->second;
        }
    }

    // Extract BOS/EOS from RobertaProcessing cls/sep arrays
    static int32_t extract_pp_id(const nlohmann::json& pp, const char* key) {
        if (pp.contains(key) && pp[key].is_array() && pp[key].size() >= 2)
            return pp[key][1].get<int32_t>();
        return -1;
    }

    void parse_post_processor(const nlohmann::json& j) {
        if (!j.contains("post_processor") || j["post_processor"].is_null())
            return;
        auto& pp = j["post_processor"];
        std::string ptype = pp.value("type", "");

        if (ptype == "TemplateProcessing")
            extract_template_bos_eos(pp);
        if (ptype == "RobertaProcessing") {
            mBosId = extract_pp_id(pp, "cls");
            mEosId = extract_pp_id(pp, "sep");
        }
    }

    void resolve_special_ids() {
        // Try common special-token names.
        auto find_id = [this](const std::string& a, const std::string& b) -> int32_t {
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
        int32_t padId = find_id("<pad>", "[PAD]");

        // Build decode skip set
        for (int32_t id : {mBosId, mEosId, padId}) {
            if (id >= 0)
                mDecodeSkipIds.insert(id);
        }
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
    bool mAddPrefixSpace = true;
    bool mMetaspaceSplit = true;
    bool mWhitespaceSplit = false;

    int32_t mBosId = -1;
    int32_t mEosId = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* tokenizer_json_data,
                                                   std::size_t tokenizer_json_size,
                                                   bool add_special_tokens) {
    return UnigramTokenizer::Create(tokenizer_json_data, tokenizer_json_size, add_special_tokens);
}

DecoderTokens encode_decoder_tokens(const ITokenizer& tokenizer, std::string_view prompt,
                                    int length) {
    if (prompt.size() > kMaxTextBytes || length < 2 || length > 512)
        throw std::invalid_argument("Kandinsky decoder prompt or token length is out of range");
    auto ids = tokenizer.encode(std::string(prompt));
    if (ids.size() > static_cast<std::size_t>(length - 2))
        ids.resize(static_cast<std::size_t>(length - 2));
    ids.insert(ids.begin(), 0);
    ids.push_back(2);
    std::vector<float> keep(length, 0.0F);
    std::vector<std::int32_t> positions(length, 1);
    std::int32_t position = 1;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        keep[i] = 1.0F;
        if (ids[i] != 1)
            positions[i] = ++position;
    }
    ids.resize(length, 1);
    return {std::move(ids), std::move(positions), std::move(keep)};
}

} // namespace trtmc::kandinsky

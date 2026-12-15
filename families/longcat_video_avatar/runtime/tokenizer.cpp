/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/tokenizer.h"

#include "families/longcat_video_avatar/runtime/json_utils.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unordered_set>

namespace trtmc::longcat_video_avatar {
namespace {

constexpr const char* kSpSpace = "\xE2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK

std::size_t utf8_codepoint_len(unsigned char c) {
    if (c < 0x80U)
        return 1U;
    if ((c & 0xE0U) == 0xC0U)
        return 2U;
    if ((c & 0xF0U) == 0xE0U)
        return 3U;
    if ((c & 0xF8U) == 0xF0U)
        return 4U;
    return 1U;
}

std::string nfkc_normalize(std::string_view input) {
    UErrorCode status = U_ZERO_ERROR;
    const icu::Normalizer2* norm = icu::Normalizer2::getNFKCInstance(status);
    if (U_FAILURE(status) || norm == nullptr) {
        return std::string(input);
    }
    icu::UnicodeString src = icu::UnicodeString::fromUTF8(
        icu::StringPiece(input.data(), static_cast<int32_t>(input.size())));
    icu::UnicodeString dst;
    norm->normalize(src, dst, status);
    if (U_FAILURE(status)) {
        return std::string(input);
    }
    std::string out;
    dst.toUTF8String(out);
    return out;
}

std::string to_sentencepiece_surface(std::string_view cleaned) {
    if (cleaned.empty()) {
        return {};
    }
    constexpr std::size_t kSpLen = 3U; // UTF-8 byte length of U+2581
    std::string out;
    out.reserve(cleaned.size() * 2U + kSpLen);
    const bool starts_with_sp =
        cleaned.size() >= kSpLen && cleaned.compare(0, kSpLen, kSpSpace) == 0;
    if (!starts_with_sp && cleaned[0] != ' ') {
        out.append(kSpSpace);
    }
    for (char ch : cleaned) {
        if (ch == ' ') {
            out.append(kSpSpace);
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

bool is_replace_multi_space(const nlohmann::json& item) {
    return item.is_object() && item.contains("type") && item.at("type").is_string() &&
           item.at("type").get<std::string>() == "Replace" && item.contains("pattern") &&
           item.at("pattern").is_object() && item.at("pattern").contains("Regex") &&
           item.at("pattern").at("Regex").is_string() &&
           item.at("pattern").at("Regex").get<std::string>() == " {2,}" &&
           item.contains("content") && item.at("content").is_string() &&
           item.at("content").get<std::string>() == " ";
}

bool is_nfkc_step(const nlohmann::json& item) {
    return item.is_object() && item.contains("type") && item.at("type").is_string() &&
           item.at("type").get<std::string>() == "NFKC";
}

struct NormalizerFlags {
    bool apply_nfkc{false};
    bool replace_multi_space{false};
};

NormalizerFlags validate_normalizer(const nlohmann::json& node) {
    if (!node.is_object() || !node.contains("type") || !node.at("type").is_string()) {
        throw std::runtime_error("tokenizer.json normalizer must be a supported UMT5 object");
    }
    const std::string type = node.at("type").get<std::string>();
    if (type == "NFKC") {
        return {true, false};
    }
    if (type == "Sequence") {
        if (!node.contains("normalizers") || !node.at("normalizers").is_array()) {
            throw std::runtime_error("tokenizer.json Sequence normalizer must contain an array");
        }
        const auto& seq = node.at("normalizers");
        if (seq.size() == 1U && is_replace_multi_space(seq.at(0))) {
            return {false, true};
        }
        if (seq.size() == 2U && is_nfkc_step(seq.at(0)) && is_replace_multi_space(seq.at(1))) {
            return {true, true};
        }
        throw std::runtime_error(
            "Unsupported Sequence normalizer layout in tokenizer.json (expected [Replace(' {2,}')] "
            "or [NFKC, Replace(' {2,}')])");
    }
    throw std::runtime_error("Unsupported normalizer type in tokenizer.json: " + type);
}

std::string collapse_multi_space(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool prev_space = false;
    for (char ch : text) {
        if (ch == ' ') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(ch);
            prev_space = false;
        }
    }
    return out;
}

bool validate_pre_tokenizer(const nlohmann::json& node) {
    if (!node.is_object() || node.value("type", "") != "Metaspace") {
        throw std::runtime_error(
            "Unsupported pre_tokenizer in tokenizer.json (expected Metaspace)");
    }
    if (node.contains("replacement") && !node.at("replacement").is_null()) {
        if (!node.at("replacement").is_string() ||
            node.at("replacement").get<std::string>() != kSpSpace) {
            throw std::runtime_error("Unsupported Metaspace replacement in tokenizer.json");
        }
    }
    if (node.contains("prepend_scheme") && !node.at("prepend_scheme").is_null()) {
        if (!node.at("prepend_scheme").is_string() ||
            node.at("prepend_scheme").get<std::string>() != "always") {
            throw std::runtime_error("Unsupported Metaspace prepend_scheme in tokenizer.json");
        }
    } else if (!node.contains("add_prefix_space") || !node.at("add_prefix_space").is_boolean() ||
               !node.at("add_prefix_space").get<bool>()) {
        throw std::runtime_error(
            "Unsupported Metaspace pre_tokenizer without prepend_scheme='always'");
    }
    if (node.contains("split")) {
        if (!node.at("split").is_boolean()) {
            throw std::runtime_error(
                "Unsupported Metaspace split in tokenizer.json (expected boolean)");
        }
        return node.at("split").get<bool>();
    }
    return true;
}

std::int32_t require_checked_token_id(const nlohmann::json& val, std::int64_t upper_exclusive,
                                      const char* label) {
    if (val.is_boolean() || !val.is_number_integer()) {
        throw std::runtime_error(std::string("tokenizer.json ") + label + " must be an integer");
    }
    if (val.is_number_unsigned()) {
        const auto u = val.get<std::uint64_t>();
        if (upper_exclusive <= 0 || u >= static_cast<std::uint64_t>(upper_exclusive)) {
            throw std::runtime_error(std::string("tokenizer.json ") + label +
                                     " out of vocabulary range");
        }
        return static_cast<std::int32_t>(u);
    }
    const auto s = val.get<std::int64_t>();
    if (s < 0 || s >= upper_exclusive) {
        throw std::runtime_error(std::string("tokenizer.json ") + label +
                                 " out of vocabulary range");
    }
    return static_cast<std::int32_t>(s);
}

} // namespace

std::string Umt5UnigramTokenizer::clean_caption(std::string_view text, bool apply_nfkc) {
    // Mirrors LongCatVideoAvatarPipeline whitespace_clean(basic_clean(text)) plus optional NFKC.
    if (text.size() > kMaxPromptBytes) {
        throw std::invalid_argument("Prompt exceeds maximum supported byte length (65536 bytes)");
    }
    const std::string normalized = apply_nfkc ? nfkc_normalize(text) : std::string(text);
    const icu::UnicodeString ustr = icu::UnicodeString::fromUTF8(
        icu::StringPiece(normalized.data(), static_cast<int32_t>(normalized.size())));
    icu::UnicodeString cleaned;
    bool in_ws = false;
    for (int32_t i = 0; i < ustr.length();) {
        const UChar32 cp = ustr.char32At(i);
        i += U16_LENGTH(cp);
        if (u_isUWhiteSpace(cp)) {
            if (!cleaned.isEmpty()) {
                in_ws = true;
            }
            continue;
        }
        if ((cp >= 0 && cp < 0x20) || cp == 0x7F) {
            continue;
        }
        if (in_ws) {
            cleaned.append(static_cast<UChar32>(' '));
            in_ws = false;
        }
        cleaned.append(cp);
    }
    std::string out;
    cleaned.toUTF8String(out);
    return out;
}

Umt5UnigramTokenizer::Umt5UnigramTokenizer(std::string_view tokenizer_json, std::int32_t eos_id,
                                           std::int32_t pad_id, std::int32_t vocab_limit)
    : eos_id_(eos_id), pad_id_(pad_id), vocab_limit_(vocab_limit) {
    const auto doc = parse_strict_json(tokenizer_json, "tokenizer.json");
    if (!doc.is_object() || !doc.contains("model") || !doc.at("model").is_object()) {
        throw std::runtime_error("tokenizer.json missing model object");
    }
    if (!doc.contains("normalizer")) {
        throw std::runtime_error("tokenizer.json missing required normalizer");
    }
    const auto norm_flags = validate_normalizer(doc.at("normalizer"));
    apply_nfkc_ = norm_flags.apply_nfkc;
    replace_multi_space_ = norm_flags.replace_multi_space;
    if (!doc.contains("pre_tokenizer")) {
        throw std::runtime_error("tokenizer.json missing required pre_tokenizer");
    }
    split_on_space_ = validate_pre_tokenizer(doc.at("pre_tokenizer"));
    const auto& model = doc.at("model");
    if (model.value("type", "") != "Unigram") {
        throw std::runtime_error("Expected Unigram tokenizer model in tokenizer.json");
    }
    if (model.contains("byte_fallback") && !model.at("byte_fallback").is_null()) {
        if (!model.at("byte_fallback").is_boolean() || model.at("byte_fallback").get<bool>()) {
            throw std::runtime_error("Unsupported Unigram byte_fallback in tokenizer.json");
        }
    }
    if (!model.contains("vocab") || !model.at("vocab").is_array() || model.at("vocab").empty()) {
        throw std::runtime_error("tokenizer.json Unigram vocab is missing or empty");
    }

    const auto& vocab_arr = model.at("vocab");
    const std::int32_t vocab_size = static_cast<std::int32_t>(vocab_arr.size());
    if (vocab_limit_ <= 0) {
        vocab_limit_ = vocab_size;
    } else if (vocab_size > vocab_limit_) {
        throw std::runtime_error("tokenizer.json vocab size exceeds UMT5 embedding table size");
    }
    if (eos_id_ < 0 || eos_id_ >= vocab_limit_ || pad_id_ < 0 || pad_id_ >= vocab_limit_) {
        throw std::runtime_error("UMT5 eos_id/pad_id out of vocabulary range");
    }
    if (model.contains("unk_id")) {
        unk_id_ = require_checked_token_id(model.at("unk_id"), vocab_size, "unk_id");
    } else {
        unk_id_ = 2;
        if (unk_id_ >= vocab_size) {
            throw std::runtime_error("tokenizer.json default unk_id out of vocabulary range");
        }
    }

    vocab_.reserve(vocab_arr.size());
    trie_.clear();
    trie_.emplace_back();

    double min_score = 0.0;
    for (std::size_t i = 0; i < vocab_arr.size(); ++i) {
        const auto& entry = vocab_arr.at(i);
        if (!entry.is_array() || entry.size() < 2U || !entry.at(0).is_string() ||
            entry.at(1).is_boolean() || !entry.at(1).is_number()) {
            throw std::runtime_error("Malformed Unigram vocab entry in tokenizer.json");
        }
        const double score = entry.at(1).get<double>();
        if (!std::isfinite(score)) {
            throw std::runtime_error("Non-finite Unigram vocab score in tokenizer.json");
        }
        Piece p{entry.at(0).get<std::string>(), score};
        if (p.score < min_score) {
            min_score = p.score;
        }
        if (!p.text.empty()) {
            std::uint32_t node = 0U;
            for (unsigned char ch : p.text) {
                auto& edges = trie_[node].edges;
                auto it = std::lower_bound(edges.begin(), edges.end(), ch,
                                           [](const std::pair<unsigned char, std::uint32_t>& e,
                                              unsigned char key) { return e.first < key; });
                if (it != edges.end() && it->first == ch) {
                    node = it->second;
                } else {
                    const auto next_idx = static_cast<std::uint32_t>(trie_.size());
                    edges.insert(it, {ch, next_idx});
                    trie_.emplace_back();
                    node = next_idx;
                }
            }
            if (trie_[node].token_id < 0) {
                trie_[node].token_id = static_cast<std::int32_t>(i);
            }
        }
        vocab_.push_back(std::move(p));
    }
    unk_penalty_ = min_score - 10.0;

    if (doc.contains("post_processor")) {
        const auto& post = doc.at("post_processor");
        if (!post.is_object() || !post.contains("type") || !post.at("type").is_string() ||
            post.at("type").get<std::string>() != "TemplateProcessing") {
            throw std::runtime_error("Unsupported tokenizer.json post_processor");
        }
        if (!post.contains("single") || !post.at("single").is_array() ||
            post.at("single").size() != 2U) {
            throw std::runtime_error(
                "Unsupported tokenizer.json post_processor single template (expected [$A, <eos>])");
        }
        const auto& s0 = post.at("single").at(0);
        const auto& s1 = post.at("single").at(1);
        if (!s0.is_object() || s0.size() != 1U || !s0.contains("Sequence") ||
            !s0.at("Sequence").is_object() || !s0.at("Sequence").contains("id") ||
            !s0.at("Sequence").at("id").is_string() ||
            s0.at("Sequence").at("id").get<std::string>() != "A" || !s1.is_object() ||
            s1.size() != 1U || !s1.contains("SpecialToken") || !s1.at("SpecialToken").is_object() ||
            !s1.at("SpecialToken").contains("id") || !s1.at("SpecialToken").at("id").is_string()) {
            throw std::runtime_error(
                "Unsupported tokenizer.json post_processor single template (expected [$A, <eos>])");
        }
        const auto eos_key = s1.at("SpecialToken").at("id").get<std::string>();
        if (!post.contains("special_tokens") || !post.at("special_tokens").is_object() ||
            !post.at("special_tokens").contains(eos_key) ||
            !post.at("special_tokens").at(eos_key).is_object() ||
            !post.at("special_tokens").at(eos_key).contains("ids") ||
            !post.at("special_tokens").at(eos_key).at("ids").is_array() ||
            post.at("special_tokens").at(eos_key).at("ids").size() != 1U) {
            throw std::runtime_error(
                "Unsupported tokenizer.json post_processor special_tokens EOS mapping");
        }
        const std::int32_t post_eos_id =
            require_checked_token_id(post.at("special_tokens").at(eos_key).at("ids").at(0),
                                     vocab_limit_, "post_processor eos id");
        if (post_eos_id != eos_id_) {
            throw std::runtime_error(
                "tokenizer.json post_processor EOS id disagrees with configured eos_id");
        }
    }

    special_trie_.clear();
    special_trie_.emplace_back();
    if (doc.contains("added_tokens") && !doc.at("added_tokens").is_null()) {
        if (!doc.at("added_tokens").is_array()) {
            throw std::runtime_error("tokenizer.json added_tokens must be an array");
        }
        std::unordered_set<std::int32_t> seen_added_ids;
        std::unordered_set<std::string> seen_added_contents;
        for (const auto& tok : doc.at("added_tokens")) {
            if (!tok.is_object() || !tok.contains("id") || !tok.contains("content") ||
                !tok.at("content").is_string()) {
                throw std::runtime_error("Malformed added_tokens entry in tokenizer.json");
            }
            const std::int32_t id =
                require_checked_token_id(tok.at("id"), vocab_limit_, "added_tokens id");
            if (!seen_added_ids.insert(id).second) {
                throw std::runtime_error("Duplicate added_tokens id in tokenizer.json");
            }
            if (!tok.contains("special") || !tok.at("special").is_boolean() ||
                !tok.at("special").get<bool>()) {
                throw std::runtime_error("Unsupported non-special added_token in tokenizer.json");
            }
            for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
                if (tok.contains(flag)) {
                    if (!tok.at(flag).is_boolean() || tok.at(flag).get<bool>()) {
                        throw std::runtime_error(
                            "Unsupported added_token matching flag in tokenizer.json");
                    }
                }
            }
            const auto content = tok.at("content").get<std::string>();
            if (content.empty() || content.size() > kMaxAddedTokenBytes) {
                throw std::runtime_error("Invalid added_tokens content length in tokenizer.json");
            }
            if (!seen_added_contents.insert(content).second) {
                throw std::runtime_error("Duplicate added_tokens content in tokenizer.json");
            }
            if (id < vocab_size && vocab_[static_cast<std::size_t>(id)].text != content) {
                throw std::runtime_error(
                    "tokenizer.json added_tokens id aliases a different base vocabulary piece");
            }
            std::uint32_t node = 0U;
            for (unsigned char ch : content) {
                auto& edges = special_trie_[node].edges;
                auto it = std::lower_bound(edges.begin(), edges.end(), ch,
                                           [](const std::pair<unsigned char, std::uint32_t>& e,
                                              unsigned char key) { return e.first < key; });
                if (it != edges.end() && it->first == ch) {
                    node = it->second;
                } else {
                    const auto next_idx = static_cast<std::uint32_t>(special_trie_.size());
                    edges.insert(it, {ch, next_idx});
                    special_trie_.emplace_back();
                    node = next_idx;
                }
            }
            special_trie_[node].token_id = id;
        }
        // Prevent NFKC compatibility spellings (e.g. fullwidth "＜pad＞" -> "<pad>") from
        // emitting literal-only (normalized=false) added_tokens IDs via ordinary Viterbi matching.
        for (auto& node : trie_) {
            if (node.token_id >= 0 && seen_added_ids.count(node.token_id) != 0U) {
                node.token_id = -1;
            }
        }
    }
}

std::vector<std::int32_t>
Umt5UnigramTokenizer::encode_unigram_viterbi(const std::string& surface,
                                             std::size_t& transitions) const {
    const std::size_t n = surface.size();
    if (n == 0U) {
        return {};
    }

    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    std::vector<double> best_score(n + 1U, kNegInf);
    std::vector<std::size_t> prev_pos(n + 1U, 0U);
    std::vector<std::int32_t> best_id(n + 1U, unk_id_);
    best_score[0] = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(best_score[i])) {
            continue;
        }
        const std::size_t cp_len =
            std::min(utf8_codepoint_len(static_cast<unsigned char>(surface[i])), n - i);
        bool matched_any = false;
        std::uint32_t node = 0U;
        for (std::size_t end = i + 1U; end <= n; ++end) {
            if (++transitions > kMaxViterbiTransitions) {
                throw std::runtime_error(
                    "Unigram tokenizer Viterbi work budget exceeded for prompt");
            }
            const unsigned char ch = static_cast<unsigned char>(surface[end - 1U]);
            const auto& edges = trie_[node].edges;
            const auto it = std::lower_bound(edges.begin(), edges.end(), ch,
                                             [](const std::pair<unsigned char, std::uint32_t>& e,
                                                unsigned char key) { return e.first < key; });
            if (it == edges.end() || it->first != ch) {
                break;
            }
            node = it->second;
            const std::int32_t id = trie_[node].token_id;
            if (id < 0) {
                continue;
            }
            const double cand = best_score[i] + vocab_[static_cast<std::size_t>(id)].score;
            if (cand > best_score[end]) {
                best_score[end] = cand;
                prev_pos[end] = i;
                best_id[end] = id;
            }
            if (end == i + cp_len) {
                matched_any = true;
            }
        }
        if (!matched_any) {
            const std::size_t end = i + cp_len;
            const double cand = best_score[i] + unk_penalty_;
            if (cand > best_score[end]) {
                best_score[end] = cand;
                prev_pos[end] = i;
                best_id[end] = unk_id_;
            }
        }
    }

    std::vector<std::int32_t> reversed;
    std::size_t cur = n;
    while (cur > 0U) {
        reversed.push_back(best_id[cur]);
        const std::size_t prev = prev_pos[cur];
        if (prev >= cur) {
            break;
        }
        cur = prev;
    }
    std::reverse(reversed.begin(), reversed.end());

    // Merge consecutive <unk> tokens as SentencePiece does.
    std::vector<std::int32_t> merged;
    merged.reserve(reversed.size());
    for (std::int32_t id : reversed) {
        if (id == unk_id_ && !merged.empty() && merged.back() == unk_id_) {
            continue;
        }
        merged.push_back(id);
    }
    return merged;
}

TokenizedPrompt Umt5UnigramTokenizer::encode(std::string_view prompt,
                                             std::int32_t max_length) const {
    if (max_length < 2) {
        throw std::invalid_argument("max_length must be >= 2");
    }
    if (prompt.size() > kMaxPromptBytes) {
        throw std::invalid_argument("Prompt exceeds maximum supported byte length (65536 bytes)");
    }
    // Run caption whitespace cleanup BEFORE matching added_tokens (which are all normalized=false),
    // and apply NFKC only to non-special text chunks so compatibility spellings like "＜pad＞" do
    // not emit reserved special token IDs.
    const std::string cleaned = clean_caption(prompt, false);
    const std::size_t max_content = static_cast<std::size_t>(max_length - 1);
    std::vector<std::int32_t> tokens;
    tokens.reserve(std::min<std::size_t>(max_content + 1U, cleaned.size() + 1U));

    std::size_t pos = 0;
    std::size_t transitions = 0U;
    std::string chunk;
    auto flush_chunk = [&]() {
        if (chunk.empty() || tokens.size() >= max_content) {
            chunk.clear();
            return;
        }
        std::string norm_chunk = apply_nfkc_ ? nfkc_normalize(chunk) : chunk;
        if (replace_multi_space_) {
            norm_chunk = collapse_multi_space(norm_chunk);
        }
        chunk.clear();
        if (norm_chunk.empty()) {
            return;
        }
        const std::string surface = to_sentencepiece_surface(norm_chunk);
        if (split_on_space_) {
            // Match HuggingFace tokenizers Metaspace(replacement="▁", prepend_scheme="always",
            // split=True): split into pieces starting at each "▁".
            constexpr std::size_t kSpLen = 3U; // UTF-8 byte length of U+2581
            std::size_t piece_start = 0U;
            while (piece_start < surface.size() && tokens.size() < max_content) {
                const std::size_t search_from =
                    (piece_start + kSpLen <= surface.size() &&
                     surface.compare(piece_start, kSpLen, kSpSpace) == 0)
                        ? (piece_start + kSpLen)
                        : (piece_start + 1U);
                const std::size_t next_sp = surface.find(kSpSpace, search_from);
                const std::size_t piece_end =
                    (next_sp == std::string::npos) ? surface.size() : next_sp;
                if (piece_end > piece_start) {
                    const std::string piece = surface.substr(piece_start, piece_end - piece_start);
                    auto ids = encode_unigram_viterbi(piece, transitions);
                    for (std::int32_t id : ids) {
                        if (tokens.size() >= max_content) {
                            break;
                        }
                        tokens.push_back(id);
                    }
                }
                piece_start = piece_end;
            }
        } else {
            auto ids = encode_unigram_viterbi(surface, transitions);
            for (std::int32_t id : ids) {
                if (tokens.size() >= max_content) {
                    break;
                }
                tokens.push_back(id);
            }
        }
    };

    while (pos < cleaned.size() && tokens.size() < max_content) {
        std::uint32_t snode = 0U;
        std::size_t best_match_len = 0U;
        std::int32_t best_special_id = -1;
        for (std::size_t end = pos; end < cleaned.size(); ++end) {
            if (++transitions > kMaxViterbiTransitions) {
                throw std::runtime_error(
                    "Unigram tokenizer work budget exceeded while matching special tokens");
            }
            const unsigned char ch = static_cast<unsigned char>(cleaned[end]);
            const auto& edges = special_trie_[snode].edges;
            const auto it = std::lower_bound(edges.begin(), edges.end(), ch,
                                             [](const std::pair<unsigned char, std::uint32_t>& e,
                                                unsigned char key) { return e.first < key; });
            if (it == edges.end() || it->first != ch) {
                break;
            }
            snode = it->second;
            if (special_trie_[snode].token_id >= 0) {
                best_match_len = (end - pos) + 1U;
                best_special_id = special_trie_[snode].token_id;
            }
        }
        if (best_match_len > 0U) {
            flush_chunk();
            if (tokens.size() < max_content) {
                tokens.push_back(best_special_id);
            }
            pos += best_match_len;
        } else {
            chunk.push_back(cleaned[pos++]);
        }
    }
    flush_chunk();

    if (tokens.size() > max_content) {
        tokens.resize(max_content);
    }
    tokens.push_back(eos_id_);

    TokenizedPrompt out;
    out.ids.assign(static_cast<std::size_t>(max_length), pad_id_);
    out.attention_mask.assign(static_cast<std::size_t>(max_length), 0.0F);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        out.ids[i] = tokens[i];
        out.attention_mask[i] = 1.0F;
    }
    return out;
}

} // namespace trtmc::longcat_video_avatar

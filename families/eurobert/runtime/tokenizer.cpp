/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/eurobert/runtime/tokenizer.h"

#include "families/eurobert/runtime/unicode_classes.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::eurobert {
namespace {

// The exact split rule serialized by the checkpoint.
constexpr std::string_view kPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kEosToken = "<|end_of_text|>";

enum CodePointClass : std::uint8_t {
    kOther = 0,
    kUpper = 1,  // Lu, Lt
    kLower = 2,  // Ll
    kLetter = 3, // Lm, Lo
    kMark = 4,   // Mn, Mc, Me
    kNumber = 5, // Nd, Nl, No
    kSpace = 6,  // White_Space
};

std::uint8_t class_of(char32_t cp) {
    const auto& runs = unicode_classes::kRuns;
    const auto it = std::upper_bound(
        runs.begin(), runs.end(), cp,
        [](char32_t value, const unicode_classes::Run& run) { return value < run.first; });
    return std::prev(it)->cls;
}

[[noreturn]] void invalid_utf8() {
    throw std::invalid_argument("eurobert: text is not valid UTF-8");
}

// Strict UTF-8 decoding: rejects overlong forms, surrogates and values above U+10FFFF.
char32_t decode_codepoint(std::string_view text, std::size_t& i) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    std::size_t length = 0;
    char32_t cp = 0;
    char32_t minimum = 0;
    if (b0 < 0x80) {
        length = 1;
        cp = b0;
    } else if ((b0 & 0xE0) == 0xC0) {
        length = 2;
        cp = b0 & 0x1F;
        minimum = 0x80;
    } else if ((b0 & 0xF0) == 0xE0) {
        length = 3;
        cp = b0 & 0x0F;
        minimum = 0x800;
    } else if ((b0 & 0xF8) == 0xF0) {
        length = 4;
        cp = b0 & 0x07;
        minimum = 0x10000;
    } else {
        invalid_utf8();
    }
    if (i + length > text.size())
        invalid_utf8();
    for (std::size_t k = 1; k < length; ++k) {
        const auto b = static_cast<unsigned char>(text[i + k]);
        if ((b & 0xC0) != 0x80)
            invalid_utf8();
        cp = (cp << 6) | (b & 0x3F);
    }
    if (cp < minimum || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        invalid_utf8();
    i += length;
    return cp;
}

void decode_utf8(std::string_view text, std::vector<char32_t>& cps,
                 std::vector<std::size_t>& offsets) {
    cps.clear();
    offsets.clear();
    std::size_t offset = 0;
    while (offset < text.size()) {
        offsets.push_back(offset);
        cps.push_back(decode_codepoint(text, offset));
    }
    offsets.push_back(text.size());
}

// Matches the alternatives of kPattern with the leftmost-first, greedy and
// backtracking semantics of the regex engines that serialize it.
class SplitMatcher {
  public:
    explicit SplitMatcher(const std::vector<char32_t>& cps) : mCps(cps), mClasses(cps.size()) {
        for (std::size_t i = 0; i < cps.size(); ++i)
            mClasses[i] = class_of(cps[i]);
    }

    // End (exclusive, in code points) of the match that starts at `p`.
    std::size_t match(std::size_t p) const {
        if (const auto count = contraction(p); count != 0)
            return p + count;
        std::size_t start = p;
        if (!is_newline(p) && !is_number(p) && !is_letter(p))
            ++start;
        if (start < size() && is_letter(start)) {
            std::size_t end = start + 1;
            while (end < size() && is_letter(end))
                ++end;
            return end;
        }
        if (is_number(p)) {
            std::size_t end = p + 1;
            while (end < size() && end < p + 3 && is_number(end))
                ++end;
            return end;
        }
        if (const auto end = punctuation(p); end != kNoMatch)
            return end;
        // Every remaining code point is White_Space.
        std::size_t run_end = p;
        while (run_end < size() && is_space(run_end))
            ++run_end;
        for (std::size_t r = run_end; r > p; --r) {
            if (is_newline(r - 1))
                return r; // \s*[\r\n]+
        }
        if (run_end == size())
            return run_end; // \s+(?!\S) at the end of the text
        if (run_end - p >= 2)
            return run_end - 1; // \s+(?!\S)
        return run_end;         // \s+
    }

    std::size_t size() const noexcept { return mCps.size(); }

  private:
    static constexpr std::size_t kNoMatch = std::numeric_limits<std::size_t>::max();

    bool is_letter(std::size_t i) const {
        return mClasses[i] == kUpper || mClasses[i] == kLower || mClasses[i] == kLetter;
    }
    bool is_number(std::size_t i) const { return mClasses[i] == kNumber; }
    bool is_space(std::size_t i) const { return mClasses[i] == kSpace; }
    bool is_newline(std::size_t i) const { return mCps[i] == U'\r' || mCps[i] == U'\n'; }
    // [^\s\p{L}\p{N}]
    bool in_symbol(std::size_t i) const { return !is_space(i) && !is_letter(i) && !is_number(i); }

    // Simple case folding onto the ASCII letters of the contraction suffixes.
    static char32_t fold(char32_t cp) {
        if (cp >= U'A' && cp <= U'Z')
            return cp - U'A' + U'a';
        if (cp == 0x017F) // LATIN SMALL LETTER LONG S folds to 's'
            return U's';
        return cp;
    }

    std::size_t contraction(std::size_t end) const {
        if (end + 1 >= size() || mCps[end] != U'\'')
            return 0;
        const char32_t first = fold(mCps[end + 1]);
        if (first == U's' || first == U't' || first == U'm' || first == U'd')
            return 2;
        if (end + 2 >= size())
            return 0;
        const char32_t second = fold(mCps[end + 2]);
        if ((first == U'r' && second == U'e') || (first == U'v' && second == U'e') ||
            (first == U'l' && second == U'l'))
            return 3;
        return 0;
    }

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    std::size_t punctuation(std::size_t p) const {
        std::size_t q = p;
        if (mCps[p] == U' ' && p + 1 < size() && in_symbol(p + 1))
            q = p + 1;
        if (!in_symbol(q))
            return kNoMatch;
        std::size_t end = q + 1;
        while (end < size() && in_symbol(end))
            ++end;
        while (end < size() && is_newline(end))
            ++end;
        return end;
    }

    const std::vector<char32_t>& mCps;
    std::vector<std::uint8_t> mClasses;
};

// GPT-2 byte-to-symbol table: printable bytes map to themselves, the rest to U+0100 and up.
const std::array<std::string, 256>& byte_symbols() {
    static const std::array<std::string, 256> table = [] {
        std::array<std::string, 256> symbols;
        std::array<bool, 256> printable{};
        for (int b = '!'; b <= '~'; ++b)
            printable[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b)
            printable[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b)
            printable[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const char32_t cp =
                printable[b] ? static_cast<char32_t>(b) : static_cast<char32_t>(256 + extra++);
            std::string utf8;
            if (cp < 0x80) {
                utf8.push_back(static_cast<char>(cp));
            } else {
                utf8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            symbols[b] = std::move(utf8);
        }
        return symbols;
    }();
    return table;
}

[[noreturn]] void unsupported(const std::string& what) {
    throw std::invalid_argument("eurobert: unsupported tokenizer.json: " + what);
}

bool json_false_or_absent(const nlohmann::json& object, const char* key) {
    return !object.contains(key) || object[key].is_null() ||
           (object[key].is_boolean() && !object[key].get<bool>());
}

bool json_explicit_false(const nlohmann::json& object, const char* key) {
    return object.contains(key) && object[key].is_boolean() && !object[key].get<bool>();
}

std::int32_t token_id(const nlohmann::json& value) {
    if (!value.is_number_integer() || value < 0 || value > std::numeric_limits<std::int32_t>::max())
        unsupported("a token ID is outside the int32 vocabulary range");
    return value.get<std::int32_t>();
}

std::int32_t validate_configuration(const nlohmann::json& root) {
    if (root.value("version", "") != "1.0")
        unsupported("expected tokenizer version 1.0");
    if (root.contains("normalizer") && !root["normalizer"].is_null())
        unsupported("a normalizer is declared");
    // The Transformers text API disables serialized padding and truncation
    // when the caller requests a single sequence with its default options.
    const auto& pre = root.at("pre_tokenizer");
    if (pre.value("type", "") != "Sequence" || pre.at("pretokenizers").size() != 2)
        unsupported("pre_tokenizer is not Sequence[Split, ByteLevel]");
    // Hugging Face tokenizers takes an omitted use_regex as true (a second split) and does not
    // load an omitted add_prefix_space or invert, so each must be an explicit false.
    const auto& split = pre["pretokenizers"][0];
    if (split.value("type", "") != "Split" || split.at("pattern").value("Regex", "") != kPattern ||
        split.value("behavior", "") != "Isolated" || !json_explicit_false(split, "invert"))
        unsupported("the split rule is not the EuroBERT pattern");
    const auto& byte_level = pre["pretokenizers"][1];
    if (byte_level.value("type", "") != "ByteLevel" ||
        !json_explicit_false(byte_level, "add_prefix_space") ||
        !json_explicit_false(byte_level, "use_regex"))
        unsupported("the byte-level step adds a prefix space or splits again");
    const auto& post = root.at("post_processor");
    const auto& processors = post.at("processors");
    if (post.value("type", "") != "Sequence" || !processors.is_array() || processors.size() != 2 ||
        processors[0].value("type", "") != "ByteLevel" ||
        processors[1].value("type", "") != "TemplateProcessing")
        unsupported("expected ByteLevel and TemplateProcessing post-processors");
    const auto& processor = processors[1];
    const auto single = nlohmann::json::parse(
        R"([{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|end_of_text|>","type_id":0}}])");
    const auto& eos = processor.at("special_tokens").at(kEosToken);
    if (processor.at("single") != single || eos.value("id", "") != kEosToken ||
        eos.at("tokens") != nlohmann::json::array({kEosToken}) || !eos.at("ids").is_array() ||
        eos.at("ids").size() != 1)
        unsupported("expected the text followed by one EOS");
    const auto& model = root.at("model");
    if (model.value("type", "") != "BPE" || !model.value("ignore_merges", false) ||
        (model.contains("unk_token") && !model["unk_token"].is_null()) ||
        !json_false_or_absent(model, "byte_fallback") || !json_false_or_absent(model, "fuse_unk") ||
        (model.contains("dropout") && !model["dropout"].is_null()))
        unsupported("the model is not a byte-level BPE with ignore_merges");
    for (const char* key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        if (model.contains(key) && !model[key].is_null() && !model[key].get<std::string>().empty())
            unsupported(std::string("the BPE model declares ") + key);
    }
    return token_id(eos.at("ids").at(0));
}

void append_id(std::vector<std::int32_t>& ids, std::int32_t id, std::size_t limit) {
    if (ids.size() == limit)
        throw std::invalid_argument("eurobert: text exceeds the bundle token limit");
    ids.push_back(id);
}

} // namespace

std::vector<std::pair<std::size_t, std::size_t>> split_text(std::string_view text) {
    std::vector<char32_t> cps;
    std::vector<std::size_t> offsets;
    decode_utf8(text, cps, offsets);
    const SplitMatcher matcher(cps);
    std::vector<std::pair<std::size_t, std::size_t>> pieces;
    std::size_t p = 0;
    while (p < matcher.size()) {
        const std::size_t end = matcher.match(p);
        pieces.emplace_back(offsets[p], offsets[end]);
        p = end;
    }
    return pieces;
}

Tokenizer Tokenizer::from_json(std::string_view tokenizer_json) {
    const auto root = nlohmann::json::parse(tokenizer_json.begin(), tokenizer_json.end());
    Tokenizer tokenizer;
    tokenizer.mEos = validate_configuration(root);
    const auto& model = root.at("model");
    const auto& vocab = model.at("vocab");
    if (!vocab.is_object())
        unsupported("expected a BPE vocabulary object");
    std::vector<bool> seen_ids(vocab.size());
    for (const auto& [token, id] : vocab.items()) {
        const auto index = token_id(id);
        if (static_cast<std::size_t>(index) >= seen_ids.size() || seen_ids[index])
            unsupported("base vocabulary IDs must be unique and contiguous");
        if (token.empty() || token.find('\0') != std::string::npos)
            unsupported("invalid base vocabulary entry");
        seen_ids[index] = true;
        tokenizer.mVocab.emplace(token, index);
        // Each byte-level symbol is encoded by one UTF-8 code point.
        const auto bytes = std::count_if(token.begin(), token.end(),
                                         [](unsigned char c) { return (c & 0xc0) != 0x80; });
        tokenizer.mMaxTokenBytes =
            std::max(tokenizer.mMaxTokenBytes, static_cast<std::size_t>(bytes));
    }
    const auto& merges = model.at("merges");
    if (!merges.is_array() || merges.size() > std::numeric_limits<std::int32_t>::max())
        unsupported("expected an array of BPE merge pairs");
    tokenizer.mMergeRanks.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& pair = merges[rank];
        if (!pair.is_array() || pair.size() != 2 || !pair[0].is_string() || !pair[1].is_string())
            unsupported("a merge must be a two-string array");
        const auto& left = pair[0].get_ref<const std::string&>();
        const auto& right = pair[1].get_ref<const std::string&>();
        if (!tokenizer.mVocab.count(left) || !tokenizer.mVocab.count(right) ||
            !tokenizer.mVocab.count(left + right))
            unsupported("a merge operand or result is missing from the vocabulary");
        if (!tokenizer.mMergeRanks
                 .emplace(left + std::string(1, '\0') + right, static_cast<std::int32_t>(rank))
                 .second)
            unsupported("duplicate BPE merge rule");
    }
    // Hugging Face tokenizers numbers added tokens itself: an added token keeps
    // its vocabulary id, any other one takes the next id after the vocabulary.
    std::int64_t next_added_id = static_cast<std::int64_t>(vocab.size());
    const auto& added_tokens = root.at("added_tokens");
    if (!added_tokens.is_array())
        unsupported("expected an added tokens array");
    std::unordered_set<std::string> added_contents;
    tokenizer.mMaxInputBytesPerToken = tokenizer.mMaxTokenBytes;
    for (const auto& added : added_tokens) {
        if (added.value("rstrip", false) || added.value("single_word", false) ||
            added.value("normalized", false))
            unsupported("an added token strips, normalizes or matches whole words only");
        const auto content = added.at("content").get<std::string>();
        if (content.empty() || !added_contents.insert(content).second)
            unsupported("an added token is empty or repeated");
        std::vector<char32_t> code_points;
        std::vector<std::size_t> byte_offsets;
        decode_utf8(content, code_points, byte_offsets);
        tokenizer.mHasWhitespacePrefixedTokens |= class_of(code_points.front()) == kSpace;
        const auto id = token_id(added.at("id"));
        const auto in_vocab = tokenizer.mVocab.find(content);
        const std::int64_t expected =
            in_vocab != tokenizer.mVocab.end() ? in_vocab->second : next_added_id++;
        if (id != expected)
            unsupported("added token ids do not follow the vocabulary");
        tokenizer.mAddedTokens.push_back({content, id, added.value("lstrip", false)});
        tokenizer.mMaxInputBytesPerToken =
            std::max(tokenizer.mMaxInputBytesPerToken, content.size());
    }
    if (std::none_of(tokenizer.mAddedTokens.begin(), tokenizer.mAddedTokens.end(),
                     [&](const auto& token) {
                         return token.content == kEosToken && token.id == tokenizer.mEos;
                     }))
        unsupported("EOS is missing from the added tokens");
    for (const auto& symbol : byte_symbols()) {
        if (!tokenizer.mVocab.count(symbol))
            unsupported("a byte-level symbol is missing from the vocabulary");
    }
    tokenizer.mVocabularySize = static_cast<std::size_t>(next_added_id);
    return tokenizer;
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& ids,
                             std::size_t limit) const {
    const std::size_t lower_bound =
        piece.size() / mMaxTokenBytes + (piece.size() % mMaxTokenBytes != 0);
    if (lower_bound >= limit - ids.size())
        throw std::invalid_argument(
            "eurobert: tokenized piece cannot fit with EOS in the token limit");
    const auto& symbols_of_byte = byte_symbols();
    std::vector<std::string> symbols;
    symbols.reserve(piece.size());
    std::string whole;
    for (const char c : piece) {
        symbols.push_back(symbols_of_byte[static_cast<unsigned char>(c)]);
        whole += symbols.back();
    }
    if (const auto it = mVocab.find(whole); it != mVocab.end()) {
        append_id(ids, it->second, limit); // ignore_merges: a whole-piece vocabulary entry wins
        return;
    }
    const std::size_t n = symbols.size();
    std::vector<std::ptrdiff_t> next(n);
    std::vector<std::ptrdiff_t> prev(n);
    std::vector<std::uint32_t> version(n, 0);
    std::vector<bool> alive(n, true);
    for (std::size_t i = 0; i < n; ++i) {
        next[i] = i + 1 < n ? static_cast<std::ptrdiff_t>(i + 1) : -1;
        prev[i] = static_cast<std::ptrdiff_t>(i) - 1;
    }
    // (rank, left, right, version of left, version of right); lowest rank first, then leftmost.
    using Candidate =
        std::tuple<std::int32_t, std::size_t, std::size_t, std::uint32_t, std::uint32_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    const auto push = [&](std::ptrdiff_t left, std::ptrdiff_t right) {
        if (left < 0 || right < 0)
            return;
        const auto it = mMergeRanks.find(symbols[left] + std::string(1, '\0') + symbols[right]);
        if (it != mMergeRanks.end())
            queue.emplace(it->second, left, right, version[left], version[right]);
    };
    for (std::size_t i = 0; i + 1 < n; ++i)
        push(static_cast<std::ptrdiff_t>(i), static_cast<std::ptrdiff_t>(i + 1));
    while (!queue.empty()) {
        const auto [rank, left, right, left_version, right_version] = queue.top();
        queue.pop();
        if (!alive[left] || !alive[right] || next[left] != static_cast<std::ptrdiff_t>(right) ||
            version[left] != left_version || version[right] != right_version)
            continue;
        symbols[left] += symbols[right];
        alive[right] = false;
        next[left] = next[right];
        if (next[right] >= 0)
            prev[next[right]] = static_cast<std::ptrdiff_t>(left);
        ++version[left];
        push(prev[left], static_cast<std::ptrdiff_t>(left));
        push(static_cast<std::ptrdiff_t>(left), next[left]);
    }
    for (std::ptrdiff_t i = 0; i >= 0; i = next[i]) {
        const auto it = mVocab.find(symbols[i]);
        if (it == mVocab.end())
            throw std::logic_error("eurobert: a merged symbol is missing from the vocabulary");
        append_id(ids, it->second, limit);
    }
}

void Tokenizer::encode_segment(std::string_view segment, std::vector<std::int32_t>& ids,
                               std::size_t limit) const {
    for (const auto& [begin, end] : split_text(segment))
        encode_piece(segment.substr(begin, end - begin), ids, limit);
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    std::vector<std::int32_t> ids;
    const auto require_budget = [&](std::size_t bytes, std::size_t bytes_per_token) {
        const auto minimum = bytes / bytes_per_token + (bytes % bytes_per_token != 0);
        if (minimum >= limit - ids.size())
            throw std::invalid_argument("eurobert: text byte length cannot fit in the token limit");
    };
    if (std::none_of(mAddedTokens.begin(), mAddedTokens.end(), [&](const auto& token) {
            return token.strip_left && text.find(token.content) != std::string_view::npos;
        }))
        require_budget(text.size(), mMaxInputBytesPerToken);

    std::size_t segment_begin = 0;
    std::size_t whitespace_begin = 0;
    std::size_t pos = 0;
    const auto emit_segment = [&](std::size_t end) {
        const auto bytes = end - segment_begin;
        if (bytes != 0) {
            require_budget(bytes, mMaxTokenBytes);
            encode_segment(text.substr(segment_begin, bytes), ids, limit);
        }
    };
    while (pos < text.size()) {
        const AddedToken* match = nullptr;
        const auto cp_begin = pos;
        const auto cp = decode_codepoint(text, pos);
        const bool whitespace = class_of(cp) == kSpace;
        if (whitespace && !mHasWhitespacePrefixedTokens)
            continue;
        for (const auto& token : mAddedTokens) {
            if ((!match || token.content.size() > match->content.size()) &&
                text.compare(cp_begin, token.content.size(), token.content) == 0)
                match = &token;
        }
        if (match) {
            emit_segment(match->strip_left ? whitespace_begin : cp_begin);
            append_id(ids, match->id, limit);
            pos = cp_begin + match->content.size();
            segment_begin = pos;
        } else {
            if (whitespace)
                continue;
            require_budget(pos - segment_begin, mMaxTokenBytes);
        }
        whitespace_begin = pos;
    }
    emit_segment(text.size());
    append_id(ids, mEos, limit);
    return ids;
}

} // namespace trtmc::eurobert

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_vl/runtime/tokenizer.h"

#include "families/deepseek_vl/runtime/bpe_merge.h"
#include "families/deepseek_vl/runtime/geometry.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <unordered_map>

namespace trtmc::deepseek_vl {
namespace {

constexpr std::int32_t kBaseVocabSize = 100000;
constexpr std::int32_t kTokenizerSize = 100016;
constexpr std::int32_t kBos = 100000;
constexpr std::string_view kPlaceholder = "<image_placeholder>";
constexpr std::string_view kSystem =
    "You are a helpful language and vision assistant. You are able to understand the visual "
    "content that the user provides, and assist the user with a variety of tasks using natural "
    "language.";
constexpr std::size_t kMergeCount = 99757;
constexpr std::size_t kTrailingWhitespaceSplit = 3;
constexpr std::array<std::string_view, 5> kSplits{
    R"regex([\r\n])regex",
    R"regex(\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+)regex",
    R"regex(\s?[!-/:-~！-／：-～‘-‟　-。]+)regex",
    R"regex(\s+$)regex",
    R"regex([一-龥ࠀ-一가-퟿]+)regex",
};

[[noreturn]] void schema_error(const std::string& detail) {
    throw std::runtime_error("DeepSeek-VL tokenizer.json " + detail);
}

void require_schema(bool condition, const std::string& detail) {
    if (!condition)
        schema_error(detail);
}

std::string codepoint_to_utf8(char32_t codepoint) {
    std::string result;
    if (codepoint <= 0x7F) {
        result.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FF) {
        result.push_back(static_cast<char>(0xC0 | ((codepoint >> 6) & 0x1F)));
        result.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else {
        result.push_back(static_cast<char>(0xE0 | ((codepoint >> 12) & 0x0F)));
        result.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        result.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    }
    return result;
}

char32_t next_codepoint(std::string_view text, std::size_t& position) {
    const auto first = static_cast<unsigned char>(text[position++]);
    if (first < 0x80)
        return first;
    int continuation_count = 0;
    char32_t codepoint = 0;
    if ((first & 0xE0) == 0xC0) {
        continuation_count = 1;
        codepoint = first & 0x1F;
    } else if ((first & 0xF0) == 0xE0) {
        continuation_count = 2;
        codepoint = first & 0x0F;
    } else if ((first & 0xF8) == 0xF0) {
        continuation_count = 3;
        codepoint = first & 0x07;
    } else {
        schema_error("contains an invalid byte-level vocabulary token");
    }
    if (position + static_cast<std::size_t>(continuation_count) > text.size())
        schema_error("contains a truncated byte-level vocabulary token");
    for (int index = 0; index < continuation_count; ++index) {
        const auto next = static_cast<unsigned char>(text[position++]);
        if ((next & 0xC0) != 0x80)
            schema_error("contains an invalid byte-level vocabulary token");
        codepoint = (codepoint << 6) | (next & 0x3F);
    }
    return codepoint;
}

// GPT-2 byte-level alphabet: printable bytes map to themselves, the rest to U+0100 onward.
struct ByteEncoderTables {
    std::array<std::string, 256> byte_to_token;
    std::unordered_map<char32_t, std::uint8_t> token_to_byte;

    ByteEncoderTables() {
        std::array<bool, 256> direct{};
        for (int byte = 33; byte <= 126; ++byte)
            direct[static_cast<std::size_t>(byte)] = true;
        for (int byte = 161; byte <= 172; ++byte)
            direct[static_cast<std::size_t>(byte)] = true;
        for (int byte = 174; byte <= 255; ++byte)
            direct[static_cast<std::size_t>(byte)] = true;
        int displaced = 0;
        for (int byte = 0; byte < 256; ++byte) {
            const char32_t codepoint = direct[static_cast<std::size_t>(byte)]
                                           ? static_cast<char32_t>(byte)
                                           : static_cast<char32_t>(256 + displaced++);
            byte_to_token[static_cast<std::size_t>(byte)] = codepoint_to_utf8(codepoint);
            token_to_byte.emplace(codepoint, static_cast<std::uint8_t>(byte));
        }
    }
};

const ByteEncoderTables& byte_tables() {
    static const ByteEncoderTables tables;
    return tables;
}

// Rust String::from_utf8_lossy replacement grouping, as Hugging Face byte-level decoding uses.
std::string utf8_lossy(std::string_view bytes) {
    constexpr std::string_view replacement = "\xEF\xBF\xBD";
    const auto continuation = [](unsigned char byte) { return (byte & 0xC0U) == 0x80U; };
    std::string result;
    result.reserve(bytes.size());
    std::size_t position = 0;
    while (position < bytes.size()) {
        const auto first = static_cast<unsigned char>(bytes[position]);
        if (first < 0x80U) {
            result.push_back(bytes[position++]);
            continue;
        }
        std::size_t length = 0;
        if (first >= 0xC2U && first <= 0xDFU) {
            length = 2;
        } else if (first >= 0xE0U && first <= 0xEFU) {
            length = 3;
        } else if (first >= 0xF0U && first <= 0xF4U) {
            length = 4;
        } else {
            result += replacement;
            ++position;
            continue;
        }
        if (position + 1 >= bytes.size()) {
            result += replacement;
            break;
        }
        const auto second = static_cast<unsigned char>(bytes[position + 1]);
        const bool second_valid = continuation(second) && !(first == 0xE0U && second < 0xA0U) &&
                                  !(first == 0xEDU && second >= 0xA0U) &&
                                  !(first == 0xF0U && second < 0x90U) &&
                                  !(first == 0xF4U && second >= 0x90U);
        if (!second_valid) {
            result += replacement;
            ++position;
            continue;
        }
        if (length >= 3) {
            if (position + 2 >= bytes.size()) {
                result += replacement;
                break;
            }
            if (!continuation(static_cast<unsigned char>(bytes[position + 2]))) {
                result += replacement;
                position += 2;
                continue;
            }
        }
        if (length == 4) {
            if (position + 3 >= bytes.size()) {
                result += replacement;
                break;
            }
            if (!continuation(static_cast<unsigned char>(bytes[position + 3]))) {
                result += replacement;
                position += 3;
                continue;
            }
        }
        result.append(bytes.substr(position, length));
        position += length;
    }
    return result;
}

// Hugging Face tokenizers only ever sees valid Unicode text, so reject anything else rather than
// substituting replacement characters.
void require_utf8(std::string_view text) {
    if (text.size() > static_cast<std::size_t>(INT32_MAX))
        throw std::invalid_argument("DeepSeek-VL prompt text is too long");
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto length = static_cast<std::int32_t>(text.size());
    std::int32_t offset = 0;
    while (offset < length) {
        UChar32 codepoint = 0;
        U8_NEXT(bytes, offset, length, codepoint);
        if (codepoint < 0)
            throw std::invalid_argument("DeepSeek-VL prompt text is not valid UTF-8");
    }
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

std::string rstrip_question(std::string_view text) {
    require_utf8(text);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto length = static_cast<std::int32_t>(text.size());
    std::int32_t last = 0;
    for (std::int32_t offset = 0; offset < length;) {
        UChar32 point = 0;
        U8_NEXT(bytes, offset, length, point);
        // Python str.strip also includes the four information separators.
        if (!u_isUWhiteSpace(point) && !(point >= 0x1C && point <= 0x1F))
            last = offset;
    }
    return std::string(text.substr(0, last));
}

std::array<std::unique_ptr<icu::RegexPattern>, 6> make_patterns() {
    std::array<std::unique_ptr<icu::RegexPattern>, 6> result;
    for (std::size_t index = 0; index < result.size(); ++index) {
        if (index == kTrailingWhitespaceSplit)
            continue;
        auto pattern = std::string(index == kSplits.size() ? R"(\p{N})" : kSplits[index]);
        if (const auto pos = pattern.find(R"(\s)"); pos != std::string::npos)
            pattern.replace(pos, 2, R"(\p{White_Space})");
        UErrorCode status = U_ZERO_ERROR;
        result[index].reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
        if (!result[index] || U_FAILURE(status))
            throw std::runtime_error("DeepSeek-VL could not initialize its tokenizer");
    }
    return result;
}

std::vector<std::string> pre_tokenize(std::string_view text) {
    static const auto patterns = make_patterns();
    std::vector<std::string> pieces{std::string(text)};
    for (std::size_t stage = 0; stage < patterns.size(); ++stage) {
        const auto& pattern = patterns[stage];
        std::vector<std::string> next;
        for (const auto& piece : pieces) {
            const auto unicode = icu::UnicodeString::fromUTF8(piece);
            const auto append = [&](std::int32_t start, std::int32_t end) {
                if (end > start)
                    unicode.tempSubStringBetween(start, end).toUTF8String(next.emplace_back());
            };
            if (stage == kTrailingWhitespaceSplit) {
                // Isolate the Unicode White_Space suffix without restarting a regex
                // search at each position in a run of interior whitespace.
                auto start = unicode.length();
                while (start > 0) {
                    const auto previous = unicode.moveIndex32(start, -1);
                    if (!u_isUWhiteSpace(unicode.char32At(previous)))
                        break;
                    start = previous;
                }
                append(0, start);
                append(start, unicode.length());
                continue;
            }
            UErrorCode status = U_ZERO_ERROR;
            std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(unicode, status));
            if (!matcher || U_FAILURE(status))
                throw std::runtime_error("DeepSeek-VL could not initialize a tokenizer match");
            std::int32_t previous = 0;
            while (U_SUCCESS(status) && matcher->find(status)) {
                const auto begin = matcher->start(status);
                const auto end = matcher->end(status);
                append(previous, begin);
                append(begin, end);
                previous = end;
            }
            if (U_FAILURE(status))
                throw std::runtime_error("DeepSeek-VL could not split prompt text");
            append(previous, unicode.length());
        }
        pieces = std::move(next);
    }
    return pieces;
}

void check_schema(const nlohmann::json& root) {
    require_schema(root.at("version") == "1.0" && root.at("padding").is_null() &&
                       root.at("truncation").is_null(),
                   "requires empty padding and truncation");
    const auto& normalizer = root.at("normalizer");
    require_schema(normalizer.at("type") == "Sequence" &&
                       normalizer.at("normalizers") == nlohmann::json::array(),
                   "requires no text normalization");
    const auto& pret = root.at("pre_tokenizer");
    const auto& stages = pret.at("pretokenizers");
    require_schema(pret.at("type") == "Sequence" && stages.is_array() && stages.size() == 7,
                   "has an unsupported pre-tokenizer");
    for (std::size_t index = 0; index < kSplits.size(); ++index) {
        const auto& stage = stages.at(index);
        auto declared = stage.at("pattern").at("Regex").get<std::string>();
        if (index == 0 && declared == "[\r\n]")
            declared = kSplits[0];
        require_schema(stage.at("type") == "Split" && stage.at("behavior") == "Isolated" &&
                           stage.at("invert") == false && declared == kSplits[index],
                       "has an unsupported Split stage");
    }
    require_schema(stages.at(5).at("type") == "Digits" &&
                       stages.at(5).at("individual_digits") == true,
                   "requires individual Unicode digits");
    const auto& byte = stages.at(6);
    require_schema(byte.at("type") == "ByteLevel" && byte.at("use_regex") == false &&
                       byte.at("add_prefix_space") == false,
                   "has an unsupported ByteLevel stage");
    require_schema(root.at("decoder").at("type") == "ByteLevel", "requires a ByteLevel decoder");

    const auto& model = root.at("model");
    require_schema(
        model.at("type") == "BPE" && model.at("dropout").is_null() &&
            model.at("unk_token").is_null() && model.at("continuing_subword_prefix").is_null() &&
            model.at("end_of_word_suffix").is_null() && model.at("byte_fallback") == false &&
            model.at("ignore_merges") == false && model.at("fuse_unk") == false,
        "requires BPE with plain byte tokens");
    require_schema(model.at("vocab").is_object() && model.at("vocab").size() == kBaseVocabSize &&
                       model.at("merges").is_array() && model.at("merges").size() == kMergeCount,
                   "has an unexpected base vocabulary or merge count");
}

std::int32_t read_id(const nlohmann::json& value, std::int32_t limit) {
    require_schema(value.is_number_unsigned() &&
                       value.get<std::uint64_t>() < static_cast<std::uint64_t>(limit),
                   "contains an invalid token ID");
    return value.get<std::int32_t>();
}

std::string decode_bytes(const std::string& token) {
    std::string result;
    const auto& reverse = byte_tables().token_to_byte;
    for (std::size_t offset = 0; offset < token.size();) {
        const auto found = reverse.find(next_codepoint(token, offset));
        if (found == reverse.end())
            return token;
        result.push_back(static_cast<char>(found->second));
    }
    return result;
}

} // namespace

class Tokenizer::Impl {
  public:
    explicit Impl(std::string_view document)
        : vocabulary_(kTokenizerSize), special_(kTokenizerSize) {
        require_schema(!document.empty() && document.size() <= (16U << 20U) &&
                           document.find('\0') == std::string_view::npos,
                       "has an invalid size or contains a null byte");
        const auto root = nlohmann::json::parse(document);
        check_schema(root);
        const auto& model = root.at("model");
        std::unordered_map<std::string, std::int32_t> base;
        for (const auto& [token, raw] : model.at("vocab").items()) {
            const auto id = read_id(raw, kBaseVocabSize);
            require_schema(!token.empty() && vocabulary_[id].empty(),
                           "contains a duplicate or empty base token");
            vocabulary_[id] = decode_bytes(token);
            base.emplace(token, id);
        }
        const auto base_id = [&](const std::string& token) {
            const auto found = base.find(token);
            require_schema(found != base.end(), "contains a merge outside the base vocabulary");
            return found->second;
        };
        const auto& bytes = byte_tables().byte_to_token;
        for (std::size_t index = 0; index < bytes.size(); ++index) {
            // C0, C1 and F5–FF cannot appear in valid UTF-8. The checkpoint
            // omits these byte symbols from its base BPE vocabulary.
            byte_ids_[index] =
                index == 0xC0 || index == 0xC1 || index >= 0xF5 ? -1 : base_id(bytes[index]);
        }
        const auto& merges = model.at("merges");
        for (std::size_t rank = 0; rank < merges.size(); ++rank) {
            const auto& value = merges.at(rank);
            require_schema(value.is_array() && value.size() == 2, "contains a malformed BPE merge");
            const auto left = value.at(0).get<std::string>();
            const auto right = value.at(1).get<std::string>();
            const BpeMergeRule rule{static_cast<std::int32_t>(rank), base_id(left + right)};
            require_schema(merges_.emplace(pair_key(base_id(left), base_id(right)), rule).second,
                           "contains a duplicate BPE merge");
        }
        parse_added(root.at("added_tokens"));
    }

    void parse_added(const nlohmann::json& added) {
        require_schema(added.is_array() && added.size() == kTokenizerSize - kBaseVocabSize,
                       "has an unexpected added token count");
        for (const auto& value : added) {
            const auto id = read_id(value.at("id"), kTokenizerSize);
            const auto text = value.at("content").get<std::string>();
            const auto special = value.at("special").get<bool>();
            require_schema(id >= kBaseVocabSize && vocabulary_[id].empty() && !text.empty() &&
                               value.at("single_word") == false && value.at("lstrip") == false &&
                               value.at("rstrip") == false && added_.emplace(text, id).second,
                           "has an invalid added token");
            special_[id] = special;
            vocabulary_[id] = decode_bytes(text);
        }
        const auto check = [&](auto literal, auto id) {
            const auto found = added_.find(std::string(literal));
            require_schema(found != added_.end() && found->second == id && special_[id],
                           "lacks required chat protocol tokens");
        };
        check("<｜begin▁of▁sentence｜>", kBos);
        check("<｜end▁of▁sentence｜>", kEosId);
        check(kPlaceholder, kImageId);
    }

    void encode_plain(std::string_view text, std::vector<std::int32_t>& out,
                      std::size_t budget) const {
        if (text.empty())
            return;
        const auto lookup = [this](auto left, auto right) -> const BpeMergeRule* {
            const auto found = merges_.find(pair_key(left, right));
            return found == merges_.end() ? nullptr : &found->second;
        };
        for (const auto& piece : pre_tokenize(text)) {
            std::vector<std::int32_t> symbols;
            symbols.reserve(piece.size());
            for (const unsigned char byte : piece)
                symbols.push_back(byte_ids_[byte]);
            const auto ids = merge_bpe(std::move(symbols), lookup);
            if (ids.size() > budget - out.size())
                throw std::invalid_argument("DeepSeek-VL prompt exceeds its token budget");
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }

    void encode_segment(std::string_view text, std::vector<std::int32_t>& out,
                        std::size_t budget) const {
        std::size_t start = 0;
        for (std::size_t offset = 0; offset < text.size();) {
            const std::pair<const std::string, std::int32_t>* matched = nullptr;
            for (const auto& token : added_) {
                if (text.compare(offset, token.first.size(), token.first) == 0 &&
                    (!matched || token.first.size() > matched->first.size()))
                    matched = &token;
            }
            if (matched == nullptr) {
                ++offset;
                continue;
            }
            if (special_[matched->second])
                throw std::invalid_argument(
                    "DeepSeek-VL prompt contains a reserved tokenizer marker");
            encode_plain(text.substr(start, offset - start), out, budget);
            if (out.size() == budget)
                throw std::invalid_argument("DeepSeek-VL prompt exceeds its token budget");
            out.push_back(matched->second);
            offset += matched->first.size();
            start = offset;
        }
        encode_plain(text.substr(start), out, budget);
    }

    std::vector<std::int32_t> prompt(std::string_view question, std::size_t budget) const {
        if (budget < kImageTokens + 1 || question.size() > (1U << 20U))
            throw std::invalid_argument("DeepSeek-VL prompt exceeds its byte or token budget");
        std::vector<std::int32_t> ids{kBos};
        encode_plain(std::string(kSystem) + "\n\nUser: ", ids, budget - kImageTokens);
        ids.insert(ids.end(), kImageTokens, kImageId);
        encode_segment(rstrip_question(question) + "\n\nAssistant:", ids, budget);
        return ids;
    }

    std::string decode(const std::vector<std::int32_t>& ids) const {
        std::string bytes;
        for (auto id : ids) {
            if (id < 0 || id >= kVocabulary)
                throw std::invalid_argument("DeepSeek-VL generated ID is outside its vocabulary");
            if (id < kTokenizerSize && !special_[id])
                bytes += vocabulary_[id];
        }
        return utf8_lossy(bytes);
    }

  private:
    std::vector<std::string> vocabulary_;
    std::vector<bool> special_;
    std::array<std::int32_t, 256> byte_ids_{};
    std::unordered_map<std::uint64_t, BpeMergeRule> merges_;
    std::unordered_map<std::string, std::int32_t> added_;
};

Tokenizer::Tokenizer(std::string_view document) : impl_(std::make_unique<Impl>(document)) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<std::int32_t> Tokenizer::prompt(std::string_view question,
                                            std::size_t token_budget) const {
    return impl_->prompt(question, token_budget);
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    return impl_->decode(ids);
}

} // namespace trtmc::deepseek_vl

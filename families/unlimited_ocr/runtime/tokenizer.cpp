/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/unlimited_ocr/runtime/tokenizer.h"

#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::unlimited_ocr {
namespace {

std::string utf8(const icu::UnicodeString& value) {
    std::string result;
    value.toUTF8String(result);
    return result;
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

} // namespace

struct Tokenizer::Impl {
    struct Merge {
        std::size_t rank;
        std::int32_t token;
    };
    std::vector<std::unique_ptr<icu::RegexPattern>> splits;
    std::unordered_map<std::string, std::int32_t> vocab;
    std::unordered_map<std::int32_t, std::string> inverse;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::unordered_map<UChar32, unsigned char> byte_decoder;
    std::array<std::int32_t, 256> byte_ids{};
    std::vector<std::pair<std::string, std::int32_t>> added;
    std::unordered_set<std::int32_t> special;

    explicit Impl(std::string_view contents) {
        const auto json = nlohmann::json::parse(contents);
        const auto& model = json.at("model");
        const auto& stages = json.at("pre_tokenizer").at("pretokenizers");
        if (model.at("type") != "BPE" || model.at("byte_fallback") != false ||
            model.at("ignore_merges") != false || !model.at("dropout").is_null() ||
            !json.at("normalizer").at("normalizers").empty() ||
            json.at("decoder").at("type") != "ByteLevel" || stages.size() != 4 ||
            stages[3].at("type") != "ByteLevel" || stages[3].at("use_regex") != false ||
            stages[3].at("add_prefix_space") != false)
            throw std::invalid_argument("Unlimited-OCR expects an isolated-split ByteLevel BPE");
        for (std::size_t index = 0; index < 3; ++index) {
            const auto& stage = stages[index];
            if (stage.at("type") != "Split" || stage.at("behavior") != "Isolated" ||
                stage.at("invert") != false)
                throw std::invalid_argument("Unlimited-OCR tokenizer has an unsupported split");
            UErrorCode status = U_ZERO_ERROR;
            const auto pattern = stage.at("pattern").at("Regex").get<std::string>();
            splits.emplace_back(
                icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
            if (U_FAILURE(status) || !splits.back())
                throw std::invalid_argument("Unlimited-OCR tokenizer split failed to compile");
        }
        for (const auto& [text, token] : model.at("vocab").items()) {
            const auto id = token.get<std::int32_t>();
            if (id < 0 || text.empty() || !inverse.emplace(id, text).second)
                throw std::invalid_argument("Unlimited-OCR tokenizer has an invalid base entry");
            vocab.emplace(text, id);
        }
        for (const auto& item : json.at("added_tokens")) {
            const auto text = item.at("content").get<std::string>();
            const auto id = item.at("id").get<std::int32_t>();
            if (id < 0 || text.empty() || item.at("single_word") != false ||
                item.at("lstrip") != false || item.at("rstrip") != false)
                throw std::invalid_argument("Unlimited-OCR tokenizer has an invalid added entry");
            const auto [entry, inserted] = inverse.emplace(id, text);
            if (!inserted && entry->second != text)
                throw std::invalid_argument("Unlimited-OCR tokenizer has a conflicting token ID");
            if (item.at("special") == true)
                special.insert(id);
            added.emplace_back(text, id);
        }
        for (const auto& pair : model.at("merges")) {
            const auto left = pair.at(0).get<std::string>();
            const auto right = pair.at(1).get<std::string>();
            const auto key = pair_key(vocab.at(left), vocab.at(right));
            if (!merges.emplace(key, Merge{merges.size(), vocab.at(left + right)}).second)
                throw std::invalid_argument("Unlimited-OCR tokenizer contains duplicate merges");
        }
        UChar32 next = 256;
        for (int byte = 0; byte < 256; ++byte) {
            const bool direct =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174);
            const UChar32 value = direct ? byte : next++;
            byte_ids[byte] = vocab.at(utf8(icu::UnicodeString(value)));
            byte_decoder.emplace(value, static_cast<unsigned char>(byte));
        }
    }

    void encode_base(std::string_view segment, std::vector<std::int32_t>& output) const {
        std::vector<icu::UnicodeString> parts{icu::UnicodeString::fromUTF8(segment)};
        for (const auto& split : splits) {
            std::vector<icu::UnicodeString> next;
            for (const auto& part : parts) {
                UErrorCode status = U_ZERO_ERROR;
                std::unique_ptr<icu::RegexMatcher> matcher(split->matcher(part, status));
                if (U_FAILURE(status))
                    throw std::runtime_error("Unlimited-OCR tokenizer could not create a matcher");
                int32_t end = 0;
                while (matcher->find(status)) {
                    int32_t start = matcher->start(status);
                    if (end < start)
                        next.emplace_back(part, end, start - end);
                    end = matcher->end(status);
                    next.emplace_back(part, start, end - start);
                }
                if (U_FAILURE(status))
                    throw std::runtime_error("Unlimited-OCR tokenizer Unicode split failed");
                if (end < part.length())
                    next.emplace_back(part, end);
            }
            parts = std::move(next);
        }
        for (const auto& part : parts) {
            std::vector<std::int32_t> ids;
            for (const unsigned char byte : utf8(part))
                ids.push_back(byte_ids[byte]);
            while (ids.size() > 1) {
                std::size_t best = ids.size();
                Merge merge{std::numeric_limits<std::size_t>::max(), -1};
                for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                    const auto found = merges.find(pair_key(ids[i], ids[i + 1]));
                    if (found != merges.end() && found->second.rank < merge.rank) {
                        best = i;
                        merge = found->second;
                    }
                }
                if (best == ids.size())
                    break;
                ids[best] = merge.token;
                ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best + 1));
            }
            output.insert(output.end(), ids.begin(), ids.end());
        }
    }
};

Tokenizer::Tokenizer(std::string_view document) : impl_(std::make_unique<Impl>(document)) {}
Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<std::int32_t> ids;
    while (!text.empty()) {
        std::size_t start = text.size();
        const std::pair<std::string, std::int32_t>* match = nullptr;
        for (const auto& token : impl_->added) {
            const auto position = text.find(token.first);
            if (position < start ||
                (position == start && match && token.first.size() > match->first.size())) {
                match = &token;
                start = position;
            }
        }
        impl_->encode_base(text.substr(0, start), ids);
        if (!match)
            break;
        ids.push_back(match->second);
        text.remove_prefix(start + match->first.size());
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string result;
    for (const auto id : ids) {
        if (impl_->special.count(id) != 0)
            continue;
        const auto entry = impl_->inverse.find(id);
        if (entry == impl_->inverse.end())
            throw std::runtime_error("Unlimited-OCR decoder selected an unknown token");
        const auto value = icu::UnicodeString::fromUTF8(entry->second);
        std::string bytes;
        for (int32_t index = 0; index < value.length();) {
            const auto point = value.char32At(index);
            const auto found = impl_->byte_decoder.find(point);
            if (found == impl_->byte_decoder.end()) {
                bytes = entry->second;
                break;
            }
            bytes.push_back(static_cast<char>(found->second));
            index += U16_LENGTH(point);
        }
        result += bytes;
    }
    return utf8(icu::UnicodeString::fromUTF8(result));
}

} // namespace trtmc::unlimited_ocr

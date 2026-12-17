/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/krea2/runtime/tokenizer.h"

#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>

namespace trtmc::krea2 {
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
    std::unordered_map<std::uint64_t, Merge> merges;
    std::array<std::int32_t, 256> byte_ids{};
    std::vector<std::pair<std::string, std::int32_t>> added;

    explicit Impl(std::string_view contents) {
        const auto json = nlohmann::json::parse(contents);
        const auto& model = json.at("model");
        const auto& stages = json.at("pre_tokenizer").at("pretokenizers");
        if (model.at("type") != "BPE" || model.at("byte_fallback") != false ||
            model.at("ignore_merges") != false || !model.at("dropout").is_null() ||
            json.at("normalizer").at("type") != "NFC" ||
            json.at("decoder").at("type") != "ByteLevel" || stages.size() != 2 ||
            stages[1].at("type") != "ByteLevel" || stages[1].at("use_regex") != false ||
            stages[1].at("add_prefix_space") != false)
            throw std::invalid_argument("Krea 2 expects an isolated-split ByteLevel BPE");
        for (std::size_t index = 0; index < 1; ++index) {
            const auto& stage = stages[index];
            if (stage.at("type") != "Split" || stage.at("behavior") != "Isolated" ||
                stage.at("invert") != false)
                throw std::invalid_argument("Krea 2 tokenizer has an unsupported split");
            UErrorCode status = U_ZERO_ERROR;
            const auto pattern = stage.at("pattern").at("Regex").get<std::string>();
            splits.emplace_back(
                icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
            if (U_FAILURE(status) || !splits.back())
                throw std::invalid_argument("Krea 2 tokenizer split failed to compile");
        }
        for (const auto& [text, token] : model.at("vocab").items()) {
            const auto id = token.get<std::int32_t>();
            if (id < 0 || text.empty())
                throw std::invalid_argument("Krea 2 tokenizer has an invalid base entry");
            vocab.emplace(text, id);
        }
        for (const auto& item : json.at("added_tokens")) {
            const auto text = item.at("content").get<std::string>();
            const auto id = item.at("id").get<std::int32_t>();
            if (id < 0 || text.empty() || item.at("single_word") != false ||
                item.at("normalized") != false || item.at("lstrip") != false ||
                item.at("rstrip") != false)
                throw std::invalid_argument("Krea 2 tokenizer has an invalid added entry");
            added.emplace_back(text, id);
        }
        for (const auto& pair : model.at("merges")) {
            const auto left = pair.at(0).get<std::string>();
            const auto right = pair.at(1).get<std::string>();
            const auto key = pair_key(vocab.at(left), vocab.at(right));
            if (!merges.emplace(key, Merge{merges.size(), vocab.at(left + right)}).second)
                throw std::invalid_argument("Krea 2 tokenizer contains duplicate merges");
        }
        UChar32 next = 256;
        for (int byte = 0; byte < 256; ++byte) {
            const bool direct =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174);
            const UChar32 value = direct ? byte : next++;
            byte_ids[byte] = vocab.at(utf8(icu::UnicodeString(value)));
        }
    }

    void encode_base(std::string_view segment, std::vector<std::int32_t>& output,
                     std::size_t limit) const {
        if (segment.empty() || output.size() == limit)
            return;
        UErrorCode status = U_ZERO_ERROR;
        const auto* nfc = icu::Normalizer2::getNFCInstance(status);
        if (!nfc || U_FAILURE(status))
            throw std::runtime_error("Krea 2 tokenizer could not initialize NFC");
        const auto normalized = nfc->normalize(icu::UnicodeString::fromUTF8(segment), status);
        if (U_FAILURE(status))
            throw std::runtime_error("Krea 2 tokenizer could not normalize the input");
        std::vector<icu::UnicodeString> parts{normalized};
        for (const auto& split : splits) {
            std::vector<icu::UnicodeString> next;
            for (const auto& part : parts) {
                UErrorCode status = U_ZERO_ERROR;
                std::unique_ptr<icu::RegexMatcher> matcher(split->matcher(part, status));
                if (U_FAILURE(status))
                    throw std::runtime_error("Krea 2 tokenizer could not create a matcher");
                int32_t end = 0;
                while (matcher->find(status)) {
                    int32_t start = matcher->start(status);
                    if (end < start)
                        next.emplace_back(part, end, start - end);
                    end = matcher->end(status);
                    next.emplace_back(part, start, end - start);
                }
                if (U_FAILURE(status))
                    throw std::runtime_error("Krea 2 tokenizer Unicode split failed");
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
            const auto count = std::min(ids.size(), limit - output.size());
            output.insert(output.end(), ids.begin(), ids.begin() + count);
            if (output.size() == limit)
                break;
        }
    }
};

Tokenizer::Tokenizer(std::string_view document) : impl_(std::make_unique<Impl>(document)) {}
Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    std::vector<std::int32_t> ids;
    while (!text.empty() && ids.size() < limit) {
        std::size_t start = 0;
        const std::pair<std::string, std::int32_t>* match = nullptr;
        for (; start < text.size(); ++start) {
            const auto remaining = text.substr(start);
            for (const auto& token : impl_->added)
                if (remaining.compare(0, token.first.size(), token.first) == 0 &&
                    (!match || token.first.size() > match->first.size()))
                    match = &token;
            if (match)
                break;
        }
        impl_->encode_base(text.substr(0, start), ids, limit);
        if (!match || ids.size() == limit)
            break;
        ids.push_back(match->second);
        text.remove_prefix(start + match->first.size());
    }
    return ids;
}

} // namespace trtmc::krea2

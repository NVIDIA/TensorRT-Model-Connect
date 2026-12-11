/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/m2m_100/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_map>

namespace trtmc::m2m_100 {
using internal::ConfigKind;
inline const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Target token limit, nonpositive selects 128"},
    {"source_language_token_id", ConfigKind::I64, std::int64_t{-1},
     "Explicit encoder language token; negative selects default framing"},
    {"forced_bos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Optional forced first target token; negative leaves it unset"},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative temperature; decoder selects argmax"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Nonnegative top-k cutoff; decoder selects argmax"},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus probability cutoff; decoder selects argmax"},
    {"min_p", ConfigKind::F64, 0.0, "Minimum probability cutoff; decoder selects argmax"},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "Positive compatibility control; the decoder uses unpenalized logits"},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed; greedy translation does not sample"},
};

struct TranslationOptions {
    int32_t limit, source, target;
};
inline TranslationOptions translation_options(internal::ConfigView options, int32_t vocabulary) {
    internal::validate_config(fields, options);
    auto integer = [&](std::string_view name) {
        const auto v = *internal::config_get<std::int64_t>(options, fields, name);
        if (v < INT32_MIN || v > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " must fit signed int32");
        return static_cast<int32_t>(v);
    };
    auto number = [&](std::string_view name) {
        return *internal::config_get<double>(options, fields, name);
    };
    const auto temperature = number("temperature"), p = number("top_p"), min_p = number("min_p"),
               penalty = number("repetition_penalty");
    if (!(temperature >= 0 && temperature <= std::numeric_limits<float>::max()) ||
        integer("top_k") < 0 || !(p >= 0 && p <= 1) || !(min_p >= 0 && min_p <= 1) ||
        !(penalty > 0 && penalty <= std::numeric_limits<float>::max()))
        throw internal::ConfigError("m2m_100 invalid greedy generation controls");
    (void)integer("seed");
    const int32_t max_new = integer("max_new_tokens"), source = integer("source_language_token_id"),
                  target = integer("forced_bos_token_id");
    if (source >= vocabulary || target >= vocabulary)
        throw internal::ConfigError("m2m_100 language token outside vocabulary");
    return {max_new > 0 ? max_new : 128, source, target};
}

struct Languages {
    std::unordered_map<std::string, int32_t> ids;
    std::string source_default, target_default;
    int32_t select(std::optional<std::string_view> name, int32_t supplied,
                   const std::string& fallback) const {
        if (!name && supplied < 0 && !fallback.empty())
            name = fallback;
        if (name) {
            if (name->empty() || name->size() > 32)
                throw std::invalid_argument("m2m_100 invalid language tag");
            auto it = ids.find(std::string(*name));
            if (it == ids.end())
                throw std::invalid_argument("m2m_100 unsupported translation language");
            if (supplied >= 0 && it->second != supplied)
                throw internal::ConfigError("language name conflicts with explicit token ID");
            return it->second;
        }
        if (supplied < 0 || std::none_of(
                                ids.begin(), ids.end(),
                                [supplied](const auto& item) { return item.second == supplied; }))
            throw std::invalid_argument(
                "m2m_100 translation requires a supported source and target language");
        return supplied;
    }
};
Languages load_languages(const BundleReader&, const ITokenizer&,
                         const std::string& tokenizer_config, int32_t vocabulary);
} // namespace trtmc::m2m_100

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/m2m_100/runtime/plugin_helpers.h"

#include "families/m2m_100/runtime/request_tokens.h"
#include "families/m2m_100/runtime/translation.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::m2m_100 {

namespace {
nlohmann::json tokenizer_metadata(std::string_view text) {
    if (text.empty())
        return nlohmann::json::object();
    auto config = nlohmann::json::parse(text);
    if (!config.is_object())
        throw std::runtime_error("m2m_100 tokenizer_config.json must be an object");
    return config;
}
} // namespace

bool source_language_is_prefix(std::string_view tokenizer_config) {
    const auto config = tokenizer_metadata(tokenizer_config);
    const auto type = config.value("tokenizer_class", std::string{});
    if (type == "NllbTokenizer" || type == "NllbTokenizerFast")
        return !config.value("legacy_behaviour", false);
    return true;
}

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::string require_text_section(const BundleReader& bundle, std::string_view name) {
    const auto& data = require_section(bundle, name);
    return {data.begin(), data.end()};
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const std::vector<char>& plan,
                                        const char* label) {
    auto engine = backend.create_module(plan.data(), plan.size(), {});
    if (engine == nullptr || !engine->ok())
        throw std::runtime_error(std::string("m2m_100 failed to load ") + label);
    engine->set_timing_label(label);
    return engine;
}

std::shared_ptr<ITokenizer> create_tokenizer(const BundleReader& bundle) {
    const auto& data = require_section(bundle, "tokenizer.json");
    auto tokenizer = CreateSentencePieceBpeTokenizer(data.data(), data.size(), true);
    if (tokenizer == nullptr)
        throw std::runtime_error("m2m_100 SentencePiece-BPE tokenizer construction failed");
    return std::shared_ptr<ITokenizer>(std::move(tokenizer));
}

Languages load_languages(const BundleReader& bundle, const ITokenizer& tokenizer,
                         const std::string& tokenizer_config, int32_t vocabulary) {
    const auto config = tokenizer_metadata(tokenizer_config);
    Languages languages;
    const auto type = config.value("tokenizer_class", std::string{});
    if (type == "NllbTokenizer" || type == "NllbTokenizerFast")
        languages.source_default = "eng_Latn";
    if (type == "M2M100Tokenizer")
        languages.source_default = "en";
    if (config.contains("src_lang") && config["src_lang"].is_string())
        languages.source_default = config["src_lang"].get<std::string>();
    if (config.contains("tgt_lang") && config["tgt_lang"].is_string())
        languages.target_default = config["tgt_lang"].get<std::string>();
    auto add = [&](const nlohmann::json& entry) {
        const auto token =
            entry.is_string() ? entry.get<std::string>() : entry.value("content", std::string{});
        const bool nllb = token.size() == 8 && token[3] == '_' && token[4] >= 'A' &&
                          token[4] <= 'Z' &&
                          std::all_of(token.begin(), token.begin() + 3,
                                      [](char c) { return c >= 'a' && c <= 'z'; }) &&
                          std::all_of(token.begin() + 5, token.end(),
                                      [](char c) { return c >= 'a' && c <= 'z'; });
        const bool m2m = token.size() >= 6 && token.size() <= 12 &&
                         token.compare(0, 2, "__") == 0 &&
                         token.compare(token.size() - 2, 2, "__") == 0;
        if (!nllb && !m2m)
            return;
        const auto id = tokenizer.id_for_token(token);
        if (id < 0)
            return;
        if (id >= vocabulary)
            throw std::runtime_error("m2m_100 tokenizer language ID outside decoder vocabulary");
        languages.ids.emplace(token, id);
        if (m2m)
            languages.ids.emplace(token.substr(2, token.size() - 4), id);
    };
    if (bundle.find_section("special_tokens_map.json")) {
        const auto map =
            nlohmann::json::parse(require_text_section(bundle, "special_tokens_map.json"));
        for (const auto& entry : map.value("additional_special_tokens", nlohmann::json::array()))
            add(entry);
    }
    if (languages.ids.empty()) {
        auto data = nlohmann::json::parse(require_text_section(bundle, "tokenizer.json"));
        for (const auto& entry : data.value("added_tokens", nlohmann::json::array()))
            if (entry.value("special", false))
                add(entry);
    }
    return languages;
}

} // namespace trtmc::m2m_100

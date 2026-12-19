/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "audio_helpers.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc {

std::int32_t magpie_runtime_integer(const nlohmann::json& document, const char* name) {
    const auto& value = document.at(name);
    if (!value.is_number_integer() ||
        (value.is_number_unsigned()
             ? value.get<std::uint64_t>() > INT32_MAX
             : value.get<std::int64_t>() < INT32_MIN || value.get<std::int64_t>() > INT32_MAX))
        throw std::runtime_error(std::string("invalid signed Magpie runtime integer: ") + name);
    return value.get<std::int32_t>();
}

MagpieTTSConfig build_magpie_config(const std::string& json) {
    const auto document = nlohmann::json::parse(json);
    MagpieTTSConfig magpie_cfg;
    magpie_cfg.sample_rate = magpie_runtime_integer(document, "sample_rate");
    magpie_cfg.hidden_size = magpie_runtime_integer(document, "hidden_size");
    magpie_cfg.num_codebooks = magpie_runtime_integer(document, "num_codebooks");
    magpie_cfg.codebook_size = magpie_runtime_integer(document, "codebook_size");
    magpie_cfg.frames_per_second = document.at("frames_per_second").get<float>();
    magpie_cfg.num_speakers = magpie_runtime_integer(document, "num_speakers");
    magpie_cfg.encoder_layers = magpie_runtime_integer(document, "encoder_layers");
    magpie_cfg.decoder_layers = magpie_runtime_integer(document, "decoder_layers");
    magpie_cfg.text_vocab_size = magpie_runtime_integer(document, "text_vocab_size");
    magpie_cfg.max_source_positions = magpie_runtime_integer(document, "max_source_positions");
    magpie_cfg.xa_n_heads = magpie_runtime_integer(document, "xa_n_heads");
    magpie_cfg.xa_d_head = magpie_runtime_integer(document, "xa_d_head");
    magpie_cfg.temperature = document.at("temperature").get<float>();
    magpie_cfg.top_k = magpie_runtime_integer(document, "top_k");
    magpie_cfg.greedy = document.at("greedy").get<bool>();
    magpie_cfg.cfg_scale = document.at("cfg_scale").get<float>();
    magpie_cfg.finished_limit_with_eot =
        magpie_runtime_integer(document, "finished_limit_with_eot");
    magpie_cfg.enable_finished_limit_stop = document.at("enable_finished_limit_stop").get<bool>();
    const auto& seed = document.at("seed");
    if (!seed.is_number_integer() ||
        (seed.is_number_unsigned() && seed.get<uint64_t>() > INT64_MAX))
        throw std::runtime_error("invalid Magpie bundle seed");
    magpie_cfg.seed = seed.get<int64_t>();
    if (magpie_cfg.sample_rate <= 0 || magpie_cfg.hidden_size <= 0 ||
        magpie_cfg.num_codebooks <= 0 || magpie_cfg.codebook_size <= 0 ||
        magpie_cfg.encoder_layers <= 0 || magpie_cfg.decoder_layers <= 0 ||
        magpie_cfg.max_source_positions <= 0)
        throw std::runtime_error("Magpie runtime.json does not match its runtime contract");
    if (magpie_cfg.num_codebooks != 8 || magpie_cfg.codebook_size < 2024 ||
        magpie_cfg.codebook_size > INT32_MAX / magpie_cfg.num_codebooks ||
        (!magpie_cfg.greedy && (magpie_cfg.top_k <= 0 || magpie_cfg.temperature <= 0)) ||
        magpie_cfg.num_speakers < 1 || magpie_cfg.text_vocab_size < 1 ||
        magpie_cfg.xa_n_heads < 1 || magpie_cfg.xa_d_head < 1 ||
        magpie_cfg.xa_n_heads > INT32_MAX / magpie_cfg.xa_d_head ||
        !std::isfinite(magpie_cfg.frames_per_second) || magpie_cfg.frames_per_second <= 0 ||
        !std::isfinite(magpie_cfg.temperature) || !std::isfinite(magpie_cfg.cfg_scale))
        throw std::runtime_error(
            "Magpie bundle has invalid codec, cross-attention or sampling geometry");
    return magpie_cfg;
}

void allocate_cross_kv_buffers(int32_t num_layers, std::size_t buf_size,
                               std::vector<MagpieCudaBuffer>& cross_k,
                               std::vector<MagpieCudaBuffer>& cross_v) {
    cross_k.reserve(static_cast<std::size_t>(num_layers));
    cross_v.reserve(static_cast<std::size_t>(num_layers));
    for (int32_t i = 0; i < num_layers; ++i) {
        cross_k.emplace_back(buf_size);
        cross_v.emplace_back(buf_size);
    }
}

std::shared_ptr<ITokenizer> make_ipa_tok(const BundleReader& bundle) {
    const auto require = [&bundle](const char* name) {
        const auto* section = bundle.find_section(name);
        if (section == nullptr || section->length == 0)
            throw std::runtime_error("Magpie bundle section is missing: " + std::string(name));
        return bundle.read_section(name);
    };
    const auto& phoneme = require("ipa.phonemes");
    const auto& vocab = require("ipa.vocab");
    const auto& heteronyms = require("ipa.heteronyms");
    const auto& config = require("ipa.config");
    auto tokenizer =
        CreateIpaTokenizer(phoneme.data(), phoneme.size(), heteronyms.data(), heteronyms.size(),
                           vocab.data(), vocab.size(), config.data(), config.size());
    if (!tokenizer)
        throw std::runtime_error("Magpie IPA tokenizer sections are invalid");
    return tokenizer;
}

} // namespace trtmc

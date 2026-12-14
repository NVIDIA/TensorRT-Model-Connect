/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ernie/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::ernie {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("ERNIE bundle lacks non-empty section: ") + name);
    return bundle.read_section(name);
}

std::int32_t require_int32(const nlohmann::json& obj, const char* key, std::int64_t minimum,
                           std::int64_t maximum) {
    if (!obj.contains(key) || !obj.at(key).is_number_integer())
        throw std::invalid_argument(std::string("ERNIE runtime.json requires integer ") + key);
    const auto& item = obj.at(key);
    if (item.is_number_unsigned()) {
        const auto u = item.get<std::uint64_t>();
        if (minimum > 0 && u < static_cast<std::uint64_t>(minimum))
            throw std::invalid_argument(std::string("ERNIE runtime.json out-of-range ") + key);
        if (maximum < 0 || u > static_cast<std::uint64_t>(maximum))
            throw std::invalid_argument(std::string("ERNIE runtime.json out-of-range ") + key);
        return static_cast<std::int32_t>(u);
    }
    const auto s = item.get<std::int64_t>();
    if (s < minimum || s > maximum)
        throw std::invalid_argument(std::string("ERNIE runtime.json out-of-range ") + key);
    return static_cast<std::int32_t>(s);
}

RuntimeSettings load_settings(const BundleReader& bundle) {
    const auto bytes = require_section(bundle, "runtime.json");
    nlohmann::json obj;
    try {
        obj = nlohmann::json::parse(bytes.begin(), bytes.end());
    } catch (const std::exception& ex) {
        throw std::invalid_argument(std::string("ERNIE runtime.json parse error: ") + ex.what());
    }
    if (!obj.is_object())
        throw std::invalid_argument("ERNIE runtime.json must be a JSON object");

    constexpr std::int64_t kMaxI32 = std::numeric_limits<std::int32_t>::max();
    RuntimeSettings settings;
    settings.primary_task = bundle.info().task;
    settings.hidden_size = require_int32(obj, "hidden_size", 1, kMaxI32);
    settings.vocab_size = require_int32(obj, "vocab_size", 1, kMaxI32);
    settings.max_sequence_length = require_int32(obj, "max_sequence_length", 2, kMaxI32);
    settings.cls_token_id = require_int32(obj, "cls_token_id", 0, settings.vocab_size - 1);
    settings.sep_token_id = require_int32(obj, "sep_token_id", 0, settings.vocab_size - 1);
    settings.pad_token_id = require_int32(obj, "pad_token_id", 0, settings.vocab_size - 1);
    return settings;
}

} // namespace
} // namespace trtmc::ernie

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ernie does not support --kv-cache-size");
    auto settings = trtmc::ernie::load_settings(context.reader);
    const auto tok_bytes = trtmc::ernie::require_section(context.reader, "tokenizer.json");
    auto tokenizer = trtmc::ernie::WordPieceTokenizer::load(tok_bytes.data(), tok_bytes.size(),
                                                            settings.vocab_size);
    const auto plan = trtmc::ernie::require_section(context.reader, "engine.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("ERNIE engine failed to load");
    return new trtmc::ernie::EncoderPipeline(std::move(engine), std::move(tokenizer),
                                             std::move(settings));
}

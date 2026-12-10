/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roc_bert/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::roc_bert {
namespace {

struct DuplicateKeyChecker : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    bool duplicate_found{false};
    std::string duplicate_key;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        scopes.emplace_back();
        return true;
    }
    bool key(string_t& val) override {
        if (!scopes.empty() && !scopes.back().insert(val).second) {
            duplicate_found = true;
            duplicate_key = val;
            return false;
        }
        return true;
    }
    bool end_object() override {
        if (!scopes.empty())
            scopes.pop_back();
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception&) override {
        return false;
    }
};

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("RoCBert bundle lacks non-empty section: ") + name);
    return bundle.read_section(name);
}

std::int32_t require_int32(const nlohmann::json& obj, const char* key, std::int64_t minimum,
                           std::int64_t maximum) {
    if (!obj.contains(key) || !obj.at(key).is_number_integer())
        throw std::invalid_argument(std::string("RoCBert runtime.json requires integer ") + key);
    const auto& item = obj.at(key);
    if (item.is_number_unsigned()) {
        const auto u = item.get<std::uint64_t>();
        if (minimum > 0 && u < static_cast<std::uint64_t>(minimum))
            throw std::invalid_argument(std::string("RoCBert runtime.json out-of-range ") + key);
        if (maximum < 0 || u > static_cast<std::uint64_t>(maximum))
            throw std::invalid_argument(std::string("RoCBert runtime.json out-of-range ") + key);
        return static_cast<std::int32_t>(u);
    }
    const auto s = item.get<std::int64_t>();
    if (s < minimum || s > maximum)
        throw std::invalid_argument(std::string("RoCBert runtime.json out-of-range ") + key);
    return static_cast<std::int32_t>(s);
}

RuntimeSettings load_settings(const BundleReader& bundle) {
    const auto bytes = require_section(bundle, "runtime.json");
    if (std::memchr(bytes.data(), '\0', bytes.size()) != nullptr)
        throw std::invalid_argument("RoCBert runtime.json contains raw NUL byte");

    DuplicateKeyChecker dup_checker;
    if (!nlohmann::json::sax_parse(bytes.begin(), bytes.end(), &dup_checker)) {
        if (dup_checker.duplicate_found)
            throw std::invalid_argument("RoCBert runtime.json contains duplicate key: " +
                                        dup_checker.duplicate_key);
        throw std::invalid_argument("RoCBert runtime.json parse error");
    }

    const auto obj = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (!obj.is_object())
        throw std::invalid_argument("RoCBert runtime.json must be a JSON object");

    constexpr std::int64_t kMaxI32 = std::numeric_limits<std::int32_t>::max();
    RuntimeSettings settings;
    settings.primary_task = bundle.info().task;
    if (!obj.contains("vocabulary_id") || !obj.at("vocabulary_id").is_string() ||
        obj.at("vocabulary_id").get<std::string>().empty()) {
        throw std::invalid_argument("RoCBert runtime.json requires non-empty vocabulary_id");
    }
    settings.vocabulary_id = obj.at("vocabulary_id").get<std::string>();
    settings.hidden_size = require_int32(obj, "hidden_size", 1, kMaxI32);
    settings.vocab_size = require_int32(obj, "vocab_size", 5, kMaxI32);
    settings.shape_vocab_size = require_int32(obj, "shape_vocab_size", 1, kMaxI32);
    settings.pronunciation_vocab_size = require_int32(obj, "pronunciation_vocab_size", 1, kMaxI32);
    settings.max_sequence_length = require_int32(obj, "max_sequence_length", 3, 65536);
    settings.pad_token_id = require_int32(obj, "pad_token_id", 0, settings.vocab_size - 1);
    settings.unk_token_id = require_int32(obj, "unk_token_id", 0, settings.vocab_size - 1);
    settings.cls_token_id = require_int32(obj, "cls_token_id", 0, settings.vocab_size - 1);
    settings.sep_token_id = require_int32(obj, "sep_token_id", 0, settings.vocab_size - 1);
    settings.mask_token_id = require_int32(obj, "mask_token_id", 0, settings.vocab_size - 1);
    settings.shape_unk_id = require_int32(obj, "shape_unk_id", 0, settings.shape_vocab_size - 1);
    settings.pronunciation_unk_id =
        require_int32(obj, "pronunciation_unk_id", 0, settings.pronunciation_vocab_size - 1);
    return settings;
}

} // namespace
} // namespace trtmc::roc_bert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("roc_bert does not support --kv-cache-size");
    if (context.reader.info().family != "roc_bert" || context.reader.info().backend != "trt")
        throw std::invalid_argument("RoCBert bundle header disagrees with roc_bert/trt plugin");
    auto settings = trtmc::roc_bert::load_settings(context.reader);
    const auto tok_bytes = trtmc::roc_bert::require_section(context.reader, "tokenizer.json");
    auto tokenizer = trtmc::roc_bert::RoCBertTokenizer::load(
        tok_bytes.data(), tok_bytes.size(), settings.vocab_size, settings.shape_vocab_size,
        settings.pronunciation_vocab_size);
    // Bundle magic, version, and section bounds are validated by core BundleReader before
    // FamilyLoader invokes trtmc_create_family; TensorRT serialized plans follow the repository's
    // trusted-bundle trust boundary documented in README.md and families/roc_bert/README.md.
    const auto plan = trtmc::roc_bert::require_section(context.reader, "engine.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("RoCBert engine failed to load");
    return new trtmc::roc_bert::RoCBertPipeline(std::move(engine), std::move(tokenizer),
                                                std::move(settings));
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/shieldgemma2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::shieldgemma2 {
namespace {

nlohmann::json parse_json_no_duplicates(const std::vector<char>& bytes) {
    std::vector<std::unordered_set<std::string>> key_stack;
    const nlohmann::json::parser_callback_t cb = [&](int, nlohmann::json::parse_event_t event,
                                                     nlohmann::json& parsed) -> bool {
        if (event == nlohmann::json::parse_event_t::object_start) {
            key_stack.emplace_back();
        } else if (event == nlohmann::json::parse_event_t::object_end) {
            if (!key_stack.empty())
                key_stack.pop_back();
        } else if (event == nlohmann::json::parse_event_t::key) {
            if (key_stack.empty() || !key_stack.back().insert(parsed.get<std::string>()).second)
                throw std::runtime_error("shieldgemma2 runtime.json contains duplicate key: " +
                                         parsed.get<std::string>());
        }
        return true;
    };
    return nlohmann::json::parse(bytes.begin(), bytes.end(), cb);
}

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("shieldgemma2 bundle section is missing or empty: " +
                                 std::string(name));
    return bundle.read_section(name);
}

std::int32_t require_nonneg_i32(const nlohmann::json& obj, const char* key,
                                std::int32_t min_value = 0) {
    const auto& value = obj.at(key);
    if (!value.is_number_unsigned())
        throw std::runtime_error(std::string("shieldgemma2 runtime.json invalid integer: ") + key);
    const auto raw = value.get<std::uint64_t>();
    if (raw > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::runtime_error(std::string("shieldgemma2 runtime.json integer overflow: ") + key);
    const auto result = static_cast<std::int32_t>(raw);
    if (result < min_value)
        throw std::runtime_error(std::string("shieldgemma2 runtime.json integer below min: ") +
                                 key);
    return result;
}

float require_finite_f32(const nlohmann::json& obj, const char* key, bool positive = false) {
    const auto& value = obj.at(key);
    if (!value.is_number())
        throw std::runtime_error(std::string("shieldgemma2 runtime.json invalid number: ") + key);
    const double raw = value.get<double>();
    if (!std::isfinite(raw) || std::abs(raw) > std::numeric_limits<float>::max())
        throw std::runtime_error(std::string("shieldgemma2 runtime.json out-of-range float: ") +
                                 key);
    const auto result = static_cast<float>(raw);
    if (positive && result <= 0.0F)
        throw std::runtime_error(std::string("shieldgemma2 runtime.json must be positive: ") + key);
    return result;
}

std::array<float, 3> require_f32_triple(const nlohmann::json& obj, const char* key,
                                        bool positive = false) {
    const auto& arr = obj.at(key);
    if (!arr.is_array() || arr.size() != 3)
        throw std::runtime_error(std::string("shieldgemma2 runtime.json must be 3-list: ") + key);
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        if (!arr[i].is_number())
            throw std::runtime_error(std::string("shieldgemma2 runtime.json non-numeric in: ") +
                                     key);
        const double raw = arr[i].get<double>();
        if (!std::isfinite(raw) || std::abs(raw) > std::numeric_limits<float>::max())
            throw std::runtime_error(std::string("shieldgemma2 runtime.json invalid float in: ") +
                                     key);
        const auto val = static_cast<float>(raw);
        if (positive && (val <= 0.0F || !std::isfinite(1.0F / val)))
            throw std::runtime_error(std::string("shieldgemma2 runtime.json invalid std in: ") +
                                     key);
        out[i] = val;
    }
    return out;
}

std::string require_nonempty_string(const nlohmann::json& obj, const char* key) {
    const auto& value = obj.at(key);
    if (!value.is_string())
        throw std::runtime_error(std::string("shieldgemma2 runtime.json invalid string: ") + key);
    auto text = value.get<std::string>();
    if (text.empty())
        throw std::runtime_error(std::string("shieldgemma2 runtime.json empty string: ") + key);
    return text;
}

std::vector<float> parse_embeddings(const std::vector<char>& bytes) {
    if (bytes.size() % sizeof(float) != 0)
        throw std::runtime_error("shieldgemma2 policy_embeddings.bin size is not float32-aligned");
    std::vector<float> values(bytes.size() / sizeof(float));
    if (!bytes.empty())
        std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

std::string require_task(const BundleReader& bundle) {
    const auto& task = bundle.info().task;
    if (task != internal::IImageToClassScores::kTask)
        throw std::runtime_error("shieldgemma2 bundle declares unsupported task: " + task);
    return task;
}

} // namespace

RuntimeConfig parse_runtime_config(const std::vector<char>& bytes) {
    const auto root = parse_json_no_duplicates(bytes);
    if (!root.is_object())
        throw std::runtime_error("shieldgemma2 runtime.json must be a JSON object");

    RuntimeConfig config;
    config.vocabulary_id = require_nonempty_string(root, "vocabulary_id");
    config.hidden_size = require_nonneg_i32(root, "hidden_size", 1);
    config.mm_tokens_per_image = require_nonneg_i32(root, "mm_tokens_per_image", 1);
    config.sliding_window = require_nonneg_i32(root, "sliding_window", 1);
    config.min_seq_len = require_nonneg_i32(root, "min_seq_len", 1);
    config.max_seq_len = require_nonneg_i32(root, "max_seq_len", config.min_seq_len);

    const auto& prep = root.at("preprocess");
    if (!prep.is_object())
        throw std::runtime_error("shieldgemma2 runtime.json preprocess must be an object");
    config.preprocess.image_height = require_nonneg_i32(prep, "image_height", 1);
    config.preprocess.image_width = require_nonneg_i32(prep, "image_width", 1);
    config.preprocess.resample = require_nonneg_i32(prep, "resample", 0);
    config.preprocess.rescale_factor = require_finite_f32(prep, "rescale_factor", true);
    config.preprocess.image_mean = require_f32_triple(prep, "image_mean", false);
    config.preprocess.image_std = require_f32_triple(prep, "image_std", true);

    const auto& policies = root.at("policies");
    if (!policies.is_array() || policies.empty())
        throw std::runtime_error("shieldgemma2 runtime.json policies must be a nonempty array");
    config.policies.reserve(policies.size());
    for (const auto& entry : policies) {
        if (!entry.is_object())
            throw std::runtime_error("shieldgemma2 policy entry must be an object");
        PolicyDescriptor desc;
        desc.name = require_nonempty_string(entry, "name");
        desc.seq_len = require_nonneg_i32(entry, "seq_len", 1);
        desc.image_start = require_nonneg_i32(entry, "image_start", 0);
        desc.image_count = require_nonneg_i32(entry, "image_count", 1);
        desc.embedding_offset = require_nonneg_i32(entry, "embedding_offset", 0);
        desc.text_token_count = require_nonneg_i32(entry, "text_token_count", 0);
        config.policies.push_back(std::move(desc));
    }
    return config;
}

} // namespace trtmc::shieldgemma2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("shieldgemma2 does not support --kv-cache-size");
    const auto config_bytes = trtmc::shieldgemma2::require_section(context.reader, "runtime.json");
    const auto emb_bytes =
        trtmc::shieldgemma2::require_section(context.reader, "policy_embeddings.bin");
    const auto vision_plan = trtmc::shieldgemma2::require_section(context.reader, "vision.plan");
    const auto decoder_plan = trtmc::shieldgemma2::require_section(context.reader, "decoder.plan");

    auto config = trtmc::shieldgemma2::parse_runtime_config(config_bytes);
    auto embeddings = trtmc::shieldgemma2::parse_embeddings(emb_bytes);
    auto primary_task = trtmc::shieldgemma2::require_task(context.reader);

    trtmc::ModuleCreateOptions options{};
    auto vision = context.backend.create_module(vision_plan.data(), vision_plan.size(), options);
    if (!vision || !vision->ok())
        throw std::runtime_error("shieldgemma2 vision engine failed to load");
    auto decoder = context.backend.create_module(decoder_plan.data(), decoder_plan.size(), options);
    if (!decoder || !decoder->ok())
        throw std::runtime_error("shieldgemma2 decoder engine failed to load");

    return new trtmc::shieldgemma2::Pipeline(std::move(vision), std::move(decoder),
                                             std::move(config), std::move(embeddings),
                                             std::move(primary_task));
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/squeezebert/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::squeezebert {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0) {
        throw std::runtime_error("missing SqueezeBERT bundle section: " + std::string(name));
    }
    return bundle.read_section(name);
}

nlohmann::json read_json(const BundleReader& bundle, const char* name) {
    const auto bytes = require_section(bundle, name);
    if (std::find(bytes.begin(), bytes.end(), '\0') != bytes.end()) {
        throw std::runtime_error("invalid SqueezeBERT JSON section: " + std::string(name));
    }
    return nlohmann::json::parse(bytes.begin(), bytes.end());
}

int32_t read_int(const nlohmann::json& json, const char* key, uint64_t minimum) {
    const auto& value = json.at(key);
    if (!value.is_number_unsigned() || value.get<uint64_t>() < minimum ||
        value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("invalid SqueezeBERT runtime field: " + std::string(key));
    }
    return value.get<int32_t>();
}

RuntimeConfig runtime_config(const BundleReader& bundle) {
    const auto json = read_json(bundle, "runtime.json");
    const RuntimeConfig config{read_int(json, "max_sequence_length", 2),
                               read_int(json, "hidden_size", 1), read_int(json, "vocab_size", 1),
                               read_int(json, "pad_token_id", 0)};
    if (config.pad_id >= config.vocab_size) {
        throw std::runtime_error("invalid SqueezeBERT runtime pad_token_id");
    }
    return config;
}

} // namespace
} // namespace trtmc::squeezebert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::squeezebert;
    const auto& task = context.reader.info().task;
    if (task != trtmc::internal::ITextToTokenFeatures::kTask &&
        task != trtmc::internal::ITextToPooledFeatures::kTask) {
        throw std::invalid_argument("unsupported SqueezeBERT task");
    }
    if (context.kv_cache_size_bytes != 0) {
        throw std::invalid_argument("squeezebert does not support --kv-cache-size");
    }
    const auto config = runtime_config(context.reader);
    Tokenizer tokenizer(read_json(context.reader, "tokenizer.json"), config.vocab_size,
                        config.pad_id);
    const auto plan = require_section(context.reader, "model.plan");
    auto encoder = context.backend.create_module(plan.data(), plan.size(), {});
    return new Pipeline(std::move(encoder), std::move(tokenizer), config, task);
}

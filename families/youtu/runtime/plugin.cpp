/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/youtu/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace youtu = trtmc::youtu;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("youtu does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("youtu missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("youtu unsupported runtime schema");
    youtu::Config config;
    const auto& vocab_size = json.at("vocab_size");
    if (!vocab_size.is_number_integer() || vocab_size <= 0 ||
        vocab_size > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("youtu invalid model vocabulary size");
    config.vocab_size = vocab_size.get<std::int32_t>();
    config.num_layers = json.at("num_layers");
    config.key_width = json.at("key_width");
    config.value_width = json.at("value_width");
    config.max_sequence_length = json.at("max_sequence_length");
    config.bos_token_id = json.at("bos_token_id");
    config.eos_token_id = json.at("eos_token_id");
    // Bundles built before fp16 support have no precision field and an FP32 cache.
    const auto precision = json.value("precision", std::string("fp32"));
    if (precision != "fp32" && precision != "fp16")
        throw std::invalid_argument("youtu runtime.json precision must be fp16 or fp32");
    config.cache_dtype = precision == "fp16" ? trtmc::DType::kFloat16 : trtmc::DType::kFloat32;
    const auto plan = section("decoder.plan");
    const auto tokenizer = section("tokenizer.json");
    auto native_tokenizer =
        youtu::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), config.vocab_size, true);
    return new youtu::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                               std::move(native_tokenizer), config);
}

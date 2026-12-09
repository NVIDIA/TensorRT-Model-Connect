/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xlstm/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <nlohmann/json.hpp>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace xlstm = trtmc::xlstm;
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("xlstm does not support --kv-cache-size");
    const auto runtime = context.reader.read_section("runtime.json");
    const auto json = nlohmann::json::parse(runtime);
    if (json.at("schema_version") != 1)
        throw std::invalid_argument("xlstm unknown runtime schema");
    const auto get = [&](const char* name, std::int32_t minimum = 1) {
        const auto& field = json.at(name);
        if (!field.is_number_integer() || field < minimum ||
            field > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument(std::string("xlstm invalid runtime field: ") + name);
        return field.get<std::int32_t>();
    };
    const xlstm::Config config{
        get("layers"),
        get("heads"),
        get("query_head"),
        get("value_head"),
        get("vocab"),
        get("bos", 0),
        get("eos", 0),
        get("max_sequence_length", 2),
        json.at("prepend_bos").get<bool>(),
    };
    const auto serialized = context.reader.read_section("tokenizer.json");
    xlstm::Tokenizer tokenizer({serialized.data(), serialized.size()}, config.vocab);
    const auto plan = context.reader.read_section("engine.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    return new xlstm::Pipeline(std::move(engine), std::move(tokenizer), config);
}

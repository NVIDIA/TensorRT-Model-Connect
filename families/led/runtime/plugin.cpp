/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/led/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::led {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || found->length == 0)
        throw std::runtime_error(std::string("led missing bundle section: ") + name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> engine(const FamilyContext& context, const char* name) {
    const auto plan = section(context.reader, name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("led could not load ") + name);
    module->set_timing_label(std::string("led ") + name);
    return module;
}

} // namespace
} // namespace trtmc::led

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace pg = trtmc::led;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("led does not support --kv-cache-size");
    const auto data = pg::section(context.reader, "runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("led unsupported runtime schema");
    pg::Config config;
    config.hidden_size = json.at("hidden_size").get<std::int32_t>();
    config.vocab_size = json.at("vocab_size").get<std::int32_t>();
    config.decoder_layers = json.at("decoder_layers").get<std::int32_t>();
    config.max_source_length = json.at("max_source_length").get<std::int32_t>();
    config.max_decode_length = json.at("max_decode_length").get<std::int32_t>();
    config.decoder_start_token_id = json.at("decoder_start_token_id").get<std::int32_t>();
    config.eos_token_id = json.at("eos_token_id").get<std::int32_t>();
    config.pad_token_id = json.at("pad_token_id").get<std::int32_t>();
    const auto tokenizer_data = pg::section(context.reader, "tokenizer.json");
    auto tokenizer = pg::CreateBpeTokenizer(tokenizer_data.data(), tokenizer_data.size(), true);
    return new pg::Pipeline(pg::engine(context, "encoder.plan"),
                            pg::engine(context, "decoder.plan"), std::move(tokenizer), config);
}

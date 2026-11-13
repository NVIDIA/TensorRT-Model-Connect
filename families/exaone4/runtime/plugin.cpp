/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/exaone4/runtime/pipeline.h"
#include "families/exaone4/runtime/plan_storage.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <deque>
#include <future>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("exaone4 does not support --kv-cache-size");
    const auto value = nlohmann::json::parse(context.reader.read_section("runtime.json"));
    if (value.at("schema_version").get<int>() != 2 || value.at("plan_encoding") != "zstd")
        throw std::invalid_argument("exaone4 unsupported runtime schema");
    trtmc::exaone4::Config config;
    config.vocab_size = value.at("vocab_size");
    config.hidden_size = value.at("hidden_size");
    config.num_layers = value.at("num_layers");
    config.kv_width = value.at("kv_width");
    config.max_sequence_length = value.at("max_sequence_length");
    config.bos_token_id = value.at("bos_token_id");
    config.eos_token_id = value.at("eos_token_id");
    std::vector<std::string> sections{"embedding.plan.zst"};
    for (const auto& block : value.at("blocks"))
        sections.push_back(block.at("section"));
    sections.push_back("head.plan.zst");
    auto read_ahead = [&](const std::string& name) {
        return std::async(std::launch::async, [reader = context.reader, name] {
            return reader.read_section(name);
        });
    };
    std::vector<std::unique_ptr<trtmc::ITrtModule>> modules;
    std::deque<std::future<trtmc::exaone4::DecodedPlan>> decoded;
    auto pending = read_ahead(sections.front());
    auto create_module = [&] {
        auto plan = decoded.front().get();
        decoded.pop_front();
        modules.push_back(context.backend.create_module(plan.data.get(), plan.size, {}));
    };
    for (std::size_t i = 0; i < sections.size(); ++i) {
        auto encoded = pending.get();
        if (i + 1 < sections.size())
            pending = read_ahead(sections[i + 1]);
        const auto expected = value.at("plan_sizes").at(sections[i]).get<std::uint64_t>();
        decoded.push_back(std::async(std::launch::async,
            [encoded = std::move(encoded), expected] {
                return trtmc::exaone4::decode_plan(encoded, expected);
            }));
        // Bound CPU work and buffers to two plans. Backend calls stay on this thread.
        if (decoded.size() == 2)
            create_module();
    }
    while (!decoded.empty())
        create_module();
    auto embedding = std::move(modules.front());
    std::vector<trtmc::exaone4::Block> blocks;
    for (std::size_t i = 0; i < value.at("blocks").size(); ++i) {
        const auto& block = value.at("blocks").at(i);
        blocks.push_back({block.at("first"), block.at("last"), std::move(modules[i + 1])});
    }
    auto head = std::move(modules.back());
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::exaone4::Pipeline(std::move(embedding), std::move(blocks), std::move(head),
        trtmc::exaone4::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true), config);
}

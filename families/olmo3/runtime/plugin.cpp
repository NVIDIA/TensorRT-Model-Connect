/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo3/runtime/kv_cache.h"
#include "families/olmo3/runtime/pipeline.h"
#include "families/olmo3/runtime/tensor_names.h"
#include "families/olmo3/runtime/tokenizer.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::olmo3 {
namespace {

using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;

struct RuntimeConfig {
    PipelineConfig pipeline;
    std::int32_t kv_width;
    std::int32_t max_cache;
    DType dtype;
};

std::vector<char> section(const BundleReader& bundle, std::string_view name) {
    const auto* entry = bundle.find_section(name);
    if (entry == nullptr || entry->length == 0)
        throw std::runtime_error("Olmo 3 bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t integer(const Json& value, std::int32_t minimum, std::int32_t maximum) {
    if (!value.is_number_integer() || value < minimum || value > maximum)
        throw std::runtime_error("Olmo 3 runtime.json integer out of range");
    return value.get<std::int32_t>();
}

RuntimeConfig read_config(const BundleReader& bundle) {
    const auto bytes = section(bundle, "runtime.json");
    std::vector<std::unordered_set<std::string>> keys;
    const auto reject_duplicates = [&](int, Json::parse_event_t event, Json& parsed) {
        if (event == Json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == Json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == Json::parse_event_t::key &&
                 !keys.back().insert(parsed.get<std::string>()).second)
            throw std::runtime_error("Olmo 3 runtime.json contains a duplicate key");
        return true;
    };
    const auto info = Json::parse(bytes.begin(), bytes.end(), reject_duplicates);
    if (!info.is_object() || info.size() != 8)
        throw std::runtime_error("Olmo 3 runtime.json has an unexpected field set");
    RuntimeConfig cfg;
    constexpr auto max_int = std::numeric_limits<std::int32_t>::max();
    cfg.pipeline.vocab_size = integer(info.at("vocab_size"), 1, max_int);
    cfg.pipeline.num_layers = integer(info.at("num_hidden_layers"), 1, max_int);
    cfg.kv_width = integer(info.at("kv_width"), 1, max_int);
    cfg.max_cache = integer(info.at("max_cache_length"), 1, 65536);
    cfg.pipeline.prefill_chunk_rows =
        integer(info.at("prefill_chunk_rows"), 1, std::min(cfg.max_cache, 128));
    const auto& eos = info.at("eos_token_ids");
    if (!eos.is_array() || eos.empty())
        throw std::runtime_error("Olmo 3 runtime.json must declare EOS token IDs");
    std::unordered_set<std::int32_t> seen;
    for (const auto& value : eos) {
        const auto id = integer(value, 0, cfg.pipeline.vocab_size - 1);
        if (!seen.insert(id).second)
            throw std::runtime_error("Olmo 3 runtime.json repeats an EOS ID");
        cfg.pipeline.eos_token_ids.push_back(id);
    }
    const auto& precision = info.at("precision");
    if (precision == "bf16")
        cfg.dtype = DType::kBFloat16;
    else if (precision == "fp32")
        cfg.dtype = DType::kFloat32;
    else
        throw std::runtime_error("Olmo 3 runtime.json precision must be bf16 or fp32");
    const auto& chat = info.at("chat_template");
    cfg.pipeline.has_chat_template = chat == "olmo3";
    if (!cfg.pipeline.has_chat_template && !chat.is_null())
        throw std::runtime_error("Olmo 3 runtime.json has an unknown chat template");
    return cfg;
}

void validate_engine(const ITrtModule& module, const RuntimeConfig& cfg, std::int32_t max_rows) {
    const auto input = [&](const std::string& name, DType type, const Shape& min,
                           const Shape& max) {
        const auto profile = module.profile_idx();
        if (!module.has_input(name) || module.tensor_dtype(name) != type ||
            module.input_profile_shape(name, profile, ProfileShapeSelector::kMin) != min ||
            module.input_profile_shape(name, profile, ProfileShapeSelector::kMax) != max)
            throw std::runtime_error("Olmo 3 engine has an invalid input " + name);
    };
    const auto output = [&](const std::string& name, DType type, const Shape& shape) {
        if (!module.has_output(name) || module.tensor_dtype(name) != type ||
            module.tensor_shape(name) != shape)
            throw std::runtime_error("Olmo 3 engine has an invalid output " + name);
    };
    const auto layers = static_cast<std::size_t>(cfg.pipeline.num_layers);
    if (module.input_info().size() != 3 + 2 * layers ||
        module.output_info().size() != 1 + 2 * layers)
        throw std::runtime_error("Olmo 3 engine tensor count disagrees with the decoder geometry");
    input("token_id", DType::kInt32, {1}, {max_rows});
    input("position_id", DType::kInt32, {1}, {max_rows});
    input("attention_mask", DType::kFloat32, {1, cfg.max_cache + 1},
          {max_rows, cfg.max_cache + max_rows});
    output("logits", DType::kFloat32, {1, cfg.pipeline.vocab_size});
    const Shape cache_shape{cfg.max_cache, cfg.kv_width};
    for (std::int32_t l = 0; l < cfg.pipeline.num_layers; ++l) {
        input(layer_tensor_name("cache_k", l), cfg.dtype, cache_shape, cache_shape);
        input(layer_tensor_name("cache_v", l), cfg.dtype, cache_shape, cache_shape);
        for (auto kind : {"present_k", "present_v"}) {
            const auto name = layer_tensor_name(kind, l);
            output(name, cfg.dtype, {max_rows, cfg.kv_width});
        }
    }
}

} // namespace

ITask* create(const FamilyContext& context) {
    const auto cfg = read_config(context.reader);
    const auto tokenizer_bytes = section(context.reader, "tokenizer.json");
    auto tokenizer = Tokenizer::create({tokenizer_bytes.data(), tokenizer_bytes.size()});
    if (tokenizer->max_id() != cfg.pipeline.vocab_size - 1)
        throw std::runtime_error("Olmo 3 tokenizer IDs disagree with the runtime vocabulary");
    BackendDualProfileModules modules;
    {
        const auto plan = section(context.reader, "engine.plan");
        modules = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    }
    if (!modules.prefill || !modules.decode || !modules.prefill->ok() || !modules.decode->ok())
        throw std::runtime_error("Olmo 3 engine did not create both optimization profiles");
    validate_engine(*modules.prefill, cfg, cfg.pipeline.prefill_chunk_rows);
    validate_engine(*modules.decode, cfg, 1);
    modules.prefill->set_timing_label("olmo3 prefill");
    modules.decode->set_timing_label("olmo3 decode");

    auto cache = std::make_unique<KvCache>(cfg.pipeline.num_layers, cfg.max_cache, cfg.kv_width,
                                           modules.decode->stream(), cfg.dtype);
    return new Pipeline(std::move(modules.prefill), std::move(modules.decode), std::move(cache),
                        std::move(tokenizer), cfg.pipeline);
}

} // namespace trtmc::olmo3

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("olmo3 does not support --kv-cache-size");
    return trtmc::olmo3::create(context);
}

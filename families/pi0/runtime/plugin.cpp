/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pi0/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::pi0 {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t positive_dimension(const nlohmann::json& json, const char* name) {
    const auto& field = json.at(name);
    if (!field.is_number_integer() ||
        (!field.is_number_unsigned() && field.get<std::int64_t>() <= 0) ||
        field.get<std::uint64_t>() == 0 ||
        field.get<std::uint64_t>() > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument(std::string("pi0 invalid runtime dimension: ") + name);
    return field.get<std::int32_t>();
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::invalid_argument("pi0 runtime.json contains a NUL byte");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    RuntimeConfig config;
    config.cameras = json.at("cameras").get<std::vector<std::string>>();
    config.camera_height = positive_dimension(json, "camera_height");
    config.camera_width = positive_dimension(json, "camera_width");
    config.tokens_per_image = positive_dimension(json, "tokens_per_image");
    config.prompt_tokens = positive_dimension(json, "prompt_tokens");
    config.prefix_tokens = positive_dimension(json, "prefix_tokens");
    config.chunk_size = positive_dimension(json, "chunk_size");
    config.state_dim = positive_dimension(json, "state_dim");
    config.max_state_dim = positive_dimension(json, "max_state_dim");
    config.action_dim = positive_dimension(json, "action_dim");
    config.max_action_dim = positive_dimension(json, "max_action_dim");
    config.num_inference_steps = positive_dimension(json, "num_inference_steps");
    return config;
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const std::vector<char>& plan,
                                        const char* what) {
    ModuleCreateOptions options{};
    auto engine = backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("pi0 ") + what + " engine failed to load");
    engine->set_timing_label(std::string("pi0 ") + what);
    return engine;
}

} // namespace
} // namespace trtmc::pi0

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pi0 does not support --kv-cache-size");
    const auto& task = context.reader.info().task;
    if (task != trtmc::internal::IImagesStateTextToActionChunk::kTask)
        throw std::runtime_error("pi0 bundle declares an unsupported task: " + task);

    auto config =
        trtmc::pi0::parse_config(trtmc::pi0::require_section(context.reader, "runtime.json"));
    const auto asset = trtmc::pi0::require_section(context.reader, "tokenizer.bpe");
    trtmc::pi0::PaligemmaBpeTokenizer tokenizer(
        trtmc::pi0::parse_paligemma_bpe_asset(std::string_view(asset.data(), asset.size())));
    auto prefix = trtmc::pi0::load_engine(
        context.backend, trtmc::pi0::require_section(context.reader, "prefix.plan"), "prefix");
    auto denoise = trtmc::pi0::load_engine(
        context.backend, trtmc::pi0::require_section(context.reader, "denoise.plan"), "denoise");
    return new trtmc::pi0::Pipeline(std::move(prefix), std::move(denoise), std::move(tokenizer),
                                    std::move(config), task);
}

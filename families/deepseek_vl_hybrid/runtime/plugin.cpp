/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/runtime/json.h"
#include "families/deepseek_vl_hybrid/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>

namespace trtmc::deepseek_vl_hybrid {
namespace {

using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* item = reader.find_section(name);
    if (!item || !item->length)
        throw std::runtime_error(std::string("DeepSeek-VL Hybrid bundle section is missing: ") +
                                 name);
    return reader.read_section(name);
}

std::int32_t integer(const Json& value, std::int32_t minimum, std::int32_t maximum) {
    if (minimum > maximum || !value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(minimum) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(maximum))
        throw std::runtime_error("DeepSeek-VL Hybrid runtime integer is out of range");
    return value.get<std::int32_t>();
}

RuntimeConfig runtime_config(const std::vector<char>& bytes) {
    const auto json = parse_unique_json({bytes.data(), bytes.size()});
    integer(json.at("format_version"), 1, 1);
    RuntimeConfig config;
    config.max_sequence_length =
        integer(json.at("max_sequence_length"), kMinimumCapacity, kMaximumCapacity);
    config.prompt_prefix = json.at("prompt_prefix").get<std::string>();
    config.prompt_suffix = json.at("prompt_suffix").get<std::string>();
    if (config.prompt_prefix.empty() || config.prompt_prefix.size() > 512 ||
        config.prompt_suffix.empty() || config.prompt_suffix.size() > 128)
        throw std::runtime_error("DeepSeek-VL Hybrid prompt framing is invalid");
    return config;
}

std::unique_ptr<ITrtModule> engine(IBackend& backend, const BundleReader& reader,
                                   const char* name) {
    const auto plan = section(reader, name);
    auto module = backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("DeepSeek-VL Hybrid engine failed to load: ") + name);
    module->set_timing_label(std::string("deepseek_vl_hybrid/") + name);
    return module;
}

void check_tensors(const std::vector<TensorInfo>& actual,
                   std::initializer_list<TensorInfo> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("DeepSeek-VL Hybrid engine has an unexpected tensor count");
    for (const auto& tensor : expected) {
        const auto found = std::find_if(actual.begin(), actual.end(), [&](const TensorInfo& value) {
            return value.name == tensor.name;
        });
        if (found == actual.end() || found->dtype != tensor.dtype || found->shape != tensor.shape)
            throw std::runtime_error("DeepSeek-VL Hybrid engine has incompatible tensor " +
                                     tensor.name);
    }
}

void validate_engines(ITrtModule& vision, ITrtModule& decoder, const RuntimeConfig& config) {
    check_tensors(vision.input_info(), {{"pixel_values", {1, 3, kLowSize, kLowSize}},
                                        {"high_res_pixel_values", {1, 3, kHighSize, kHighSize}}});
    check_tensors(vision.output_info(), {{"image_features", {kImageTokens, kHiddenSize}}});
    const auto capacity = config.max_sequence_length;
    const auto max_prefill = capacity - 1;
    const auto opt_prefill = std::min(640, max_prefill);
    // The backend reports OPT input shapes and sizes its output buffers at MAX.
    const Shape past{kLayers, kHeads, 0, kHeadSize};
    const auto max_keys = capacity - 1 + max_prefill;
    const Shape present{kLayers, kHeads, max_keys, kHeadSize};
    check_tensors(decoder.input_info(), {{"inputs_embeds", {opt_prefill, kHiddenSize}},
                                         {"position_ids", {opt_prefill}, DType::kInt32},
                                         {"attention_mask", {opt_prefill, opt_prefill}},
                                         {"past_key", past},
                                         {"past_value", past}});
    check_tensors(
        decoder.output_info(),
        {{"logits", {1, kVocabularySize}}, {"present_key", present}, {"present_value", present}});
    const auto check = [&](const char* name, const Shape& min, const Shape& max) {
        if (!decoder.input_is_dynamic(name) ||
            decoder.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != min ||
            decoder.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != max)
            throw std::runtime_error(
                std::string("DeepSeek-VL Hybrid decoder profile differs for ") + name);
    };
    if (decoder.optimization_profile_count() != 1)
        throw std::runtime_error("DeepSeek-VL Hybrid requires one decoder optimization profile");
    check("inputs_embeds", {1, kHiddenSize}, {max_prefill, kHiddenSize});
    check("position_ids", {1}, {max_prefill});
    check("attention_mask", {1, 1}, {max_prefill, max_keys});
    for (const auto* name : {"past_key", "past_value"})
        check(name, {kLayers, kHeads, 0, kHeadSize}, {kLayers, kHeads, capacity - 1, kHeadSize});
}

} // namespace
} // namespace trtmc::deepseek_vl_hybrid

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::deepseek_vl_hybrid;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deepseek_vl_hybrid does not support --kv-cache-size");
    if (context.reader.info().family != "deepseek_vl_hybrid" ||
        context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::runtime_error("DeepSeek-VL Hybrid bundle family or primary task is invalid");
    auto config = runtime_config(section(context.reader, "runtime.json"));
    const auto tokenizer_data = section(context.reader, "tokenizer.json");
    Tokenizer tokenizer(std::string_view(tokenizer_data.data(), tokenizer_data.size()));
    const auto bytes = section(context.reader, "embedding.bin");
    const auto count = static_cast<std::size_t>(kHiddenSize) * kVocabularySize;
    if (bytes.size() != count * sizeof(float))
        throw std::runtime_error(
            "DeepSeek-VL Hybrid embedding bytes do not match the runtime dimensions");
    std::vector<float> embedding(count);
    std::memcpy(embedding.data(), bytes.data(), bytes.size());
    auto vision = engine(context.backend, context.reader, "vision.plan");
    auto decoder = engine(context.backend, context.reader, "decoder.plan");
    validate_engines(*vision, *decoder, config);
    return new Pipeline(std::move(vision), std::move(decoder), std::move(embedding),
                        std::move(tokenizer), std::move(config));
}

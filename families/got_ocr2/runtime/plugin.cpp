/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/got_ocr2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::got_ocr2 {
namespace {

using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* item = reader.find_section(name);
    if (!item || !item->length)
        throw std::runtime_error(std::string("GOT-OCR 2.0 bundle section is missing: ") + name);
    return reader.read_section(name);
}

std::int32_t integer(const Json& value, std::int32_t minimum, std::int32_t maximum) {
    if (minimum > maximum || !value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(minimum) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(maximum))
        throw std::runtime_error("GOT-OCR 2.0 runtime integer is out of range");
    return value.get<std::int32_t>();
}

double number(const Json& value, double minimum, double maximum) {
    if (!value.is_number())
        throw std::runtime_error("GOT-OCR 2.0 normalization constant must be numeric");
    const auto n = value.get<double>();
    if (!std::isfinite(n) || n < minimum || n > maximum)
        throw std::runtime_error("GOT-OCR 2.0 normalization constant is out of range");
    return n;
}

std::vector<std::int32_t> ids(const Json& value) {
    if (!value.is_array() || value.empty() || value.size() > kMaximumCapacity)
        throw std::runtime_error("GOT-OCR 2.0 runtime requires a bounded token list");
    std::vector<std::int32_t> result;
    result.reserve(value.size());
    for (const auto& id : value)
        result.push_back(integer(id, 0, kImageTokenId - 1));
    return result;
}

std::array<float, 3> channels(const Json& value, double minimum) {
    if (!value.is_array() || value.size() != 3)
        throw std::runtime_error("GOT-OCR 2.0 runtime requires three RGB channels");
    return {static_cast<float>(number(value[0], minimum, 1)),
            static_cast<float>(number(value[1], minimum, 1)),
            static_cast<float>(number(value[2], minimum, 1))};
}

RuntimeConfig runtime_config(const std::vector<char>& bytes) {
    const auto json = Json::parse(bytes.begin(), bytes.end());
    integer(json.at("format_version"), 1, 1);
    integer(json.at("image_token_id"), kImageTokenId, kImageTokenId);
    if (json.at("precision") != "fp32")
        throw std::runtime_error("GOT-OCR 2.0 requires its FP32 runtime format");
    RuntimeConfig config;
    config.max_sequence_length = integer(json.at("max_sequence_length"), 1, kMaximumCapacity);
    config.prompt_prefix_ids = ids(json.at("prompt_prefix_ids"));
    config.prompt_suffix_ids = ids(json.at("prompt_suffix_ids"));
    config.max_new_tokens =
        integer(json.at("max_new_tokens"), 1, config.max_sequence_length - config.prompt_length());
    config.eos_token_ids = ids(json.at("eos_token_ids"));
    if (config.eos_token_ids != std::vector<std::int32_t>{151643, 151645} &&
        config.eos_token_ids != std::vector<std::int32_t>{151645})
        throw std::runtime_error("GOT-OCR 2.0 has invalid stop tokens");
    const auto& image = json.at("image_processor");
    config.image.rescale_factor =
        number(image.at("rescale_factor"), (1.0 - 1e-8) / 255, (1.0 + 1e-8) / 255);
    config.image.mean = channels(image.at("image_mean"), 0);
    config.image.standard_deviation = channels(image.at("image_std"), 1e-4);
    return config;
}

std::unique_ptr<ITrtModule> engine(IBackend& backend, const BundleReader& reader,
                                   const char* name) {
    const auto plan = section(reader, name);
    auto module = backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("GOT-OCR 2.0 engine failed to load: ") + name);
    module->set_timing_label(std::string("got_ocr2/") + name);
    return module;
}

void check_tensors(const std::vector<TensorInfo>& actual,
                   std::initializer_list<TensorInfo> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("GOT-OCR 2.0 engine has an unexpected tensor count");
    for (const auto& tensor : expected) {
        const auto found = std::find_if(actual.begin(), actual.end(), [&](const TensorInfo& value) {
            return value.name == tensor.name;
        });
        if (found == actual.end() || found->dtype != tensor.dtype || found->shape != tensor.shape)
            throw std::runtime_error("GOT-OCR 2.0 engine has incompatible tensor " + tensor.name);
    }
}

void validate_engines(ITrtModule& vision, ITrtModule& decoder, const RuntimeConfig& config) {
    check_tensors(vision.input_info(), {{"pixel_values", {1, 3, kImageSize, kImageSize}}});
    check_tensors(vision.output_info(), {{"image_features", {kImageTokens, kHiddenSize}}});
    const auto prompt = config.prompt_length();
    const auto capacity = config.max_sequence_length;
    // The backend reports OPT input shapes and sizes its output buffers at MAX.
    const Shape past{kLayers, kHeads, 0, kHeadSize};
    const Shape present{kLayers, kHeads, capacity + prompt - 1, kHeadSize};
    check_tensors(decoder.input_info(), {{"inputs_embeds", {prompt, kHiddenSize}},
                                         {"position_ids", {prompt}, DType::kInt32},
                                         {"attention_mask", {prompt, prompt}},
                                         {"past_key", past},
                                         {"past_value", past}});
    check_tensors(
        decoder.output_info(),
        {{"logits", {1, kVocabularySize}}, {"present_key", present}, {"present_value", present}});
    const auto check = [&](const char* name, const Shape& min, const Shape& max) {
        if (!decoder.input_is_dynamic(name) ||
            decoder.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != min ||
            decoder.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != max)
            throw std::runtime_error(std::string("GOT-OCR 2.0 decoder profile differs for ") +
                                     name);
    };
    if (decoder.optimization_profile_count() != 1)
        throw std::runtime_error("GOT-OCR 2.0 requires one decoder optimization profile");
    check("inputs_embeds", {1, kHiddenSize}, {prompt, kHiddenSize});
    check("position_ids", {1}, {prompt});
    check("attention_mask", {1, 1}, {prompt, capacity + prompt - 1});
    for (const auto* name : {"past_key", "past_value"})
        check(name, {kLayers, kHeads, 0, kHeadSize}, {kLayers, kHeads, capacity - 1, kHeadSize});
}

} // namespace
} // namespace trtmc::got_ocr2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::got_ocr2;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("got_ocr2 does not support --kv-cache-size");
    if (context.reader.info().family != "got_ocr2" ||
        context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::runtime_error("GOT-OCR 2.0 bundle family or primary task is invalid");
    auto config = runtime_config(section(context.reader, "runtime.json"));
    const auto tokenizer_data = section(context.reader, "tokenizer.json");
    Tokenizer tokenizer(std::string_view(tokenizer_data.data(), tokenizer_data.size()),
                        kVocabularySize);
    const auto bytes = section(context.reader, "embedding.bin");
    const auto count = static_cast<std::size_t>(kHiddenSize) * kVocabularySize;
    if (bytes.size() != count * sizeof(float))
        throw std::runtime_error("GOT-OCR 2.0 embedding bytes do not match the runtime dimensions");
    std::vector<float> embedding(count);
    std::memcpy(embedding.data(), bytes.data(), bytes.size());
    auto vision = engine(context.backend, context.reader, "vision.plan");
    auto decoder = engine(context.backend, context.reader, "decoder.plan");
    validate_engines(*vision, *decoder, config);
    return new Pipeline(std::move(vision), std::move(decoder), std::move(embedding),
                        std::move(tokenizer), std::move(config));
}

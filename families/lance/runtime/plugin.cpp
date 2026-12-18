/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lance/runtime/cuda_stream.h"
#include "families/lance/runtime/pipeline.h"
#include "families/lance/runtime/plugin_helpers.h"
#include "families/lance/runtime/tensor_names.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdlib>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::lance_factory {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::string section_text(const BundleReader& bundle, const char* name) {
    const auto& data = require_section(bundle, name);
    return std::string(data.begin(), data.end());
}

std::int32_t require_int(const nlohmann::json& json, const char* key) {
    if (!json.contains(key) || !json.at(key).is_number_integer())
        throw std::runtime_error(std::string("Lance runtime.json requires integer ") + key);
    const auto& value = json.at(key);
    if (value.is_number_unsigned()) {
        if (value.get<std::uint64_t>() > INT32_MAX)
            throw std::runtime_error(std::string("Lance runtime integer exceeds int32: ") + key);
    } else if (value.get<std::int64_t>() < INT32_MIN || value.get<std::int64_t>() > INT32_MAX) {
        throw std::runtime_error(std::string("Lance runtime integer exceeds int32: ") + key);
    }
    return value.get<std::int32_t>();
}

std::int32_t require_positive_int(const nlohmann::json& json, const char* key) {
    const auto value = require_int(json, key);
    if (value <= 0)
        throw std::runtime_error(std::string("Lance runtime.json has invalid ") + key);
    return value;
}

std::int32_t require_rank(std::int32_t tp_size) {
    if (tp_size == 1)
        return 0;
    const char* text = std::getenv("OMPI_COMM_WORLD_RANK");
    if (text == nullptr || *text == '\0')
        throw std::runtime_error("Lance TP runtime requires OMPI_COMM_WORLD_RANK");
    char* end = nullptr;
    const long rank = std::strtol(text, &end, 10);
    if (*end != '\0' || rank < 0 || rank >= tp_size)
        throw std::runtime_error("Lance RANK is outside tensor_parallel_size");
    return static_cast<std::int32_t>(rank);
}

LanceKvCacheNames build_kv_names(const nlohmann::json& config, std::int32_t num_layers) {
    const auto& io = config.at("io_map");
    const auto cache_k = io.at("cache_k_pattern").get<std::string>();
    const auto cache_v = io.at("cache_v_pattern").get<std::string>();
    const auto present_k = io.at("present_k_pattern").get<std::string>();
    const auto present_v = io.at("present_v_pattern").get<std::string>();
    LanceKvCacheNames names;
    for (std::int32_t layer = 0; layer < num_layers; ++layer) {
        names.cache_k.push_back(lance_expand_layer_name(cache_k, layer));
        names.cache_v.push_back(lance_expand_layer_name(cache_v, layer));
        names.present_k.push_back(lance_expand_layer_name(present_k, layer));
        names.present_v.push_back(lance_expand_layer_name(present_v, layer));
    }
    return names;
}

} // namespace
} // namespace trtmc::lance_factory

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto primary = context.reader.info().task;
    if (primary != trtmc::IVisionLanguageGeneration::kTask &&
        primary != trtmc::internal::IImagesTextToText::kTask &&
        primary != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("Lance requires an image or text continuation bundle");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("lance does not support --kv-cache-size");
    using namespace trtmc;
    const std::string runtime_text = lance_factory::section_text(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(runtime_text);
    if (!config.is_object())
        throw std::runtime_error("Lance runtime.json must be an object");

    const auto tp_size = lance_factory::require_positive_int(config, "tensor_parallel_size");
    const auto rank = lance_factory::require_rank(tp_size);
    const std::string decode_section =
        tp_size == 1 ? "engine.plan" : "engine.rank" + std::to_string(rank) + ".plan";
    const auto& decode_plan =
        lance_factory::require_section(context.reader, decode_section.c_str());
    const auto& prefill_plan = lance_factory::require_section(context.reader, "prefill.plan");
    const auto& vision_plan = lance_factory::require_section(context.reader, "vision.plan");

    auto stream_owner = std::make_shared<LanceCudaStream>();
    if (!stream_owner->ok())
        throw std::runtime_error("Lance failed to create its CUDA stream");
    ModuleCreateOptions options{};
    options.stream = stream_owner->get();
    auto decode =
        load_trt_module_from_plan(&context.backend, &decode_plan, decode_section.c_str(), options);
    auto prefill =
        load_trt_module_from_plan(&context.backend, &prefill_plan, "prefill.plan", options);
    auto vision = load_trt_module_from_plan(&context.backend, &vision_plan, "vision.plan", options);
    decode.module->keep_alive(stream_owner);
    prefill.module->keep_alive(stream_owner);
    vision.module->keep_alive(stream_owner);

    const auto num_layers = lance_factory::require_positive_int(config, "num_layers");
    const auto max_cache_length = lance_factory::require_positive_int(config, "max_cache_length");
    if (max_cache_length > INT32_MAX / 2 ||
        static_cast<std::size_t>(num_layers) > decode.module->input_info().size() / 2 ||
        static_cast<std::size_t>(num_layers) > prefill.module->input_info().size() / 2)
        throw std::runtime_error(
            "Lance layer count or cache capacity disagrees with the text plans");
    auto kv_names = lance_factory::build_kv_names(config, num_layers);
    const auto& first = kv_names.cache_k.front();
    const auto shape = decode.module->tensor_shape(first);
    const auto dtype = decode.module->tensor_dtype(first);
    if (shape.size() != 2 || shape[0] != max_cache_length || shape[1] <= 0 ||
        shape[1] > INT32_MAX ||
        (dtype != DType::kFloat32 && dtype != DType::kFloat16 && dtype != DType::kBFloat16) ||
        static_cast<uint64_t>(shape[1]) > PTRDIFF_MAX / dtype_size(dtype) / max_cache_length)
        throw std::runtime_error("Lance decode engine has invalid KV-cache dimensions or type");
    for (const auto* module : {decode.module.get(), prefill.module.get()})
        for (const auto* keys : {&kv_names.cache_k, &kv_names.cache_v})
            for (const auto& key : *keys)
                if (!module->has_input(key) || module->tensor_shape(key) != shape ||
                    module->tensor_dtype(key) != dtype)
                    throw std::runtime_error("Lance text plan disagrees with its KV cache: " + key);
    const auto kv_dim = static_cast<int32_t>(shape[1]);

    LanceKvCache::validate_present(*decode.module, kv_names, kv_dim, dtype, 1, 1);
    auto tokenizer = create_tokenizer_from_bundle(context.reader);
    if (!tokenizer)
        throw std::runtime_error("Lance bundle does not contain its required tokenizer");

    LanceConfig model;
    model.primary_task = primary;
    model.vocab_size = lance_factory::require_positive_int(config, "vocab_size");
    model.id_bos = lance_factory::require_int(config, "id_bos");
    model.id_eos = lance_factory::require_int(config, "id_eos");
    model.image_token_id = lance_factory::require_int(config, "image_token_id");
    model.vision_output_dim = lance_factory::require_positive_int(config, "vision_output_dim");
    model.has_position_input = decode.module->has_input("position_id");
    model.num_layers = num_layers;
    model.prefill_max_length = lance_factory::require_positive_int(config, "prefill_max_length");
    const auto& io = config.at("io_map");
    model.present_k_pattern = io.at("present_k_pattern").get<std::string>();
    model.present_v_pattern = io.at("present_v_pattern").get<std::string>();
    auto preprocess = lance_parse_preprocess_config(runtime_text);
    if (model.prefill_max_length > max_cache_length || model.id_bos < 0 ||
        model.id_bos >= model.vocab_size || model.id_eos < 0 || model.id_eos >= model.vocab_size ||
        model.image_token_id < 0 || model.image_token_id >= model.vocab_size ||
        tokenizer->id_for_token(preprocess.image_token_str) != model.image_token_id)
        throw std::runtime_error("Lance text profile or special token metadata is inconsistent");
    const auto side = preprocess.fixed_image_size, patch = preprocess.patch_size,
               merge = preprocess.merge_size;
    if (preprocess.preprocessor_type != "merge_group_chw" ||
        preprocess.interpolation != "bicubic" || side != 448 || patch <= 0 || side % patch != 0 ||
        merge <= 0 || (side / patch) % merge != 0 || preprocess.temporal_patch_size != 2)
        throw std::runtime_error("Lance requires its native merged RGB patch geometry");
    const auto grid = side / patch / merge;
    if (preprocess.num_image_pad_tokens != grid * grid ||
        !vision.module->has_input("pixel_values") ||
        vision.module->tensor_dtype("pixel_values") != DType::kFloat32 ||
        vision.module->tensor_shape("pixel_values") != std::vector<int64_t>{6, side, side} ||
        !vision.module->has_output("image_features") ||
        vision.module->tensor_dtype("image_features") != DType::kFloat32 ||
        vision.module->tensor_shape("image_features") !=
            std::vector<int64_t>{grid * grid, model.vision_output_dim})
        throw std::runtime_error(
            "Lance vision plan disagrees with the preprocessing and embedding geometry");
    for (const auto* module : {decode.module.get(), prefill.module.get()}) {
        const auto dims = module->tensor_shape("input_embed");
        if (!module->has_input("input_embed") ||
            module->tensor_dtype("input_embed") != DType::kFloat32 || dims.size() != 2 ||
            dims.back() != model.vision_output_dim)
            throw std::runtime_error(
                "Lance vision features disagree with the decoder embedding width");
    }
    std::unique_ptr<LanceInferenceState> state = std::make_unique<LanceKvCache>(
        num_layers, max_cache_length, kv_dim, decode.module->stream(), dtype, std::move(kv_names));
    return new LancePipeline(std::move(decode.module), std::move(vision.module), std::move(state),
                             std::move(model), std::move(preprocess), options.stream,
                             std::move(tokenizer), "", std::move(prefill.module));
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifdef TRTMC_HAS_EDGE_LLM
#include "families/internvl/runtime/edge_llm/adapter.h"
#endif

#include "families/internvl/runtime/cuda_stream.h"
#include "families/internvl/runtime/distributed_runtime.h"
#include "families/internvl/runtime/pipeline.h"
#include "families/internvl/runtime/plugin_helpers.h"
#include "families/internvl/runtime/tensor_names.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::internvl_factory {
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
        throw std::runtime_error(std::string("InternVL runtime.json requires integer ") + key);
    const auto& value = json.at(key);
    if ((value.is_number_unsigned() && value.get<uint64_t>() > INT32_MAX) ||
        (!value.is_number_unsigned() &&
         (value.get<int64_t>() < INT32_MIN || value.get<int64_t>() > INT32_MAX)))
        throw std::runtime_error(std::string("InternVL runtime.json exceeds int32 for ") + key);
    return value.get<std::int32_t>();
}

std::int32_t require_positive_int(const nlohmann::json& json, const char* key) {
    const auto value = require_int(json, key);
    if (value <= 0)
        throw std::runtime_error(std::string("InternVL runtime.json has invalid ") + key);
    return value;
}

InternvlKvCacheNames build_kv_names(const nlohmann::json& config, std::int32_t num_layers) {
    const auto& io = config.at("io_map");
    const auto cache_k = io.at("cache_k_pattern").get<std::string>();
    const auto cache_v = io.at("cache_v_pattern").get<std::string>();
    const auto present_k = io.at("present_k_pattern").get<std::string>();
    const auto present_v = io.at("present_v_pattern").get<std::string>();
    InternvlKvCacheNames names;
    for (std::int32_t layer = 0; layer < num_layers; ++layer) {
        names.cache_k.push_back(internvl_expand_layer_name(cache_k, layer));
        names.cache_v.push_back(internvl_expand_layer_name(cache_v, layer));
        names.present_k.push_back(internvl_expand_layer_name(present_k, layer));
        names.present_v.push_back(internvl_expand_layer_name(present_v, layer));
    }
    return names;
}

} // namespace
} // namespace trtmc::internvl_factory

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("internvl does not support --kv-cache-size");
    using namespace trtmc;
    const auto& primary = context.reader.info().task;
    if (context.reader.info().family != "internvl" ||
        (primary != internal::IImagesTextToText::kTask &&
         primary != internal::ITextContinuation::kTask &&
         primary != IVisionLanguageGeneration::kTask))
        throw std::runtime_error("Invalid InternVL family or primary Task");
    if (context.reader.find_section("edge_llm.json")) {
#ifdef TRTMC_HAS_EDGE_LLM
        return internvl::edge_llm::create(context.reader);
#else
        throw std::runtime_error("InternVL Edge bundle requires the optional Edge CMake package");
#endif
    }
    const std::string runtime_text = internvl_factory::section_text(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(runtime_text);
    if (!config.is_object())
        throw std::runtime_error("InternVL runtime.json must be an object");

    const auto num_layers = internvl_factory::require_positive_int(config, "num_layers");
    const auto max_cache_length =
        internvl_factory::require_positive_int(config, "max_cache_length");
    InternVlConfig model;
    model.vocab_size = internvl_factory::require_positive_int(config, "vocab_size");
    model.id_bos = internvl_factory::require_int(config, "id_bos");
    model.id_eos = internvl_factory::require_int(config, "id_eos");
    model.image_token_id = internvl_factory::require_int(config, "image_token_id");
    model.vision_output_dim = internvl_factory::require_positive_int(config, "vision_output_dim");
    model.primary_task = primary;
    model.num_layers = num_layers;
    model.prefill_max_length = internvl_factory::require_positive_int(config, "prefill_max_length");
    const auto& io = config.at("io_map");
    model.present_k_pattern = io.at("present_k_pattern").get<std::string>();
    model.present_v_pattern = io.at("present_v_pattern").get<std::string>();
    auto preprocess = internvl_parse_preprocess_config(runtime_text);
    if (model.prefill_max_length > max_cache_length || max_cache_length > INT32_MAX / 2 ||
        model.id_eos >= model.vocab_size || model.id_bos >= model.vocab_size ||
        model.image_token_id < 0 || model.image_token_id >= model.vocab_size)
        throw std::runtime_error("InternVL token or sequence limits disagree with the decoder");
    if ((preprocess.preprocessor_type != "dynamic_tiles_chw" &&
         preprocess.preprocessor_type != "simple_chw") ||
        preprocess.fixed_image_size != 448 || preprocess.temporal_patch_size != 1 ||
        preprocess.fixed_image_size % preprocess.patch_size ||
        preprocess.max_image_tiles > max_cache_length || preprocess.image_token_str.empty() ||
        preprocess.num_image_pad_tokens <= 0)
        throw std::runtime_error("InternVL requires a fixed RGB tile grid");
    const auto patch_grid = preprocess.fixed_image_size / preprocess.patch_size;
    const auto merged = patch_grid / preprocess.merge_size;
    if (patch_grid % preprocess.merge_size || merged * merged != preprocess.num_image_pad_tokens)
        throw std::runtime_error(
            "InternVL visual token count disagrees with the merged patch grid");
    const auto tp_size = internvl_factory::require_positive_int(config, "tensor_parallel_size");
    auto group = internvl::initialize_tensor_parallel_group(tp_size);

    auto stream_owner = std::make_shared<InternVlCudaStream>();
    if (!stream_owner->ok())
        throw std::runtime_error("InternVL failed to create its CUDA stream");
    ModuleCreateOptions options{};
    options.stream = stream_owner->get();
    std::unique_ptr<ITrtModule> decode;
    std::unique_ptr<ITrtModule> prefill;
    const auto layout =
        config.value("decoder_engine_layout", tp_size > 1 ? "dual_profile" : "split");
    if (layout != "dual_profile" && layout != "split")
        throw std::runtime_error("InternVL runtime.json has an invalid decoder_engine_layout");
    if (tp_size > 1 && layout != "dual_profile")
        throw std::runtime_error("InternVL TP requires a dual-profile decoder engine");
    if (layout == "dual_profile") {
        const std::string section =
            tp_size > 1 ? "engine.rank" + std::to_string(group.rank) + ".plan" : "engine.plan";
        const auto& plan = internvl_factory::require_section(context.reader, section.c_str());
        options.distributed_communicator = group.communicator;
        options.distributed_owner = group.owner;
        auto dual = context.backend.create_dual_profile_modules(plan.data(), plan.size(), options);
        if (dual.decode == nullptr || !dual.decode->ok() || dual.prefill == nullptr ||
            !dual.prefill->ok())
            throw std::runtime_error("InternVL decoder engine did not create both profiles");
        decode = std::move(dual.decode);
        prefill = std::move(dual.prefill);
    } else {
        const auto& decode_plan = internvl_factory::require_section(context.reader, "engine.plan");
        const auto& prefill_plan =
            internvl_factory::require_section(context.reader, "prefill.plan");
        decode = load_trt_module_from_plan(&context.backend, &decode_plan, "engine.plan", options)
                     .module;
        prefill =
            load_trt_module_from_plan(&context.backend, &prefill_plan, "prefill.plan", options)
                .module;
    }
    const auto& vision_plan = internvl_factory::require_section(context.reader, "vision.plan");
    options.distributed_communicator = nullptr;
    options.distributed_owner.reset();
    auto vision = load_trt_module_from_plan(&context.backend, &vision_plan, "vision.plan", options);
    decode->keep_alive(stream_owner);
    prefill->keep_alive(stream_owner);
    vision.module->keep_alive(stream_owner);

    if (static_cast<size_t>(num_layers) > decode->input_info().size() / 2)
        throw std::runtime_error("InternVL layer count exceeds decoder cache inputs");
    auto kv_names = internvl_factory::build_kv_names(config, num_layers);
    const auto cache_k_name = kv_names.cache_k.front();
    const auto cache_shape = decode->tensor_shape(cache_k_name);
    if (cache_shape.size() != 2 || cache_shape[0] != max_cache_length || cache_shape[1] <= 0 ||
        cache_shape[1] > INT32_MAX)
        throw std::runtime_error("InternVL decode engine has invalid KV-cache shape");
    const auto kv_dim = static_cast<std::int32_t>(cache_shape[1]);
    const auto cache_dtype = decode->tensor_dtype(cache_k_name);
    if (cache_dtype != DType::kFloat16 && cache_dtype != DType::kBFloat16 &&
        cache_dtype != DType::kFloat32)
        throw std::runtime_error("InternVL cache must have a supported floating point type");
    for (const auto* module : {decode.get(), prefill.get()}) {
        std::set<std::string> bindings;
        for (int32_t layer = 0; layer < num_layers; ++layer) {
            for (const auto& name : {kv_names.cache_k[layer], kv_names.cache_v[layer]})
                if (!bindings.insert(name).second || !module->has_input(name) ||
                    module->tensor_shape(name) != cache_shape ||
                    module->tensor_dtype(name) != cache_dtype)
                    throw std::runtime_error("InternVL incompatible decoder cache input: " + name);
            for (const auto& name : {kv_names.present_k[layer], kv_names.present_v[layer]}) {
                const auto shape = module->tensor_shape(name);
                const auto rows = module == decode.get() ? 1 : model.prefill_max_length;
                if (!bindings.insert(name).second || !module->has_output(name) ||
                    module->tensor_dtype(name) != cache_dtype || shape.size() != 2 ||
                    shape[0] != rows || shape[1] != kv_dim)
                    throw std::runtime_error("InternVL incompatible decoder cache output: " + name);
            }
        }
        const auto embedding_shape = module->tensor_shape("input_embed");
        if (!module->has_input("input_embed") || embedding_shape.size() != 2 ||
            embedding_shape.back() != model.vision_output_dim ||
            module->tensor_dtype("input_embed") != DType::kFloat32)
            throw std::runtime_error("InternVL decoder cannot accept the visual embedding width");
    }
    if (!vision.module->has_input("pixel_values") ||
        vision.module->tensor_dtype("pixel_values") != DType::kFloat32 ||
        vision.module->tensor_shape("pixel_values") !=
            std::vector<int64_t>{3, preprocess.fixed_image_size, preprocess.fixed_image_size} ||
        !vision.module->has_output("image_features") ||
        vision.module->tensor_dtype("image_features") != DType::kFloat32 ||
        vision.module->tensor_shape("image_features") !=
            std::vector<int64_t>{preprocess.num_image_pad_tokens, model.vision_output_dim})
        throw std::runtime_error("InternVL vision plan does not match the saved processor");
    auto kv_cache = std::make_unique<InternvlKvCache>(
        num_layers, max_cache_length, kv_dim, decode->stream(), cache_dtype, std::move(kv_names));
    // Bundles without the key predate valid-prefix attention.
    const auto kv_window = config.value("kv_attention_window", std::string("full"));
    if (kv_window != "full" && kv_window != "valid_prefix")
        throw std::runtime_error("InternVL runtime.json has an invalid kv_attention_window");
    kv_cache->set_valid_prefix_attention(kv_window == "valid_prefix");
    std::unique_ptr<InternvlInferenceState> state = std::move(kv_cache);

    auto tokenizer = create_tokenizer_from_bundle(context.reader);
    if (!tokenizer)
        throw std::runtime_error("InternVL bundle does not contain its required tokenizer");

    model.has_position_input = decode->has_input("position_id");
    return new InternVlPipeline(std::move(decode), std::move(vision.module), std::move(state),
                                std::move(model), std::move(preprocess), options.stream,
                                std::move(tokenizer), "", std::move(prefill));
}

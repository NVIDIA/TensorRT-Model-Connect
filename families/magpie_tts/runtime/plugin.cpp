/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/magpie_tts/runtime/audio_helpers.h"
#include "families/magpie_tts/runtime/distributed_runtime.h"
#include "families/magpie_tts/runtime/magpie_decoder_plan.h"
#include "families/magpie_tts/runtime/pipeline.h"
#include "families/magpie_tts/runtime/plugin_helpers.h"
#include "families/magpie_tts/runtime/tensor_names.h"
#include "trtmc/runtime/family_factory.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::magpie_factory {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::size_t bytes_for(std::initializer_list<std::size_t> dimensions, std::size_t element_size) {
    std::size_t result = element_size;
    for (const auto dimension : dimensions) {
        if (dimension == 0 || dimension > static_cast<std::size_t>(PTRDIFF_MAX) / result)
            throw std::runtime_error("invalid Magpie tensor storage size");
        result *= dimension;
    }
    return result;
}
void require_length(const BundleReader& reader, const char* name, std::size_t expected) {
    const auto* section = reader.find_section(name);
    if (!section || section->length != expected)
        throw std::runtime_error(std::string("Magpie section size mismatch: ") + name);
}
bool is_single_frame_profile(const ITrtModule& module) {
    const auto opt =
        module.input_profile_shape("input_embed", module.profile_idx(), ProfileShapeSelector::kOpt);
    return !opt.empty() && opt[0] == 1;
}

} // namespace
} // namespace trtmc::magpie_factory

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("magpie_tts does not support --kv-cache-size");
    using namespace trtmc;
    const auto& primary = context.reader.info().task;
    if (primary != IAudioGeneration::kTask && primary != internal::ITextToSpeech::kTask &&
        primary != internal::IStreamingTextToSpeech::kTask)
        throw std::invalid_argument("unsupported Magpie TTS bundle task");
    const auto& runtime_data = magpie_factory::require_section(context.reader, "runtime.json");
    const std::string runtime(runtime_data.begin(), runtime_data.end());
    const auto document = nlohmann::json::parse(runtime);
    const auto config = build_magpie_config(runtime);
    const auto tp_size = magpie_runtime_integer(document, "tensor_parallel_size");
    const auto max_cache = magpie_runtime_integer(document, "max_cache_length");
    if (max_cache <= 0 || max_cache > INT32_MAX / 1024)
        throw std::runtime_error("Magpie cache capacity exceeds the PCM frame range");
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto positions = static_cast<std::size_t>(config.max_source_positions);
    const auto speakers = static_cast<std::size_t>(config.num_speakers);
    magpie_factory::require_length(
        context.reader, "audio.embed",
        magpie_factory::bytes_for({static_cast<size_t>(config.num_codebooks),
                                   static_cast<size_t>(config.codebook_size), hidden},
                                  sizeof(float)));
    magpie_factory::require_length(
        context.reader, "text.embed",
        magpie_factory::bytes_for({static_cast<size_t>(config.text_vocab_size), hidden},
                                  sizeof(float)));
    magpie_factory::require_length(context.reader, "context.lengths",
                                   magpie_factory::bytes_for({speakers}, sizeof(int32_t)));
    const auto* context_section = context.reader.find_section("context.embed");
    const auto context_stride = magpie_factory::bytes_for({speakers, hidden}, sizeof(float));
    if (!context_section || !context_section->length || context_section->length > PTRDIFF_MAX ||
        context_section->length % context_stride)
        throw std::runtime_error("Magpie speaker context size mismatch");
    const auto lengths_data = magpie_factory::require_section(context.reader, "context.lengths");
    auto context_lengths = section_to_int32s(&lengths_data);
    const auto available_context = context_section->length / context_stride;
    for (const auto length : context_lengths)
        if (length < 0 || static_cast<uint64_t>(length) > available_context)
            throw std::runtime_error("Magpie speaker length exceeds its context embedding table");
    if (context_lengths.front() >= max_cache)
        throw std::runtime_error("Magpie speaker context leaves no decoder cache capacity");
    if (tp_size <= 0)
        throw std::runtime_error("Magpie tensor_parallel_size must be positive");
    const auto group = magpie_tts::initialize_tensor_parallel_group(tp_size);
    const auto* cross_kv_section = context.reader.find_section(kMagpieCrossKvSection);
    const bool has_cross_kv_plan =
        tp_size == 1 && cross_kv_section != nullptr && cross_kv_section->length != 0;
    const std::string decoder_section =
        magpie_decoder_section(tp_size, group.rank, has_cross_kv_plan);

    auto stream_owner = std::make_shared<MagpieCudaStream>();
    if (!stream_owner->ok())
        throw std::runtime_error("Magpie failed to create its CUDA stream");
    ModuleCreateOptions options{};
    options.stream = stream_owner->get();
    const auto load = [&](const char* name) {
        const auto& plan = magpie_factory::require_section(context.reader, name);
        auto module = load_trt_module_from_plan(&context.backend, &plan, name, options);
        module.module->keep_alive(stream_owner);
        return std::move(module.module);
    };
    auto encoder = load("encoder.plan");
    ModuleCreateOptions decoder_options = options;
    if (tp_size > 1) {
        decoder_options.distributed_communicator = group.communicator;
        decoder_options.distributed_owner = group.owner;
    }
    const auto& decoder_plan =
        magpie_factory::require_section(context.reader, decoder_section.c_str());
    auto decoder_profiles = context.backend.create_dual_profile_modules(
        decoder_plan.data(), decoder_plan.size(), decoder_options);
    if (!decoder_profiles.prefill || !decoder_profiles.prefill->ok() || !decoder_profiles.decode ||
        !decoder_profiles.decode->ok())
        throw std::runtime_error("Magpie decoder plan must contain prefill and decode profiles");
    // The decoder plan puts the one-frame step in its first profile and the
    // whole-context prefill in its second. Run each phase in the context of its
    // own profile. Tensor-parallel plans keep the one-context sequential path.
    std::unique_ptr<ITrtModule> step_decoder = std::move(decoder_profiles.decode);
    std::unique_ptr<ITrtModule> prefill_decoder;
    if (tp_size == 1 && magpie_factory::is_single_frame_profile(*decoder_profiles.prefill) &&
        !magpie_factory::is_single_frame_profile(*step_decoder)) {
        prefill_decoder = std::move(step_decoder);
        step_decoder = std::move(decoder_profiles.prefill);
        prefill_decoder->keep_alive(stream_owner);
    }
    step_decoder->keep_alive(stream_owner);
    auto codec = load("codec.plan");

    const auto shape = step_decoder->tensor_shape("cache_k_0");
    if (shape.size() != 2 || shape[0] != max_cache || shape[1] <= 0 || shape[1] > INT32_MAX ||
        static_cast<size_t>(config.decoder_layers) > step_decoder->input_info().size() / 2)
        throw std::runtime_error("Magpie decoder cache geometry is invalid");
    const auto kv_dim = static_cast<std::int32_t>(shape[1]);
    const auto cache_dtype = step_decoder->tensor_dtype("cache_k_0");
    if (cache_dtype != DType::kFloat32 && cache_dtype != DType::kFloat16 &&
        cache_dtype != DType::kBFloat16)
        throw std::runtime_error("Magpie cache element type is unsupported");
    magpie_factory::bytes_for({static_cast<size_t>(kv_dim), static_cast<size_t>(max_cache)},
                              dtype_size(cache_dtype));
    for (const auto* module : {step_decoder.get(), prefill_decoder.get()}) {
        if (!module)
            continue;
        for (int layer = 0; layer < config.decoder_layers; ++layer)
            for (const auto* prefix : {"cache_k_", "cache_v_"}) {
                const auto name = std::string(prefix) + std::to_string(layer);
                if (!module->has_input(name) || module->tensor_shape(name) != shape ||
                    module->tensor_dtype(name) != cache_dtype)
                    throw std::runtime_error("Magpie decoder cache binding mismatch: " + name);
            }
    }
    const std::vector<int64_t> encoder_shape{config.max_source_positions, config.hidden_size};
    if (!encoder->has_output("encoder_output") ||
        encoder->tensor_shape("encoder_output") != encoder_shape ||
        encoder->tensor_dtype("encoder_output") != DType::kFloat32)
        throw std::runtime_error("Magpie encoder output does not match its memory buffer");
    const auto logits = step_decoder->tensor_shape("logits");
    if (!step_decoder->has_output("logits") ||
        step_decoder->tensor_dtype("logits") != DType::kFloat32 || logits.size() != 2 ||
        logits[1] != config.num_codebooks * config.codebook_size)
        throw std::runtime_error("Magpie decoder logits disagree with its codebooks");
    const auto codec_shape = codec->tensor_shape("codec_tokens");
    if (!codec->has_input("codec_tokens") || codec->tensor_dtype("codec_tokens") != DType::kInt32 ||
        codec_shape.size() != 2 || codec_shape[0] != config.num_codebooks || codec_shape[1] <= 0 ||
        codec_shape[1] > INT32_MAX / 1024 || !codec->has_output("waveform") ||
        codec->tensor_dtype("waveform") != DType::kFloat32 ||
        codec->tensor_shape("waveform") != std::vector<int64_t>{1, codec_shape[1] * 1024})
        throw std::runtime_error("Magpie codec geometry disagrees with its waveform");
    auto state = std::make_unique<MagpieKvCache>(config.decoder_layers, max_cache, kv_dim,
                                                 options.stream, cache_dtype);
    std::unique_ptr<MagpieInferenceState> unconditional_state;
    if (config.cfg_scale > 1.0F) {
        unconditional_state = std::make_unique<MagpieKvCache>(config.decoder_layers, max_cache,
                                                              kv_dim, options.stream, cache_dtype);
    }

    const auto encoder_bytes = magpie_factory::bytes_for({positions, hidden}, sizeof(float));
    // Bundles with cross_kv.plan project the encoder output to per-layer cross
    // K/V once per request; the decoder's cross_k/cross_v inputs are those rows.
    std::unique_ptr<ITrtModule> cross_kv_projector;
    std::size_t cross_kv_bytes = encoder_bytes;
    const std::vector<std::int64_t> raw_memory_shape{config.max_source_positions,
                                                     config.hidden_size};
    if (has_cross_kv_plan) {
        cross_kv_projector = load(kMagpieCrossKvSection);
        const std::vector<std::int64_t> projected_shape{config.max_source_positions,
                                                        config.xa_n_heads * config.xa_d_head};
        if (cross_kv_projector->tensor_shape("encoder_output") != raw_memory_shape)
            throw std::runtime_error("Magpie cross-attention K/V plan has an invalid input");
        for (std::int32_t layer = 0; layer < config.decoder_layers; ++layer) {
            for (const char* stem : {"cross_k", "cross_v"}) {
                const auto name = magpie_layer_tensor_name(stem, layer);
                if (step_decoder->tensor_shape(name) != projected_shape ||
                    cross_kv_projector->tensor_shape(name) != projected_shape ||
                    step_decoder->tensor_dtype(name) != cross_kv_projector->tensor_dtype(name))
                    throw std::runtime_error(
                        "Magpie cross-attention K/V plan does not match the decoder plan");
            }
        }
        // Sized for fp32 rows, which also holds layers built in fp16.
        cross_kv_bytes = static_cast<std::size_t>(config.max_source_positions) *
                         static_cast<std::size_t>(projected_shape[1]) * sizeof(float);
    } else if (step_decoder->tensor_shape("cross_k_0") != raw_memory_shape) {
        throw std::runtime_error("Magpie decoder expects projected cross K/V but the bundle has "
                                 "no cross_kv.plan");
    }
    std::vector<MagpieCudaBuffer> cross_k;
    std::vector<MagpieCudaBuffer> cross_v;
    allocate_cross_kv_buffers(config.decoder_layers, cross_kv_bytes, cross_k, cross_v);
    std::vector<MagpieCudaBuffer> unconditional_k;
    std::vector<MagpieCudaBuffer> unconditional_v;
    if (config.cfg_scale > 1.0F)
        allocate_cross_kv_buffers(config.decoder_layers, cross_kv_bytes, unconditional_k,
                                  unconditional_v);
    MagpieCudaBuffer encoder_output(encoder_bytes);
    MagpieCudaBuffer unconditional_output(config.cfg_scale > 1.0F ? encoder_bytes : 0);

    const auto floats = [&context](const char* name) {
        const auto section = magpie_factory::require_section(context.reader, name);
        return section_to_floats(&section);
    };
    auto audio_embed = floats("audio.embed");
    auto text_embed = floats("text.embed");
    auto context_embed = floats("context.embed");
    if (audio_embed.empty() || text_embed.empty() || context_embed.empty() ||
        context_lengths.empty())
        throw std::runtime_error("Magpie embedding sections are invalid");

    auto pipeline = std::make_unique<MagpiePipeline>(
        std::move(encoder), std::move(step_decoder), std::move(state), std::move(codec),
        std::move(unconditional_state), std::move(cross_k), std::move(cross_v),
        std::move(unconditional_k), std::move(unconditional_v), std::move(encoder_output),
        std::move(unconditional_output), std::move(audio_embed), std::move(text_embed),
        std::move(context_embed), std::move(context_lengths), std::move(config), options.stream,
        make_ipa_tok(context.reader), "", primary, group.sampling_seed);
    pipeline->set_context_prefill_decoder(std::move(prefill_decoder));
    pipeline->set_cross_kv_projector(std::move(cross_kv_projector));
    return pipeline.release();
}

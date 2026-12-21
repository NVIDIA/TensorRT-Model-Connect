/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cohere_asr_v2/runtime/pipeline.h"
#include "families/cohere_asr_v2/runtime/runtime_config.h"
#include "trtmc/internal/audio.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kMaxConfigBytes = 32ULL << 20;
constexpr std::uint64_t kMaxFilterBytes = 8ULL << 20;
constexpr std::uint64_t kMaxEngineBytes = 16ULL << 30;

std::vector<char> require_section(const trtmc::BundleReader& reader, const char* name,
                                  std::uint64_t max_bytes) {
    const auto* info = reader.find_section(name);
    if (!info || info->length == 0 || info->length > max_bytes)
        throw std::runtime_error(std::string("cohere_asr_v2: invalid bundle section ") + name);
    return reader.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::cohere_asr_v2;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cohere_asr_v2 does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ISpeechTranscription::kTask)
        throw std::invalid_argument("cohere_asr_v2: unsupported task " +
                                    context.reader.info().task);

    auto config =
        parse_runtime_config(require_section(context.reader, "runtime.json", kMaxConfigBytes));
    auto mel_filters =
        parse_mel_filters(require_section(context.reader, "mel_filters.bin", kMaxFilterBytes),
                          config.frontend.feature_size, config.frontend.n_fft / 2 + 1);

    // Per TensorRT-Model-Connect's documented bundle trust boundary, core/runtime opens
    // caller-trusted .bundle archives and hands sections to family plugins via FamilyContext.
    const auto encoder_bytes = require_section(context.reader, "encoder.plan", kMaxEngineBytes);
    auto encoder = context.backend.create_module(encoder_bytes.data(), encoder_bytes.size(), {});
    if (!encoder || !encoder->ok())
        throw std::runtime_error("cohere_asr_v2: failed to load encoder.plan");

    // Share the encoder's CUDA stream with the decoder so encoder cross_k/cross_v outputs
    // can be consumed directly on device without cross-stream synchronization hazards.
    trtmc::ModuleCreateOptions dec_opts;
    dec_opts.stream = encoder->stream();
    const auto decoder_bytes = require_section(context.reader, "decoder.plan", kMaxEngineBytes);
    auto decoder =
        context.backend.create_module(decoder_bytes.data(), decoder_bytes.size(), dec_opts);
    if (!decoder || !decoder->ok())
        throw std::runtime_error("cohere_asr_v2: failed to load decoder.plan");

    return new CohereAsrV2Pipeline(std::move(encoder), std::move(decoder), std::move(config),
                                   std::move(mel_filters));
}

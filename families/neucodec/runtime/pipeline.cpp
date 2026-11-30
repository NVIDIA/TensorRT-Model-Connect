/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "pipeline.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace trtmc::neucodec {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, Profile profile)
    : decoder_(std::move(decoder)), profile_(profile) {
    if (!decoder_ || !decoder_->ok() || profile.frames < 1 || profile.frames > 250 ||
        profile.vocabulary < 2 || profile.vocabulary > 65536)
        throw std::invalid_argument("Invalid NeuCodec decoder or profile");
    if (!decoder_->has_input("codes") || !decoder_->has_output("waveform") ||
        decoder_->tensor_dtype("codes") != DType::kInt32 ||
        decoder_->tensor_dtype("waveform") != DType::kFloat32 ||
        decoder_->tensor_shape("codes") != std::vector<std::int64_t>{1, profile.frames} ||
        decoder_->tensor_shape("waveform") != std::vector<std::int64_t>{1, profile.frames * 480})
        throw std::runtime_error("NeuCodec engine bindings differ from the bundle profile");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IAudioCodebookTokensToAudio>(*this)};
}

internal::AudioResult Pipeline::run(const internal::AudioCodebookTokensToAudioRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({}, config);
    const auto& codes = request.codes;
    if (codes.codebooks != 1 || codes.frames != static_cast<std::uint64_t>(profile_.frames) ||
        codes.tokens.size() != static_cast<std::size_t>(profile_.frames) || !codes.tokens.data())
        throw std::invalid_argument(
            "NeuCodec requires exactly one codebook at the built frame length");
    for (const auto token : codes.tokens)
        if (token < 0 || token >= profile_.vocabulary)
            throw std::invalid_argument("NeuCodec token lies outside its FSQ vocabulary");
    Tensor input;
    input.data = const_cast<std::int32_t*>(codes.tokens.data());
    input.dtype = DType::kInt32;
    input.shape = {1, profile_.frames};
    const auto outputs = decoder_->forward({{"codes", input}});
    const auto output = outputs.find("waveform");
    if (output == outputs.end() || !output->second.data ||
        output->second.dtype != DType::kFloat32 ||
        output->second.shape != std::vector<std::int64_t>{1, profile_.frames * 480})
        throw std::runtime_error("NeuCodec decoder returned invalid PCM");
    const auto* samples = static_cast<const float*>(output->second.data);
    internal::AudioResult result;
    result.samples.assign(samples, samples + profile_.frames * 480);
    for (const auto sample : result.samples)
        if (!std::isfinite(sample))
            throw std::runtime_error("NeuCodec decoder returned nonfinite PCM");
    result.sample_rate = 24000;
    result.channels = 1;
    return result;
}
} // namespace trtmc::neucodec

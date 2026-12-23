/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dac/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace trtmc::dac {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype) {
    Tensor t;
    t.data = data;
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}
const Tensor& output(const TensorMap& values, const char* name,
                     const std::vector<std::int64_t>& shape, DType dtype) {
    const auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.shape != shape ||
        found->second.dtype != dtype)
        throw std::runtime_error(std::string("dac invalid engine output: ") + name);
    return found->second;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), config_(std::move(config)) {
    // The builder writes the precision of the plans into the identity prefix.
    const auto valid_identity = [this](std::string_view prefix) {
        return config_.codec_id.size() == prefix.size() + 32 &&
               config_.codec_id.compare(0, prefix.size(), prefix) == 0 &&
               std::all_of(config_.codec_id.begin() + prefix.size(), config_.codec_id.end(),
                           [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    };
    const bool identity =
        valid_identity("dac-44khz-fp16:bundle-v1:") || valid_identity("dac-44khz-fp32:bundle-v1:");
    if (!encoder_ || !decoder_ || !encoder_->ok() || !decoder_->ok() ||
        config_.sample_rate != 44100 || config_.codebooks != 9 || config_.codebook_size != 1024 ||
        config_.hop != 512 || config_.max_samples != 65536 || !identity)
        throw std::invalid_argument("dac unsupported engine, codec identity or geometry");
}
AudioCodecTokens Pipeline::encode(const AudioCodecRequest& request) {
    const std::lock_guard lock(encode_mutex_);
    if (!request.samples.data() || request.samples.empty() ||
        request.samples.size() > static_cast<std::size_t>(config_.max_samples) ||
        request.sample_rate != config_.sample_rate || request.channels != 1 ||
        (request.num_codebooks != 0 && request.num_codebooks != config_.codebooks))
        throw std::invalid_argument(
            "dac requires 1..65536 mono samples at 44100 Hz and all nine codebooks");
    if (!std::all_of(request.samples.begin(), request.samples.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("dac requires finite PCM samples");
    const auto frames =
        static_cast<std::int64_t>((request.samples.size() + config_.hop - 1) / config_.hop);
    std::vector<float> padded(static_cast<std::size_t>(frames) * config_.hop);
    std::copy(request.samples.begin(), request.samples.end(), padded.begin());
    const auto values =
        encoder_->forward({{"input_values", tensor(padded.data(), {1, 1, frames * config_.hop, 1},
                                                   DType::kFloat32)}});
    const auto& encoded =
        output(values, "audio_codes", {1, config_.codebooks, frames}, DType::kInt32);
    const auto* data = static_cast<const std::int32_t*>(encoded.data);
    AudioCodecTokens result;
    result.codes.assign(data, data + config_.codebooks * frames);
    if (!std::all_of(result.codes.begin(), result.codes.end(),
                     [&](int x) { return x >= 0 && x < config_.codebook_size; }))
        throw std::runtime_error("dac encoder returned an invalid codebook index");
    result.codebooks = config_.codebooks;
    result.frames = frames;
    result.audio_frames = static_cast<std::int64_t>(request.samples.size());
    result.sample_rate = config_.sample_rate;
    result.channels = 1;
    result.codec_id = config_.codec_id;
    return result;
}
AudioResult Pipeline::decode(const AudioCodecTokens& tokens) {
    const std::lock_guard lock(decode_mutex_);
    if (tokens.codec_id != config_.codec_id || tokens.codebooks != config_.codebooks ||
        tokens.channels != 1 || tokens.sample_rate != config_.sample_rate || tokens.frames < 1 ||
        tokens.frames > config_.max_samples / config_.hop ||
        tokens.audio_frames <= (tokens.frames - 1) * config_.hop ||
        tokens.audio_frames > tokens.frames * config_.hop ||
        tokens.codes.size() != static_cast<std::size_t>(tokens.frames) * config_.codebooks)
        throw std::invalid_argument(
            "dac codebooks, identity, audio length or format do not match the bundle");
    if (!std::all_of(tokens.codes.begin(), tokens.codes.end(),
                     [&](int x) { return x >= 0 && x < config_.codebook_size; }))
        throw std::invalid_argument("dac codebook index is outside [0,1024)");
    auto codes = tokens.codes;
    const auto values = decoder_->forward(
        {{"audio_codes",
          tensor(codes.data(), {1, config_.codebooks, tokens.frames}, DType::kInt32)}});
    const auto& decoded =
        output(values, "audio_values", {1, tokens.frames * config_.hop}, DType::kFloat32);
    const auto* data = static_cast<const float*>(decoded.data);
    if (!std::all_of(data, data + decoded.numel(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("dac decoder returned nonfinite PCM");
    AudioResult result;
    result.samples.assign(data, data + tokens.audio_frames);
    result.num_samples = static_cast<std::int32_t>(tokens.audio_frames);
    result.sample_rate = config_.sample_rate;
    result.num_channels = 1;
    return result;
}
} // namespace trtmc::dac

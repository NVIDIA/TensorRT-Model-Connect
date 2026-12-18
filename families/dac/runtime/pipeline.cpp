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
        found->second.dtype != dtype ||
        reinterpret_cast<std::uintptr_t>(found->second.data) %
            (dtype == DType::kInt32 ? alignof(std::int32_t) : alignof(float)))
        throw std::runtime_error(std::string("dac invalid engine output: ") + name);
    return found->second;
}
} // namespace
bool Config::valid() const {
    constexpr std::string_view prefix = "dac-44khz-fp32:bundle-v1:";
    return sample_rate == 44100 && codebooks == 9 && codebook_size == 1024 && hop == 512 &&
           max_samples == 65536 && codec_id.size() == prefix.size() + 32 &&
           codec_id.compare(0, prefix.size(), prefix) == 0 &&
           std::all_of(codec_id.begin() + prefix.size(), codec_id.end(),
                       [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), config_(std::move(config)) {
    if (!encoder_ || !decoder_ || !encoder_->ok() || !decoder_->ok() || !config_.valid())
        throw std::invalid_argument("dac unsupported engine, codec identity or geometry");
}
namespace {
const internal::ConfigField fields[] = {{"num_codebooks", internal::ConfigKind::I64,
                                         std::int64_t{0},
                                         "Use nine codebooks; zero selects the bundle default."}};
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IAudioToCodecTokens>(*this, fields),
            internal::bind<internal::ICodecTokensToAudio>(*this)};
}
internal::CodecTokenPacket Pipeline::run(const internal::AudioToCodecTokensRequest& request,
                                         internal::ConfigView options) {
    internal::validate_config(fields, options);
    const auto books = *internal::config_get<std::int64_t>(options, fields, "num_codebooks");
    if (books != 0 && books != config_.codebooks)
        throw internal::ConfigError("dac requires all nine codebooks");
    const auto& audio = request.audio;
    if (!audio.sample_rate ||
        *audio.sample_rate != static_cast<std::uint32_t>(config_.sample_rate) ||
        audio.channels != 1)
        throw std::invalid_argument("dac requires mono PCM at 44100 Hz");
    auto result = encode({audio.samples, config_.sample_rate, 1, static_cast<std::int32_t>(books)});
    return {std::move(result.codes),
            static_cast<std::uint64_t>(result.codebooks),
            static_cast<std::uint64_t>(result.frames),
            static_cast<std::uint64_t>(result.audio_frames),
            static_cast<std::uint32_t>(result.sample_rate),
            static_cast<std::uint32_t>(result.channels),
            std::move(result.codec_id)};
}
internal::AudioResult Pipeline::run(const internal::CodecTokensToAudioRequest& request,
                                    internal::ConfigView options) {
    internal::validate_config({}, options);
    auto result = decode_packet(request.packet);
    return {std::move(result.samples), static_cast<std::uint32_t>(result.sample_rate),
            static_cast<std::uint32_t>(result.num_channels)};
}
AudioCodecTokens Pipeline::encode(const AudioCodecRequest& request) {
    const std::lock_guard lock(encode_mutex_);
    if (!request.samples.data() ||
        reinterpret_cast<std::uintptr_t>(request.samples.data()) % alignof(float) ||
        request.samples.empty() ||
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
    return decode_packet({{{tokens.codes.data(), tokens.codes.size()},
                           static_cast<std::uint64_t>(tokens.codebooks),
                           static_cast<std::uint64_t>(tokens.frames)},
                          static_cast<std::uint64_t>(tokens.audio_frames),
                          static_cast<std::uint32_t>(tokens.sample_rate),
                          static_cast<std::uint32_t>(tokens.channels),
                          tokens.codec_id});
}
AudioResult Pipeline::decode_packet(const internal::CodecTokenPacketView& tokens) {
    const std::lock_guard lock(decode_mutex_);
    const auto frames = tokens.codes.frames;
    const auto ids = tokens.codes.tokens;
    if (tokens.codec_id.size() != config_.codec_id.size() || !tokens.codec_id.data() ||
        tokens.codec_id != config_.codec_id ||
        tokens.codes.codebooks != static_cast<std::uint64_t>(config_.codebooks) ||
        tokens.channels != 1 ||
        tokens.sample_rate != static_cast<std::uint32_t>(config_.sample_rate) || !frames ||
        frames > static_cast<std::uint64_t>(config_.max_samples / config_.hop) ||
        tokens.audio_frames <= (frames - 1) * config_.hop ||
        tokens.audio_frames > frames * config_.hop || ids.size() != frames * config_.codebooks ||
        !ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::int32_t))
        throw std::invalid_argument(
            "dac codebooks, identity, audio length or format do not match the bundle");
    if (!std::all_of(ids.begin(), ids.end(),
                     [&](int x) { return x >= 0 && x < config_.codebook_size; }))
        throw std::invalid_argument("dac codebook index is outside [0,1024)");
    std::vector<std::int32_t> codes(ids.begin(), ids.end());
    const auto values = decoder_->forward(
        {{"audio_codes",
          tensor(codes.data(), {1, config_.codebooks, static_cast<std::int64_t>(frames)},
                 DType::kInt32)}});
    const auto& decoded =
        output(values, "audio_values", {1, static_cast<std::int64_t>(frames) * config_.hop},
               DType::kFloat32);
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

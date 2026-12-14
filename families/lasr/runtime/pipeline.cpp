/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lasr/runtime/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::lasr {
namespace {

constexpr const char* kInput = "waveform";
constexpr const char* kOutput = "frame_ids";

void require_io(const ITrtModule& module, const char* name, bool input, DType dtype) {
    const bool present = input ? module.has_input(name) : module.has_output(name);
    if (!present || module.tensor_dtype(name) != dtype)
        throw std::runtime_error(std::string("lasr encoder engine lacks the ") +
                                 (input ? "input " : "output ") + name + " of the bundle's type");
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, Geometry geometry, Vocabulary vocabulary)
    : encoder_(std::move(encoder)), geometry_(geometry), vocabulary_(std::move(vocabulary)) {
    if (!encoder_ || !encoder_->ok())
        throw std::runtime_error("lasr needs a loaded encoder engine");
    if (vocabulary_.size() != static_cast<std::size_t>(geometry_.vocab_size))
        throw std::runtime_error("lasr vocabulary does not match the CTC head's width");
    const auto inputs = encoder_->input_info();
    const auto outputs = encoder_->output_info();
    if (inputs.size() != 1 || inputs.front().name != kInput || outputs.size() != 1 ||
        outputs.front().name != kOutput || outputs.front().shape.size() != 1 ||
        encoder_->input_rank(kInput) != 1 || encoder_->optimization_profile_count() != 1)
        throw std::runtime_error("lasr encoder engine must take one rank-1 waveform in one profile "
                                 "and return only rank-1 frame_ids");
    require_io(*encoder_, kInput, true, DType::kFloat32);
    require_io(*encoder_, kOutput, false, DType::kInt32);
    const auto low = encoder_->input_profile_shape(kInput, 0, ProfileShapeSelector::kMin);
    const auto high = encoder_->input_profile_shape(kInput, 0, ProfileShapeSelector::kMax);
    if (low.size() != 1 || high.size() != 1 || low[0] > geometry_.min_samples ||
        high[0] < geometry_.max_samples)
        throw std::runtime_error(
            "lasr encoder engine profile does not cover the bundle's sample range");
    const auto out_dim = outputs.front().shape.front();
    const auto expected_min_frames = geometry_.output_frames(geometry_.min_samples);
    const auto expected_max_frames = geometry_.output_frames(geometry_.max_samples);
    const auto profile_min_frames = geometry_.output_frames(low[0]);
    const auto profile_max_frames = geometry_.output_frames(high[0]);
    const bool variable_output =
        expected_min_frames != expected_max_frames || profile_min_frames != profile_max_frames;
    if (variable_output && !encoder_->input_is_dynamic(kInput))
        throw std::runtime_error(
            "lasr encoder engine has a static input for a variable-length sample range");
    // TrtModuleImpl::output_info() reports the output shape inferred at the profile's max input
    // for dynamic engines (or the declared static shape for static engines).
    if (out_dim != -1 && out_dim != profile_max_frames)
        throw std::runtime_error(
            "lasr encoder engine frame_ids shape does not match the profile's maximum output "
            "frames");
    if (!variable_output && out_dim != -1 && out_dim != expected_min_frames)
        throw std::runtime_error(
            "lasr encoder engine frame_ids shape does not match the fixed output frames");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ISpeechTranscription>(*this)};
}

TextResult Pipeline::run(const internal::SpeechTranscriptionRequest& request,
                         internal::ConfigView options) {
    internal::validate_config({}, options);
    if (request.source_language)
        throw std::invalid_argument(
            "lasr transcribes without a language hint; omit source_language");
    const internal::AudioView& audio = request.audio;
    if (audio.samples.data() == nullptr || audio.samples.empty())
        throw std::invalid_argument("lasr requires float32 PCM input");
    const auto rate = audio.sample_rate.value_or(static_cast<std::uint32_t>(geometry_.sample_rate));
    if (rate != static_cast<std::uint32_t>(geometry_.sample_rate))
        throw std::invalid_argument("lasr requires " + std::to_string(geometry_.sample_rate) +
                                    " Hz audio, not " + std::to_string(rate) +
                                    " Hz; it ships no resampler");
    const auto channels = audio.channels == 0 ? 1U : audio.channels;
    const auto values = static_cast<std::uint64_t>(audio.samples.size());
    if (values % channels != 0)
        throw std::invalid_argument("lasr input is not a whole number of audio frames");
    const auto count_u64 = values / channels;
    if (count_u64 < static_cast<std::uint64_t>(geometry_.min_samples) ||
        count_u64 > static_cast<std::uint64_t>(geometry_.max_samples))
        throw std::invalid_argument("lasr accepts " + std::to_string(geometry_.min_samples) +
                                    " to " + std::to_string(geometry_.max_samples) +
                                    " samples, not " + std::to_string(count_u64));
    const auto count = static_cast<std::int64_t>(count_u64);
    if (!std::all_of(audio.samples.begin(), audio.samples.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("lasr received a non-finite audio sample");

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto waveform = mix_mono(audio.samples.data(), values, channels);
    std::vector<std::int32_t> frame_ids;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Tensor input{
            waveform.data(), {static_cast<std::int64_t>(waveform.size())}, DType::kFloat32};
        const auto outputs = encoder_->forward({{kInput, input}});
        const auto found = outputs.find(kOutput);
        const auto frames = geometry_.output_frames(count);
        if (found == outputs.end() || found->second.dtype != DType::kInt32 ||
            found->second.data == nullptr ||
            found->second.shape != std::vector<std::int64_t>{frames})
            throw std::runtime_error("lasr encoder engine did not return " +
                                     std::to_string(frames) + " int32 frame ids");
        const auto* begin = static_cast<const std::int32_t*>(found->second.data);
        frame_ids.assign(begin, begin + frames);
    }
    const auto after_encoder = Clock::now();
    for (const auto id : frame_ids)
        if (id < 0 || id >= geometry_.vocab_size)
            throw std::runtime_error("lasr encoder engine returned the frame id " +
                                     std::to_string(id) + " outside the vocabulary");
    TextResult result;
    result.token_ids = collapse(frame_ids.data(), static_cast<std::int64_t>(frame_ids.size()),
                                vocabulary_.blank_id());
    result.text = vocabulary_.decode(result.token_ids);
    result.prefill_ms = std::chrono::duration<double, std::milli>(after_encoder - start).count();
    result.decode_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - after_encoder).count();
    return result;
}

} // namespace trtmc::lasr

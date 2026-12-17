/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/joy_echo/runtime/pipeline.h"

#include "families/joy_echo/runtime/sampling.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#ifdef TRTMC_JOY_ECHO_TEST_TRACE
#include <cstdlib>
#include <fstream>
#endif
namespace trtmc::joy_echo {
namespace {
const std::array<internal::ConfigField, 1> fields{{
    {"seed", internal::ConfigKind::I64, int64_t{0},
     "Portable continuous Gaussian stream seed (uint32)"},
}};
const Tensor& require_output(const TensorMap& values, const char* name, DType dtype,
                             std::initializer_list<int64_t> shape) {
    const auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != dtype ||
        !std::equal(shape.begin(), shape.end(), found->second.shape.begin(),
                    found->second.shape.end()))
        throw std::runtime_error(std::string("joy_echo invalid component output: ") + name);
    return found->second;
}
std::vector<float> output(const TensorMap& values, const char* name,
                          std::initializer_list<int64_t> shape) {
    const auto& tensor = require_output(values, name, DType::kFloat32, shape);
    const auto* p = static_cast<const float*>(tensor.data);
    std::vector<float> result(p, p + tensor.numel());
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("joy_echo nonfinite component output");
    return result;
}
std::string prompt(std::string_view text) {
    for (unsigned char c : text)
        if (c > 126 || (c < 32 && c != '\t' && c != '\n' && c != '\r'))
            throw std::invalid_argument("joy_echo requires printable ASCII, tabs, and line breaks");
    size_t first = 0, last = text.size();
    while (first < last && std::isspace(static_cast<unsigned char>(text[first])))
        ++first;
    while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1])))
        --last;
    if (first == last)
        throw std::invalid_argument("joy_echo requires a nonempty caption");
    return std::string(text.substr(first, last - first));
}
} // namespace
Pipeline::Pipeline(EngineLoader loader, std::unique_ptr<ITokenizer> tokenizer)
    : loader_(std::move(loader)), tokenizer_(std::move(tokenizer)) {
    if (!loader_ || !tokenizer_)
        throw std::invalid_argument("joy_echo requires all components and its tokenizer");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToAudioVideo>(*this, {fields.data(), fields.size()})};
}
internal::AudioVideoResult Pipeline::run(const internal::TextToAudioVideoRequest& request,
                                         internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t seed = 0;
    for (const auto& field : config)
        if (field.name == "seed")
            seed = internal::config_value_as<int64_t>(field.value);
    if (seed < 0 || seed > std::numeric_limits<uint32_t>::max())
        throw internal::ConfigError("joy_echo requires a uint32 seed");
    auto ids = tokenizer_->encode(prompt(request.prompt));
    if (ids.empty() || ids.front() != 2)
        throw std::runtime_error("joy_echo tokenizer omitted the published BOS token");
    if (std::any_of(ids.begin() + 1, ids.end(),
                    [&](auto id) { return tokenizer_->is_special(id); }))
        throw std::invalid_argument("joy_echo does not accept tokenizer control spellings");
    if (ids.size() > 1024)
        ids.resize(1024);
    std::vector<int32_t> padded(1024, 0), mask(1024, 0);
    std::copy(ids.begin(), ids.end(), padded.end() - static_cast<std::ptrdiff_t>(ids.size()));
    std::fill(mask.end() - static_cast<std::ptrdiff_t>(ids.size()), mask.end(), 1);
    auto load = [&](const char* name) {
        auto engine = loader_(name);
        if (!engine || !engine->ok())
            throw std::runtime_error("joy_echo cannot load component");
        return engine;
    };
    auto engine = load("text.plan");
    auto encoded = engine->forward({{"input_ids", {padded.data(), {1, 1024}, DType::kInt32}},
                                    {"attention_mask", {mask.data(), {1, 1024}, DType::kInt32}}});
    auto video_context = output(encoded, "video_context", {1, 1024, 4096});
    auto audio_context = output(encoded, "audio_context", {1, 1024, 2048});
    const auto& mask_tensor = require_output(encoded, "context_mask", DType::kInt32, {1, 1024});
    const auto* context_mask = static_cast<const int32_t*>(mask_tensor.data);
    mask.assign(context_mask, context_mask + 1024);
    if (std::any_of(mask.begin(), mask.end(),
                    [](int32_t value) { return value != 0 && value != 1; }))
        throw std::runtime_error("joy_echo nonbinary connector mask");
    engine.reset();
#ifdef TRTMC_JOY_ECHO_TEST_TRACE
    std::ofstream trace;
    if (const auto* path = std::getenv("TRTMC_JOY_ECHO_TEST_TRACE"); path && *path) {
        trace.exceptions(std::ios::failbit | std::ios::badbit);
        trace.open(path, std::ios::binary);
    }
    const auto capture = [&](const auto& values) {
        if (trace.is_open())
            trace.write(reinterpret_cast<const char*>(values.data()),
                        values.size() * sizeof(values.front()));
    };
#else
    const auto capture = [](const auto&) {};
#endif
    // Test evidence contains the conditioning, initial noise and each updated video latent.
    capture(video_context);
    capture(audio_context);
    capture(mask);
    NoiseStream stream(static_cast<uint64_t>(seed));
    auto video = stream.normal(2 * 128 * 8 * 8), audio = stream.normal(9 * 128);
    capture(video);
    engine = load("denoiser.plan");
    for (size_t index = 0; index < 8; ++index) {
        float sigma = kSigmas[index];
        auto predictions = engine->forward(
            {{"video", {video.data(), {1, 2, 128, 8, 8}, DType::kFloat32}},
             {"audio", {audio.data(), {1, 9, 128}, DType::kFloat32}},
             {"video_context", {video_context.data(), {1, 1024, 4096}, DType::kFloat32}},
             {"audio_context", {audio_context.data(), {1, 1024, 2048}, DType::kFloat32}},
             {"attention_mask", {mask.data(), {1, 1024}, DType::kInt32}},
             {"sigma", {&sigma, {1}, DType::kFloat32}}});
        auto velocity = output(predictions, "velocity", {1, 128, 128});
        // The transformer returns patch-major [F*H*W,C]. The video sampler is NFCHW.
        std::vector<float> video_velocity(velocity.size());
        for (size_t f = 0; f < 2; ++f)
            for (size_t c = 0; c < 128; ++c)
                for (size_t y = 0; y < 8; ++y)
                    for (size_t x = 0; x < 8; ++x)
                        video_velocity[((f * 128 + c) * 8 + y) * 8 + x] =
                            velocity[((f * 8 + y) * 8 + x) * 128 + c];
        auto audio_velocity = output(predictions, "audio_velocity", {1, 9, 128});
        std::vector<float> video_noise, audio_noise;
        if (index < 7) {
            video_noise = stream.normal(video.size());
            audio_noise = stream.normal(audio.size());
        }
        step(video, video_velocity, sigma, kSigmas[index + 1], video_noise);
        step(audio, audio_velocity, sigma, kSigmas[index + 1], audio_noise);
        capture(video);
    }
#ifdef TRTMC_JOY_ECHO_TEST_TRACE
    if (trace.is_open())
        trace.close();
#endif
    engine.reset();
    internal::AudioVideoResult result;
    engine = load("video_decoder.plan");
    result.video.frames.pixels =
        output(engine->forward({{"video", {video.data(), {1, 2, 128, 8, 8}, DType::kFloat32}}}),
               "frames", {1, 9, 256, 256, 3});
    result.video.frames.height = result.video.frames.width = 256;
    result.video.frames.channels = 3;
    result.video.frames.num_frames = 9;
    for (int frame = 0; frame < 9; ++frame)
        result.video.timestamps_seconds.push_back(frame / 25.);
    engine.reset();
    engine = load("audio_decoder.plan");
    auto waveform =
        output(engine->forward({{"audio", {audio.data(), {1, 9, 128}, DType::kFloat32}}}),
               "waveform", {1, 2, 15840});
    result.audio.samples.assign(2 * 17280, 0);
    for (size_t sample = 0; sample < 15840; ++sample)
        for (size_t channel = 0; channel < 2; ++channel)
            result.audio.samples[2 * sample + channel] = waveform[channel * 15840 + sample];
    result.audio.sample_rate = 48000;
    result.audio.channels = 2;
    result.audio_start_seconds = 0.;
    return result;
}
} // namespace trtmc::joy_echo

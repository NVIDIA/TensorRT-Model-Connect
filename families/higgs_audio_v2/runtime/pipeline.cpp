/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/higgs_audio_v2/runtime/pipeline.h"

#include "families/higgs_audio_v2/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
namespace trtmc::higgs_audio_v2 {
namespace {
Tensor tensor(void* ptr, std::vector<std::int64_t> shape, DType type = DType::kFloat32) {
    Tensor result;
    result.data = ptr;
    result.shape = std::move(shape);
    result.dtype = type;
    return result;
}
std::vector<float> output(const TensorMap& map, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = map.find(name);
    if (i == map.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("higgs_audio_v2 invalid output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("higgs_audio_v2 nonfinite engine output");
    return result;
}
constexpr internal::ConfigField audio_fields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{128}},
     "Maximum audio decoder steps"},
    {"seed", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{-1}},
     "Generation seed. Greedy decoding is deterministic."},
};
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITrtModule> codec,
                   Tokenizer tokenizer)
    : decoder_(std::move(decoder)), codec_(std::move(codec)), tokenizer_(std::move(tokenizer)) {
    if (!decoder_ || !decoder_->ok() || !codec_ || !codec_->ok())
        throw std::invalid_argument("higgs_audio_v2 requires two valid TensorRT engines");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToAudio>(*this, audio_fields)};
}

internal::AudioResult Pipeline::run(const internal::TextToAudioRequest& request,
                                    internal::ConfigView values) {
    const auto limit =
        internal::config_get<std::int64_t>(values, audio_fields, "max_new_tokens").value_or(128);
    const auto seed = internal::config_get<std::int64_t>(values, audio_fields, "seed").value_or(-1);
    if (limit < 17 || limit > 128 || seed < -1 || seed > INT32_MAX)
        throw internal::ConfigError(
            "higgs_audio_v2 requires 17 to 128 decoder steps and a valid seed");
    AudioGenerationConfig config;
    config.max_new_tokens = static_cast<std::int32_t>(limit);
    config.seed = static_cast<std::int32_t>(seed);
    auto result = generate_audio(std::string(request.prompt), config);
    return {std::move(result.samples), static_cast<std::uint32_t>(result.sample_rate),
            static_cast<std::uint32_t>(result.num_channels)};
}

Codes Pipeline::generate_codes(const std::string& prompt, const AudioGenerationConfig& config) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    return generate_codes_locked(prompt, config);
}

Codes Pipeline::generate_codes_locked(const std::string& prompt,
                                      const AudioGenerationConfig& config) {
    if (config.max_new_tokens < 17 || config.max_new_tokens > 128 ||
        config.talker_max_new_tokens != 0 || !config.description.empty() || config.seed < -1)
        throw std::invalid_argument(
            "higgs_audio_v2 supports greedy TTS with 17 to 128 new decoder steps");
    constexpr std::size_t kMaximumPromptBytes = 8 * 1024;
    if (prompt.size() > kMaximumPromptBytes)
        throw std::invalid_argument("higgs_audio_v2 prompt exceeds 8 KiB");
    const auto plain = tokenizer_.encode(prompt);
    if (plain.empty() || Tokenizer::trim_utterance(prompt).empty() ||
        std::any_of(plain.begin(), plain.end(), [](auto id) { return id >= 128000; }))
        throw std::invalid_argument("higgs_audio_v2 requires plain UTF-8 speech text");
    auto ids = tokenizer_.encode_prompt(prompt);
    if (ids.size() + config.max_new_tokens > 512)
        throw std::invalid_argument(
            "higgs_audio_v2 prompt and audio exceed the 512-token capacity");
    std::vector<std::array<std::int32_t, 8>> generated;
    int eos_remaining = -1;
    for (int step = 0; step < config.max_new_tokens; ++step) {
        std::vector<std::int32_t> input(512, 0), audio(512 * 8, 1024);
        std::copy(ids.begin(), ids.end(), input.begin());
        const auto prompt_length = ids.size() - generated.size();
        for (std::size_t t = 0; t < generated.size(); ++t)
            std::copy(generated[t].begin(), generated[t].end(),
                      audio.begin() + (prompt_length + t) * 8);
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        const auto logits = output(
            decoder_->forward({{"input_ids", tensor(input.data(), {1, 512}, DType::kInt32)},
                               {"audio_ids", tensor(audio.data(), {1, 512, 8}, DType::kInt32)},
                               {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 8, 1026});
        if (ids.back() == 128014)
            ++eos_remaining;
        std::array<std::int32_t, 8> next{};
        for (int c = 0; c < 8; ++c) {
            const auto begin = logits.begin() + c * 1026;
            next[c] = static_cast<std::int32_t>(std::max_element(begin, begin + 1026) - begin);
            if (step <= c)
                next[c] = 1024;
            if (eos_remaining >= c + 1)
                next[c] = 1025;
        }
        generated.push_back(next);
        const bool any_eos =
            std::any_of(next.begin(), next.end(), [](auto id) { return id == 1025; });
        const bool all_eos =
            std::all_of(next.begin(), next.end(), [](auto id) { return id == 1025; });
        const bool delayed = any_eos || ids.back() == 128014;
        ids.push_back(all_eos ? 128009 : delayed ? 128014 : 128016);
        if (any_eos && eos_remaining == -1)
            eos_remaining = 0;
        if (all_eos)
            break;
    }
    int start = -1, end = static_cast<int>(generated.size());
    for (int t = 0; t < end; ++t)
        if (std::all_of(generated[t].begin(), generated[t].end(),
                        [](auto id) { return id == 1024; }))
            start = t;
    if (start < 0)
        throw std::runtime_error("higgs_audio_v2 generated no audio BOS frame");
    for (int t = start; t < end; ++t)
        if (std::all_of(generated[t].begin(), generated[t].end(),
                        [](auto id) { return id == 1025; })) {
            end = t;
            break;
        }
    Codes result;
    result.frames = end - start - 8;
    if (result.frames < 1 || result.frames > 128)
        throw std::runtime_error("higgs_audio_v2 generated no complete audio frames");
    result.values.resize(8 * result.frames);
    for (int c = 0; c < 8; ++c)
        for (int f = 0; f < result.frames; ++f)
            result.values[c * result.frames + f] =
                std::clamp(generated.at(start + 1 + f + c)[c], 0, 1023);
    return result;
}
AudioResult Pipeline::generate_audio(const std::string& prompt,
                                     const AudioGenerationConfig& config) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    auto codes = generate_codes_locked(prompt, config);
    auto samples = output(
        codec_->forward(
            {{"audio_codes", tensor(codes.values.data(), {1, 8, codes.frames}, DType::kInt32)}}),
        "audio_values", {1, codes.frames * 960});
    return {std::move(samples), codes.frames * 960, 24000, 1};
}
} // namespace trtmc::higgs_audio_v2

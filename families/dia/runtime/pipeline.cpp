/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dia/runtime/pipeline.h"

#include "families/dia/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
namespace trtmc::dia {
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
        throw std::runtime_error("dia invalid output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("dia nonfinite engine output");
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITrtModule> codec)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), codec_(std::move(codec)) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !codec_ || !codec_->ok())
        throw std::invalid_argument("dia requires three valid TensorRT engines");
}
Codes Pipeline::generate_codes(const std::string& prompt, const AudioGenerationConfig& config) {
    if (config.max_new_tokens < 17 || config.max_new_tokens > 128 ||
        config.talker_max_new_tokens != 0 || !config.description.empty() || config.seed < -1)
        throw std::invalid_argument("dia supports greedy TTS with 17 to 128 new decoder steps");
    auto text = tokenize(prompt);
    std::vector<std::int32_t> ids(256);
    std::copy(text.begin(), text.end(), ids.begin());
    std::vector<float> mask(256, -1e30F);
    std::fill(mask.begin(), mask.begin() + text.size(), 0.F);
    auto memory =
        output(encoder_->forward({{"input_ids", tensor(ids.data(), {1, 256}, DType::kInt32)},
                                  {"text_mask", tensor(mask.data(), {1, 1, 1, 256})}}),
               "encoder_hidden", {1, 256, 1024});
    const std::array<int, 9> delays{{0, 8, 9, 10, 11, 12, 13, 14, 15}};
    auto remaining = delays;
    std::array<bool, 9> finished{};
    bool active = false;
    std::vector<std::int32_t> sequence(160 * 9, 1025);
    std::fill(sequence.begin(), sequence.begin() + 9, 1026);
    int length = 1;
    for (int step = 0; step < config.max_new_tokens; ++step) {
        // Apply the published BOS delay mask before every full-prefix evaluation.
        for (int t = 0; t < std::min(length, 16); ++t)
            for (int c = 0; c < 9; ++c)
                if (t <= delays[c])
                    sequence[t * 9 + c] = 1026;
        std::int32_t last = length - 1;
        const auto logits = output(
            decoder_->forward({{"audio_ids", tensor(sequence.data(), {1, 160, 9}, DType::kInt32)},
                               {"encoder_hidden", tensor(memory.data(), {1, 256, 1024})},
                               {"text_mask", tensor(mask.data(), {1, 1, 1, 256})},
                               {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 9, 1028});
        std::array<std::int32_t, 9> next{};
        for (int c = 0; c < 9; ++c) {
            const auto begin = logits.begin() + c * 1028;
            next[c] = static_cast<std::int32_t>(
                std::max_element(begin, begin + (c == 0 ? 1025 : 1024)) - begin);
        }
        active = active || next[0] == 1024 || length == config.max_new_tokens - 15;
        for (int c = 0; c < 9; ++c) {
            if (active && remaining[c] == 0)
                next[c] = 1024;
            if (finished[c])
                next[c] = 1025;
            sequence[length * 9 + c] = next[c];
            if (next[c] == 1024)
                finished[c] = true;
            if (active)
                --remaining[c];
        }
        ++length;
        if (std::all_of(finished.begin(), finished.end(), [](bool v) { return v; }))
            break;
    }
    for (int t = 0; t < std::min(length, 16); ++t)
        for (int c = 0; c < 9; ++c)
            if (t <= delays[c])
                sequence[t * 9 + c] = 1026;
    int start = 0, padding = 0;
    for (int t = 0; t < length; ++t) {
        start += sequence[t * 9] == 1026;
        padding += sequence[t * 9] == 1025;
    }
    const int end = length - padding - 1;
    Codes result;
    result.frames = end - start;
    if (result.frames < 1 || result.frames > 128)
        throw std::runtime_error("dia generated no complete audio frames");
    result.values.resize(9 * result.frames);
    for (int c = 0; c < 9; ++c)
        for (int f = 0; f < result.frames; ++f) {
            const int t = start + f + delays[c];
            if (t >= length)
                throw std::runtime_error("dia incomplete delay flush");
            const auto id = sequence[t * 9 + c];
            if (id < 0 || id >= 1024)
                throw std::runtime_error("dia invalid generated codebook token");
            result.values[c * result.frames + f] = id;
        }
    return result;
}
AudioResult Pipeline::generate_audio(const std::string& prompt,
                                     const AudioGenerationConfig& config) {
    auto codes = generate_codes(prompt, config);
    auto samples = output(
        codec_->forward(
            {{"audio_codes", tensor(codes.values.data(), {1, 9, codes.frames}, DType::kInt32)}}),
        "audio_values", {1, codes.frames * 512});
    return {std::move(samples), codes.frames * 512, 44100, 1};
}
} // namespace trtmc::dia

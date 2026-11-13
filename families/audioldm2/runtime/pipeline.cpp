/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/audioldm2/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <unicode/utf8.h>
namespace trtmc::audioldm2 {
namespace {
Tensor tensor(void* ptr, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor result;
    result.data = ptr;
    result.shape = std::move(shape);
    result.dtype = dtype;
    return result;
}
std::vector<float> output(const TensorMap& map, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = map.find(name);
    if (i == map.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("audioldm2 invalid engine output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("audioldm2 nonfinite engine output");
    return result;
}
void utf8(const std::string& text) {
    if (text.size() > 16384)
        throw std::invalid_argument("audioldm2 prompt exceeds its text profile");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), cursor, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("audioldm2 requires valid UTF-8 text");
    }
}
} // namespace
Pipeline::Pipeline(Modules modules, BpeTokenizer clap, T5Tokenizer t5, Schedules schedules,
                   std::vector<float> time_exponents)
    : modules_(std::move(modules)), clap_(std::move(clap)), t5_(std::move(t5)),
      schedules_(std::move(schedules)), time_exponents_(std::move(time_exponents)) {
    if (time_exponents_.size() != 64 || time_exponents_.front() != 0 ||
        !std::all_of(time_exponents_.begin(), time_exponents_.end(),
                     [](float v) { return std::isfinite(v) && v <= 0 && v > -10; }))
        throw std::invalid_argument("audioldm2 invalid timestep exponents");
    for (const auto& module : modules_)
        if (!module || !module->ok())
            throw std::invalid_argument("audioldm2 requires eight valid engines");
    for (int steps = 1; steps <= 8; ++steps) {
        const auto it = schedules_.find(steps);
        if (it == schedules_.end() || it->second.size() != static_cast<std::size_t>(steps))
            throw std::invalid_argument("audioldm2 invalid scheduler profile");
        for (const auto& entry : it->second)
            if (!std::isfinite(entry[0]) || entry[0] < 0 || entry[0] > 999 ||
                !std::isfinite(entry[1]) || entry[1] <= 0 || entry[1] > 1 ||
                !std::isfinite(entry[2]) || entry[2] <= 0 || entry[2] > 1)
                throw std::invalid_argument("audioldm2 invalid scheduler coefficients");
    }
}
Pipeline::Tokens Pipeline::tokenize(const std::string& text) const {
    utf8(text);
    Tokens result{clap_.encode(text), t5_.encode(text)};
    if (result.clap.size() > 64 || result.t5.empty() || result.t5.size() > 64)
        throw std::invalid_argument("audioldm2 prompt exceeds its 64-token profile");
    return result;
}
Pipeline::Conditioning Pipeline::condition(const Tokens& positive, const Tokens& negative) {
    const std::size_t length = positive.t5.size();
    std::vector<std::int32_t> cids(128, 1), pos(128, 1), tids(128, 0);
    std::vector<float> cmask(128, -1e30F), tmask(128, -1e30F);
    const Tokens* branches[]{&negative, &positive};
    for (int b = 0; b < 2; ++b) {
        const auto& t = *branches[b];
        std::copy(t.clap.begin(), t.clap.end(), cids.begin() + b * 64);
        int position = 1;
        for (std::size_t i = 0; i < t.clap.size(); ++i) {
            cmask[b * 64 + i] = 0;
            if (t.clap[i] != 1)
                pos[b * 64 + i] = ++position;
        }
        auto ids = t.t5;
        // The published pipeline truncates the negative T5 prompt to positive length.
        if (ids.size() > length) {
            ids.resize(length);
            ids.back() = 1;
        }
        std::copy(ids.begin(), ids.end(), tids.begin() + b * 64);
        std::fill(tmask.begin() + b * 64, tmask.begin() + b * 64 + ids.size(), 0);
    }
    auto clap =
        output(modules_[0]->forward({{"input_ids", tensor(cids.data(), {2, 64}, DType::kInt32)},
                                     {"position_ids", tensor(pos.data(), {2, 64}, DType::kInt32)},
                                     {"attention_mask", tensor(cmask.data(), {2, 1, 1, 64})}}),
               "clap_embedding_output", {2, 1, 512});
    auto text =
        output(modules_[1]->forward({{"input_ids", tensor(tids.data(), {2, 64}, DType::kInt32)},
                                     {"attention_mask", tensor(tmask.data(), {2, 1, 1, 64})}}),
               "t5_embedding_output", {2, 64, 1024});
    auto projected =
        output(modules_[2]->forward({{"clap_embedding", tensor(clap.data(), {2, 1, 512})},
                                     {"t5_embedding", tensor(text.data(), {2, 64, 1024})}}),
               "projected_hidden", {2, 69, 768});
    std::vector<float> embeddings(2 * 80 * 768), mask(160, -1e30F), language(2 * 8 * 768);
    for (int b = 0; b < 2; ++b) {
        std::copy_n(projected.begin() + b * 69 * 768, (length + 4) * 768,
                    embeddings.begin() + b * 80 * 768);
        std::copy_n(projected.begin() + (b * 69 + 68) * 768, 768,
                    embeddings.begin() + (b * 80 + length + 4) * 768);
        std::fill_n(mask.begin() + b * 80, 4, 0);
        std::copy_n(tmask.begin() + b * 64, length, mask.begin() + b * 80 + 4);
        mask[b * 80 + length + 4] = 0;
    }
    for (int step = 0; step < 8; ++step) {
        std::int32_t last = static_cast<std::int32_t>(length + 4 + step);
        auto next =
            output(modules_[3]->forward({{"inputs_embeds", tensor(embeddings.data(), {2, 80, 768})},
                                         {"attention_mask", tensor(mask.data(), {2, 1, 1, 80})},
                                         {"last_index", tensor(&last, {1}, DType::kInt32)}}),
                   "next_hidden", {2, 1, 768});
        for (int b = 0; b < 2; ++b) {
            std::copy_n(next.begin() + b * 768, 768, language.begin() + (b * 8 + step) * 768);
            std::copy_n(next.begin() + b * 768, 768,
                        embeddings.begin() + (b * 80 + last + 1) * 768);
            mask[b * 80 + last + 1] = 0;
        }
    }
    // UNet's upstream attention adapter uses -10000 for masked T5 keys.
    for (float& value : tmask)
        if (value < 0)
            value = -10000;
    return {std::move(text), std::move(tmask), std::move(language)};
}
AudioResult Pipeline::generate_audio(const std::string& prompt,
                                     const AudioDiffusionConfig& config) {
    const int steps = config.num_steps == 0 ? 2 : config.num_steps;
    float guidance = config.guidance_scale == -1 ? 3.5F : config.guidance_scale;
    if (steps < 1 || steps > 8 || config.seed < -1 || !std::isfinite(guidance) || guidance < 1 ||
        guidance > 20 || !std::isfinite(config.duration_seconds) ||
        (config.duration_seconds != 0 && config.duration_seconds != 2.56F))
        throw std::invalid_argument(
            "audioldm2 supports 2.56-second audio, 1-8 DDIM steps and guidance in [1,20]");
    if (!config.initial_latents.empty() &&
        (config.initial_latents.size() != 8192 ||
         !std::all_of(config.initial_latents.begin(), config.initial_latents.end(),
                      [](float v) { return std::isfinite(v); })))
        throw std::invalid_argument("audioldm2 requires 8192 finite initial latent values");
    const auto positive = tokenize(prompt), negative = tokenize(config.negative_prompt);
    auto latents = config.initial_latents;
    if (latents.empty()) {
        latents.resize(8192);
        std::mt19937 rng(config.seed >= 0 ? static_cast<std::uint32_t>(config.seed)
                                          : std::random_device{}());
        std::uniform_real_distribution<double> uniform(0, 1);
        for (std::size_t i = 0; i < latents.size(); i += 2) {
            double u = 0;
            while (u <= 0)
                u = uniform(rng);
            const double radius = std::sqrt(-2 * std::log(u)),
                         angle = 6.2831853071795864769 * uniform(rng);
            latents[i] = static_cast<float>(radius * std::cos(angle));
            latents[i + 1] = static_cast<float>(radius * std::sin(angle));
        }
    }
    auto context = condition(positive, negative);
    const std::vector<std::int64_t> shape{1, 8, 64, 16};
    for (const auto& entry : schedules_.at(steps)) {
        std::vector<float> sample = latents;
        sample.insert(sample.end(), latents.begin(), latents.end());
        std::array<float, 2> time{entry[0], entry[0]};
        float alpha = entry[1], previous = entry[2];
        auto prediction = output(
            modules_[4]->forward({{"sample", tensor(sample.data(), {2, 8, 64, 16})},
                                  {"timestep", tensor(time.data(), {2, 1})},
                                  {"time_exponents", tensor(time_exponents_.data(), {1, 64})},
                                  {"language_hidden", tensor(context.language.data(), {2, 8, 768})},
                                  {"text_hidden", tensor(context.text.data(), {2, 64, 1024})},
                                  {"text_mask", tensor(context.mask.data(), {2, 1, 1, 64})}}),
            "noise_prediction", {2, 8, 64, 16});
        latents =
            output(modules_[5]->forward({{"latents", tensor(latents.data(), shape)},
                                         {"unconditional", tensor(prediction.data(), shape)},
                                         {"conditional", tensor(prediction.data() + 8192, shape)},
                                         {"alpha", tensor(&alpha, {1, 1, 1, 1})},
                                         {"previous_alpha", tensor(&previous, {1, 1, 1, 1})},
                                         {"guidance", tensor(&guidance, {1, 1, 1, 1})}}),
                   "next_latents", shape);
    }
    auto mel = output(modules_[6]->forward({{"latents", tensor(latents.data(), shape)}}),
                      "spectrogram", {1, 1, 256, 64});
    auto wave = output(modules_[7]->forward({{"spectrogram", tensor(mel.data(), {1, 1, 256, 64})}}),
                       "waveform", {1, 40992});
    wave.resize(40960);
    AudioResult result;
    result.samples = std::move(wave);
    result.sample_rate = 16000;
    result.num_channels = 1;
    result.num_samples = 40960;
    return result;
}
} // namespace trtmc::audioldm2

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/clvp/runtime/pipeline.h"

#include "families/clvp/runtime/ddim.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace trtmc::clvp {
namespace {
constexpr std::int32_t kSpeechStart = 8192;
constexpr std::int32_t kSpeechStop = 8193;
constexpr std::int64_t kSampleRate = 24000;
constexpr std::int32_t kSilence = 83;

const internal::ConfigField kFields[] = {
    {"seed", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{0}},
     "Deterministic sampling seed in [0, 4294967295]"},
};

class Random {
  public:
    explicit Random(std::uint64_t seed) : state_(seed) {}
    double uniform() {
        state_ += 0x9e3779b97f4a7c15ULL;
        auto value = state_;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        value ^= value >> 31;
        return (static_cast<double>(value >> 12) + 0.5) * 0x1.0p-52;
    }
    std::vector<float> normal(std::size_t count) {
        std::vector<float> values(count);
        for (std::size_t i = 0; i < count; i += 2) {
            const auto radius = std::sqrt(-2 * std::log(uniform()));
            const auto angle = 6.2831853071795864769 * uniform();
            values[i] = static_cast<float>(radius * std::cos(angle));
            if (i + 1 < count)
                values[i + 1] = static_cast<float>(radius * std::sin(angle));
        }
        return values;
    }

  private:
    std::uint64_t state_;
};

Tensor floats(std::vector<float>& values, std::vector<std::int64_t> shape) {
    return {values.data(), std::move(shape), DType::kFloat32};
}
Tensor tokens(std::vector<std::int32_t>& ids) {
    return {ids.data(), {1, static_cast<std::int64_t>(ids.size())}, DType::kInt32};
}
std::vector<float> output(const TensorMap& result, const char* name,
                          const std::vector<std::int64_t>& dimensions) {
    const auto& tensor = result.at(name);
    if (!tensor.data || tensor.dtype != DType::kFloat32 || tensor.shape != dimensions)
        throw std::runtime_error(std::string("CLVP unexpected engine output: ") + name);
    const auto* data = static_cast<const float*>(tensor.data);
    std::vector<float> values(data, data + tensor.numel());
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error(std::string("CLVP nonfinite engine output: ") + name);
    return values;
}

std::int32_t sample(std::vector<float> logits, const std::vector<std::int32_t>& history,
                    Random& random) {
    std::vector<bool> seen(logits.size());
    for (const auto code : history) {
        if (!seen[code]) {
            seen[code] = true;
            logits[code] *= logits[code] < 0 ? 2.0F : 0.5F;
        }
    }
    logits[kSpeechStart] = -std::numeric_limits<float>::infinity();
    if (history.size() < 8)
        logits[kSpeechStop] = -std::numeric_limits<float>::infinity();
    std::vector<std::int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 50, order.end(), [&](auto a, auto b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    std::vector<double> cumulative(50);
    double total = 0;
    for (std::size_t rank = 0; rank < cumulative.size(); ++rank) {
        total += std::exp((static_cast<double>(logits[order[rank]]) - logits[order[0]]) / 0.8);
        cumulative[rank] = total;
    }
    const auto index =
        std::lower_bound(cumulative.begin(), cumulative.end(), random.uniform() * total);
    return order[static_cast<std::size_t>(index - cumulative.begin())];
}

std::vector<std::int32_t> generate(Engines& engines, Assets& assets,
                                   std::vector<std::int32_t>& text, Random& random) {
    std::vector<std::int32_t> history{kSpeechStart};
    for (std::size_t step = 0; step < assets.max_codes; ++step) {
        const auto predicted =
            engines.decoder->forward({{"text", tokens(text)},
                                      {"speech", tokens(history)},
                                      {"voice", floats(assets.voice, {1, 1, 1024})}});
        const auto code = sample(output(predicted, "logits", {1, 8194}), history, random);
        if (code == kSpeechStop) {
            history.erase(history.begin());
            history.resize(assets.max_codes, kSilence);
            std::copy_n(std::array<std::int32_t, 3>{45, 45, 248}.begin(), 3, history.end() - 3);
            return history;
        }
        history.push_back(code);
    }
    return {};
}

std::size_t trim(const std::vector<std::int32_t>& codes) {
    std::size_t silence = 0;
    for (std::size_t position = 0; position < codes.size(); ++position) {
        silence = codes[position] == kSilence ? silence + 1 : 0;
        if (silence == 9)
            return position;
    }
    return codes.size();
}
} // namespace

Pipeline::Pipeline(Engines engines, Assets assets)
    : engines_(std::move(engines)), assets_(std::move(assets)) {}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToSpeech>(*this, kFields)};
}

internal::AudioResult Pipeline::run(const internal::TextToSpeechRequest& request,
                                    internal::ConfigView config) {
    using namespace internal;
    validate_config(kFields, config);
    const auto seed = *config_get<std::int64_t>(config, kFields, "seed");
    if (seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("CLVP sampling seed must be in [0, 4294967295]");
    if (request.language && *request.language != "en")
        throw std::invalid_argument("CLVP supports language=en");
    const auto start = std::chrono::steady_clock::now();
    auto text = assets_.tokenizer.encode(request.text, assets_.max_text);
    text.push_back(0);
    auto decoder_text = text;
    decoder_text.insert(decoder_text.begin(), 255);
    decoder_text.push_back(0);
    std::scoped_lock lock(inference_lock_);
    Random random(static_cast<std::uint64_t>(seed));
    std::vector<std::int32_t> selected;
    float best_score = -std::numeric_limits<float>::infinity();
    for (int candidate = 0; candidate < 2; ++candidate) {
        auto codes = generate(engines_, assets_, decoder_text, random);
        if (codes.empty())
            continue;
        const auto rank =
            engines_.scorer->forward({{"text", tokens(text)}, {"speech", tokens(codes)}});
        const float score = output(rank, "score", {1}).front();
        if (score > best_score) {
            best_score = score;
            selected = std::move(codes);
        }
    }
    if (selected.empty())
        throw std::runtime_error("CLVP speech generation exceeded the acoustic code limit");
    selected.resize(trim(selected));
    const auto frames_of_codes = static_cast<std::int64_t>(selected.size());
    // Original TorToiSe slices the latents beginning at BOS and drops the
    // final input code. These are the states that predicted the chosen codes.
    selected.pop_back();
    selected.insert(selected.begin(), kSpeechStart);
    auto latents =
        output(engines_.decoder->forward({{"text", tokens(decoder_text)},
                                          {"speech", tokens(selected)},
                                          {"voice", floats(assets_.voice, {1, 1, 1024})}}),
               "latents", {1, frames_of_codes, 1024});
    const auto frames = frames_of_codes * 4 * kSampleRate / 22050;
    const std::vector<std::int64_t> mel_shape{1, 100, frames};
    const std::vector<std::int64_t> conditioning_shape{1, 1024, frames};
    auto mel = random.normal(static_cast<std::size_t>(100 * frames));
    const auto conditioning =
        engines_.conditioner->forward({{"latents", floats(latents, {1, frames_of_codes, 1024})},
                                       {"voice", floats(assets_.diffusion_voice, {1, 2048})},
                                       {"mel", floats(mel, mel_shape)}});
    auto aligned = output(conditioning, "aligned", conditioning_shape);
    auto unconditioned = output(conditioning, "unconditional", conditioning_shape);
    for (std::size_t index = 0; index < assets_.schedule.size(); ++index) {
        const auto& entry = assets_.schedule[index];
        auto step = entry.step;
        auto predict = [&](std::vector<float>& condition) {
            return output(
                engines_.denoiser->forward({{"mel", floats(mel, mel_shape)},
                                            {"step", {&step, {1}, DType::kInt32}},
                                            {"aligned", floats(condition, conditioning_shape)}}),
                "epsilon", mel_shape);
        };
        const auto conditioned = predict(aligned);
        const auto unconditional = predict(unconditioned);
        const DdimUpdate update(entry.alpha, entry.previous_alpha, index, assets_.schedule.size());
        for (std::size_t i = 0; i < mel.size(); ++i)
            mel[i] = update(mel[i], conditioned[i], unconditional[i]);
    }
    constexpr double kMelMinimum = -11.512925148010254;
    constexpr double kMelMaximum = 2.3143386840820312;
    for (auto& value : mel)
        value = static_cast<float>((value + 1.0) * (kMelMaximum - kMelMinimum) / 2.0 + kMelMinimum);
    auto vocoder_noise = random.normal(static_cast<std::size_t>(64 * (frames + 10)));
    auto audio = engines_.vocoder->forward(
        {{"mel", floats(mel, mel_shape)}, {"noise", floats(vocoder_noise, {1, 64, frames + 10})}});
    internal::AudioResult result;
    result.samples = output(audio, "pcm", {1, 1, frames * 256});
    result.sample_rate = kSampleRate;
    result.channels = 1;
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace trtmc::clvp

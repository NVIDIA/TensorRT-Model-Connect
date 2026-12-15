/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Host-only checks of the Audio Flamingo 3 audio front end, prompt rendering and WAV reader.
//
// The log-mel reference values come from Transformers 5.2.0 (AudioFlamingo3Processor with the
// checkpoint's WhisperFeatureExtractor, torch path) on the deterministic signal of `signal()`,
// 520,000 samples: one full window and one of 40,000 samples. The processor reported 3000 and 250
// valid frames and 812 audio placeholders. The rendered prompts are the processor's
// apply_chat_template output for the same messages.

#include "families/audioflamingo3/runtime/audio_frontend.h"
#include "families/audioflamingo3/runtime/prompt.h"
#include "families/audioflamingo3/runtime/wav.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace af3 = trtmc::audioflamingo3;

namespace {

int failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

constexpr double kPi = 3.14159265358979323846;

std::vector<float> signal(int n) {
    std::vector<float> samples(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double t = i / 16000.0;
        samples[static_cast<std::size_t>(i)] = static_cast<float>(
            0.25 * std::sin(2 * kPi * 220.0 * t) + 0.15 * std::sin(2 * kPi * 523.25 * t + 0.3) +
            0.1 * std::sin(2 * kPi * (300.0 + 400.0 * t) * t) +
            0.05 * std::sin(2 * kPi * 3001.0 * t + 1.1));
    }
    return samples;
}

// transformers.audio_utils.mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney",
// mel_scale="slaney"), [frequency bin, mel], the bank the builder ships in mel_filters.bin.
std::vector<float> slaney_filters() {
    const int bins = 201, mels = 128;
    const auto to_mel = [](double hz) {
        return hz >= 1000.0 ? 15.0 + std::log(hz / 1000.0) * (27.0 / std::log(6.4))
                            : 3.0 * hz / 200.0;
    };
    const auto to_hz = [](double mel) {
        return mel >= 15.0 ? 1000.0 * std::exp(std::log(6.4) / 27.0 * (mel - 15.0))
                           : 200.0 * mel / 3.0;
    };
    std::vector<double> edges(mels + 2);
    const double low = to_mel(0.0), high = to_mel(8000.0);
    for (int i = 0; i < mels + 2; ++i)
        edges[static_cast<std::size_t>(i)] = to_hz(low + (high - low) * i / (mels + 1));
    std::vector<float> filters(static_cast<std::size_t>(bins * mels));
    for (int f = 0; f < bins; ++f) {
        const double hz = 8000.0 * f / (bins - 1);
        for (int m = 0; m < mels; ++m) {
            const auto e = [&](int i) { return edges[static_cast<std::size_t>(m + i)]; };
            const double down = (hz - e(0)) / (e(1) - e(0));
            const double up = (e(2) - hz) / (e(2) - e(1));
            const double weight = std::max(0.0, std::min(down, up)) * 2.0 / (e(2) - e(0));
            filters[static_cast<std::size_t>(f * mels + m)] = static_cast<float>(weight);
        }
    }
    return filters;
}

struct Point {
    int mel;
    int frame;
    float value;
};

const std::vector<Point> kWindow0{
    {0, 0, 1.00692642F},      {0, 1, 0.468553662F},     {0, 3, -0.00433957577F},
    {0, 249, 0.0583505034F},  {0, 250, -0.0795783997F}, {0, 2999, 0.318929851F},
    {17, 0, 0.700589955F},    {17, 1, 0.420853078F},    {17, 3, 0.209755599F},
    {17, 249, 0.0703062415F}, {17, 250, 0.0873607397F}, {17, 2999, 0.324195027F},
    {63, 0, 0.315589845F},    {63, 1, -0.191264868F},   {63, 3, -0.63438797F},
    {63, 249, -0.63438797F},  {63, 250, -0.63438797F},  {63, 2999, -0.275714636F},
    {127, 0, -0.0660099983F}, {127, 1, -0.576085687F},  {127, 3, -0.63438797F},
    {127, 249, -0.63438797F}, {127, 250, -0.63438797F}, {127, 2999, 0.890041411F}};
const std::vector<Point> kWindow1{
    {0, 0, 0.860337496F},      {0, 1, 0.305726886F},      {0, 3, -0.00846982002F},
    {0, 249, 0.221993625F},    {0, 250, 0.728867471F},    {0, 2999, -0.712040424F},
    {17, 0, 0.954116285F},     {17, 1, 0.305267632F},     {17, 3, 0.152522683F},
    {17, 249, 0.296978056F},   {17, 250, 0.779017806F},   {17, 2999, -0.712040424F},
    {63, 0, 0.0891136527F},    {63, 1, -0.418585181F},    {63, 3, -0.712040424F},
    {63, 249, -0.203942657F},  {63, 250, 0.290642321F},   {63, 2999, -0.712040424F},
    {127, 0, 0.887472332F},    {127, 1, 0.867235959F},    {127, 3, 0.838305235F},
    {127, 249, -0.712040424F}, {127, 250, -0.233978629F}, {127, 2999, -0.712040424F}};

void test_windows_and_counts() {
    af3::AudioFrontendConfig config;
    config.mel_filters.assign(201 * 128, 0.0F);
    // Placeholder counts reported by the processor for these sample counts.
    const std::vector<std::pair<std::size_t, int64_t>> cases{
        {1, 0},        {160, 0},         {161, 0},         {321, 1},      {481, 1},
        {16000, 25},   {479999, 750},    {480000, 750},    {480001, 750}, {480481, 751},
        {520000, 812}, {9600000, 15000}, {10080005, 15000}};
    for (const auto& [samples, expected] : cases) {
        int64_t rows = 0;
        const auto windows = af3::split_windows(samples, config);
        for (const auto& window : windows)
            rows += af3::audio_rows(af3::valid_frames(window.length, config));
        check(rows == expected, "audio placeholder count for " + std::to_string(samples) +
                                    " samples: got " + std::to_string(rows) + ", expected " +
                                    std::to_string(expected));
    }
    const auto windows = af3::split_windows(10080005, config);
    check(windows.size() == 20 && windows.back().offset == 19 * 480000U &&
              windows.back().length == 480000,
          "audio past 600 s is dropped");
    check(af3::valid_frames(40000, config) == 250 && af3::valid_frames(40001, config) == 251,
          "valid frames are ceil(samples / hop)");
}

void test_fft() {
    // A real 400-point frame against a direct DFT in long double.
    std::vector<double> frame(400);
    for (std::size_t i = 0; i < frame.size(); ++i)
        frame[i] = std::sin(0.37 * static_cast<double>(i * i % 97)) -
                   0.25 * std::cos(0.011 * static_cast<double>(i));
    const auto power = af3::detail::rfft_power(frame);
    double worst = 0.0;
    for (std::size_t k = 0; k < power.size(); ++k) {
        check(std::isfinite(power[k]), "FFT power is finite");
        std::complex<long double> sum = 0;
        for (std::size_t n = 0; n < frame.size(); ++n)
            sum += static_cast<long double>(frame[n]) *
                   std::polar(1.0L, -2.0L * static_cast<long double>(kPi) *
                                        static_cast<long double>(k * n % 400) / 400.0L);
        const double exact = static_cast<double>(std::norm(sum));
        worst = std::max(worst, std::abs(power[k] - exact) / std::max(1.0, exact));
    }
    check(power.size() == 201 && worst < 1e-10, "mixed-radix FFT matches the direct DFT");
}

void test_log_mel() {
    af3::AudioFrontendConfig config;
    config.mel_filters = slaney_filters();
    const auto samples = signal(520000);
    const auto windows = af3::split_windows(samples.size(), config);
    check(windows.size() == 2 && windows[1].length == 40000, "two windows, the second partial");
    if (windows.size() != 2)
        return;
    const double sums[2] = {-104083.31035411358, -261079.17408782244};
    const std::vector<Point>* points[2] = {&kWindow0, &kWindow1};
    for (std::size_t w = 0; w < 2; ++w) {
        const auto features =
            af3::log_mel(samples.data() + windows[w].offset, windows[w].length, config);
        check(features.size() == 128U * 3000U, "feature shape");
        double sum = 0.0;
        for (const float value : features)
            sum += value;
        // The reference transforms in float32; the native front end in double.
        check(std::abs(sum - sums[w]) < 0.5,
              "window " + std::to_string(w) + " feature sum " + std::to_string(sum));
        for (const auto& point : *points[w]) {
            const float value = features[static_cast<std::size_t>(point.mel) * 3000U + point.frame];
            check(std::abs(value - point.value) < 1e-4F,
                  "window " + std::to_string(w) + " mel " + std::to_string(point.mel) + " frame " +
                      std::to_string(point.frame) + ": " + std::to_string(value));
        }
    }
}

void test_prompts() {
    const af3::PromptTokens tokens;
    const std::string system = "You are a helpful assistant.";
    auto prompt =
        af3::render_chat({{af3::PromptRole::User, true, "Describe this."}}, system, tokens);
    check(prompt.audio &&
              prompt.before + tokens.audio + prompt.after ==
                  "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                  "<sound>Describe this.<|im_end|>\n<|im_start|>assistant\n",
          "single-turn prompt");
    prompt = af3::render_chat({{af3::PromptRole::System, false, "Be brief."},
                               {af3::PromptRole::User, true, "Key?"},
                               {af3::PromptRole::Assistant, false, "C major."},
                               {af3::PromptRole::User, false, "Tempo?"}},
                              system, tokens);
    check(prompt.before + tokens.audio + prompt.after ==
              "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n<sound>Key?<|im_end|>\n"
              "<|im_start|>assistant\nC major.<|im_end|>\n<|im_start|>user\nTempo?<|im_end|>\n"
              "<|im_start|>assistant\n",
          "system and multi-turn prompt");
    bool refused = false;
    try {
        af3::render_chat({{af3::PromptRole::User, true, "a"}, {af3::PromptRole::User, true, "b"}},
                         system, tokens);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a second audio clip is refused");
    refused = false;
    try {
        const std::string joined = std::string("<sou") + "nd>";
        af3::render_chat(
            {{af3::PromptRole::System, false, joined}, {af3::PromptRole::User, true, "Key?"}},
            system, tokens);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "the joined text may not introduce another audio placeholder");
    check(af3::replace_invalid_utf8("ok \xe2\x82") == "ok \xef\xbf\xbd",
          "a cut-off character becomes U+FFFD");
}

std::vector<char> wav_bytes(uint16_t format, uint16_t channels, uint32_t rate, uint16_t bits,
                            const std::vector<char>& data, bool extensible) {
    std::vector<char> out;
    const auto put = [&](uint32_t value, int bytes) {
        for (int i = 0; i < bytes; ++i)
            out.push_back(static_cast<char>((value >> (8 * i)) & 0xffU));
    };
    const auto text = [&](const char* tag) { out.insert(out.end(), tag, tag + 4); };
    text("RIFF");
    put(static_cast<uint32_t>(36 + (extensible ? 24 : 0) + data.size()), 4);
    text("WAVE");
    text("fmt ");
    put(extensible ? 40 : 16, 4);
    put(extensible ? 0xfffe : format, 2);
    put(channels, 2);
    put(rate, 4);
    put(rate * channels * bits / 8, 4);
    put(channels * bits / 8, 2);
    put(bits, 2);
    if (extensible) {
        put(22, 2);
        put(bits, 2);
        put(0, 4);
        put(format, 2);
        for (const auto byte : {0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71})
            out.push_back(static_cast<char>(byte));
    }
    text("data");
    put(static_cast<uint32_t>(data.size()), 4);
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

void test_wav() {
    std::vector<char> pcm16{0, 0x40, 0, static_cast<char>(0x80)}; // 0.5, -1.0
    auto audio = af3::parse_wav(wav_bytes(1, 1, 16000, 16, pcm16, false));
    check(audio.sample_rate == 16000 && audio.channels == 1 && audio.samples.size() == 2 &&
              audio.samples[0] == 0.5F && audio.samples[1] == -1.0F,
          "PCM16 WAV");
    const float values[2] = {0.25F, -0.75F};
    std::vector<char> ieee(sizeof(values));
    std::memcpy(ieee.data(), values, sizeof(values));
    audio = af3::parse_wav(wav_bytes(3, 2, 48000, 32, ieee, true));
    check(audio.sample_rate == 48000 && audio.channels == 2 &&
              audio.samples == std::vector<float>{0.25F, -0.75F},
          "extensible float WAV keeps its rate and channels");
    bool refused = false;
    try {
        af3::parse_wav(wav_bytes(1, 1, 16000, 8, {0, 0}, false));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "8-bit PCM is refused");
    auto bad_length = wav_bytes(1, 1, 16000, 16, pcm16, false);
    bad_length[4] -= 2;
    refused = false;
    try {
        af3::parse_wav(bad_length);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "data must fit in the declared RIFF container");
    auto corrupted_subtype = wav_bytes(3, 2, 48000, 32, ieee, true);
    corrupted_subtype[59] = 0;
    refused = false;
    try {
        af3::parse_wav(corrupted_subtype);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "the WAV subtype must match the full GUID");
}

} // namespace

int main() {
    try {
        test_windows_and_counts();
        test_fft();
        test_log_mel();
        test_prompts();
        test_wav();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "audioflamingo3 host checks passed\n";
    return 0;
}

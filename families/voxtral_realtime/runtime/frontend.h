/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::voxtral_realtime {

// Complex DFT of a fixed length whose prime factors are 2, 3 and 5.
class Fft {
  public:
    explicit Fft(std::int32_t length);
    // out[k] = sum_j in[j] * exp(-2 pi i j k / length) for k in [0, length).
    void forward(const std::complex<double>* input, std::complex<double>* output);
    std::int32_t length() const noexcept { return length_; }

  private:
    void transform(const std::complex<double>* input, std::size_t stride, std::size_t size,
                   std::complex<double>* output);
    std::int32_t length_;
    std::vector<std::complex<double>> twiddles_;
    std::vector<std::complex<double>> scratch_;
};

// Interleaved PCM to one channel by averaging the channels of every frame.
std::vector<float> downmix(const float* samples, std::size_t count, std::uint32_t channels);

// Centered STFT over checkpoint-padded PCM. The output has fixed model capacity.
std::vector<float> log_mel_features(const std::vector<float>& pcm,
                                    const std::vector<float>& filters, int32_t n_fft, int32_t hop,
                                    int32_t mels, float floor, int32_t capacity_frames);

} // namespace trtmc::voxtral_realtime

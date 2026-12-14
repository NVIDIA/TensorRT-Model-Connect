/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/task.h"

#include <cstdint>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace trtmc::cli::io {

struct LoadedImage {
    std::vector<float> pixels;
    std::int32_t height{0};
    std::int32_t width{0};

    bool empty() const { return pixels.empty(); }
};

struct LoadedAudio {
    std::vector<float> samples; // Interleaved, without implicit downmixing.
    std::int32_t sample_rate{0};
    std::int32_t channels{0};
};

// Audio input remains mono: multichannel files are averaged across channels.
AudioResult read_wav(const std::string& path);
// Preserve AudioResult's interleaved channels in a float32 WAV file.
void write_wav(const AudioResult& audio, const std::string& path);
// The caller owns, flushes and closes an existing output stream.
void write_wav(const AudioResult& audio, std::ostream& output);
LoadedAudio
read_wav_interleaved(const std::string& path,
                     std::uint64_t max_riff_bytes = std::numeric_limits<std::uint64_t>::max(),
                     std::size_t max_samples = 0);
void write_wav_interleaved(Span<const float> samples, std::int32_t sample_rate,
                           std::int32_t channels, const std::string& path);
void write_wav_interleaved(Span<const float> samples, std::int32_t sample_rate,
                           std::int32_t channels, std::ostream& output);

LoadedImage read_image(const std::string& path, int expected_height = 0, int expected_width = 0,
                       std::size_t max_pixels = 0, std::size_t max_decode_bytes = 0);
void save_png(const std::string& path, const std::vector<float>& pixels, int width, int height,
              int channels = 3);
void save_png(const std::string& path, Span<const float> pixels, int width, int height,
              int channels = 3);
void save_png(const ImageResult& image, const std::string& path);

} // namespace trtmc::cli::io

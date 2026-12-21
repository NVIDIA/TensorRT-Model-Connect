/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::lasr {

// Bundle runtime.json geometry and accepted mono clip sample limits.
struct Geometry {
    bool bf16{false};
    std::int32_t sample_rate{0};
    std::int32_t win_length{0};
    std::int32_t hop_length{0};
    std::int32_t subsampling_conv_kernel_size{0};
    std::int32_t subsampling_conv_stride{0};
    std::int64_t min_samples{0};
    std::int64_t max_samples{0};
    std::int32_t vocab_size{0};

    static Geometry from_json(std::string_view json);
    // Unfolded STFT frame count for `samples` mono PCM values (no center padding).
    std::int64_t mel_frames(std::int64_t samples) const;
    // CTC output frame count after the two Conv1d subsampling layers.
    std::int64_t output_frames(std::int64_t samples) const;
};

// Average interleaved channels to mono in double precision; mono input is copied.
std::vector<float> mix_mono(const float* samples, std::uint64_t values, std::uint32_t channels);

// Greedy CTC collapse: one id per consecutive run of equal frame ids, then drop blank_id.
std::vector<std::int32_t> collapse(const std::int32_t* frame_ids, std::int64_t frames,
                                   std::int32_t blank_id);

// True iff `bytes` is well-formed UTF-8 (no overlong encodings, surrogates or > U+10FFFF).
bool valid_utf8(std::string_view bytes);

// Bundle vocabulary.json: per CTC id, skipped (special token) or Metaspace-replaced text piece.
class Vocabulary {
  public:
    static Vocabulary from_json(std::string_view json, std::int32_t vocab_size);

    std::int32_t blank_id() const noexcept { return blank_id_; }
    std::size_t size() const noexcept { return kinds_.size(); }
    // Decode collapsed CTC ids with special tokens skipped and one leading space stripped.
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    enum class Kind : std::uint8_t { kSkip, kText };
    std::vector<Kind> kinds_;
    std::vector<std::string> text_;
    std::int32_t blank_id_{0};
};

} // namespace trtmc::lasr

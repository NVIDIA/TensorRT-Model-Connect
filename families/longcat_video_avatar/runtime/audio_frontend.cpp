/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/audio_frontend.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::longcat_video_avatar {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool is_power_of_two(std::int32_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

void fft_radix2_inplace(std::vector<std::complex<double>>& values, bool inverse) {
    const std::size_t size = values.size();
    for (std::size_t i = 1, j = 0; i < size; ++i) {
        std::size_t bit = size >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }

    constexpr double kPi2 = 2.0 * kPi;
    for (std::size_t length = 2; length <= size; length <<= 1) {
        const double angle = (inverse ? kPi2 : -kPi2) / static_cast<double>(length);
        const std::complex<double> step(std::cos(angle), std::sin(angle));
        const std::size_t half = length / 2;
        for (std::size_t offset = 0; offset < size; offset += length) {
            std::complex<double> twiddle(1.0, 0.0);
            for (std::size_t i = 0; i < half; ++i) {
                const auto even = values[offset + i];
                const auto odd = values[offset + i + half] * twiddle;
                values[offset + i] = even + odd;
                values[offset + i + half] = even - odd;
                twiddle *= step;
            }
        }
    }

    if (inverse) {
        const double scale = 1.0 / static_cast<double>(size);
        for (auto& v : values) {
            v *= scale;
        }
    }
}

class RfftPowerPlan {
  public:
    explicit RfftPowerPlan(std::int32_t n) : n_(n) {
        if (n_ <= 0 || is_power_of_two(n_)) {
            return;
        }
        fft_size_ = 1;
        while (fft_size_ < static_cast<std::size_t>(2 * n_ - 1)) {
            fft_size_ <<= 1;
        }
        chirp_.resize(static_cast<std::size_t>(n_));
        kernel_fft_.assign(fft_size_, {0.0, 0.0});
        for (std::int32_t i = 0; i < n_; ++i) {
            const double idx = static_cast<double>(i);
            const double angle = kPi * idx * idx / static_cast<double>(n_);
            chirp_[static_cast<std::size_t>(i)] = {std::cos(angle), -std::sin(angle)};
            const std::complex<double> kernel(std::cos(angle), std::sin(angle));
            kernel_fft_[static_cast<std::size_t>(i)] = kernel;
            if (i != 0) {
                kernel_fft_[fft_size_ - static_cast<std::size_t>(i)] = kernel;
            }
        }
        fft_radix2_inplace(kernel_fft_, false);
    }

    void execute(const float* input, std::int32_t n_out, double* power_out) {
        const std::int32_t bins = std::min(n_out, n_ / 2 + 1);
        if (n_ <= 0) {
            std::fill(power_out, power_out + n_out, 0.0);
            return;
        }
        if (is_power_of_two(n_)) {
            workspace_.resize(static_cast<std::size_t>(n_));
            for (std::int32_t i = 0; i < n_; ++i) {
                workspace_[static_cast<std::size_t>(i)] = {static_cast<double>(input[i]), 0.0};
            }
            fft_radix2_inplace(workspace_, false);
            for (std::int32_t k = 0; k < bins; ++k) {
                power_out[k] = std::norm(workspace_[static_cast<std::size_t>(k)]);
            }
            std::fill(power_out + bins, power_out + n_out, 0.0);
            return;
        }

        workspace_.assign(fft_size_, {0.0, 0.0});
        for (std::int32_t i = 0; i < n_; ++i) {
            workspace_[static_cast<std::size_t>(i)] =
                static_cast<double>(input[i]) * chirp_[static_cast<std::size_t>(i)];
        }
        fft_radix2_inplace(workspace_, false);
        for (std::size_t i = 0; i < fft_size_; ++i) {
            workspace_[i] *= kernel_fft_[i];
        }
        fft_radix2_inplace(workspace_, true);
        for (std::int32_t k = 0; k < bins; ++k) {
            const auto val =
                workspace_[static_cast<std::size_t>(k)] * chirp_[static_cast<std::size_t>(k)];
            power_out[k] = std::norm(val);
        }
        std::fill(power_out + bins, power_out + n_out, 0.0);
    }

  private:
    std::int32_t n_{0};
    std::size_t fft_size_{0};
    std::vector<std::complex<double>> chirp_;
    std::vector<std::complex<double>> kernel_fft_;
    std::vector<std::complex<double>> workspace_;
};

} // namespace

std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return 0x7FC0U;
    }
    const std::uint32_t rounding_bias = ((bits >> 16) & 1U) + 0x7FFFU;
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float out = 0.0F;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

std::uint16_t f32_to_f16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127;
    std::uint32_t mant = bits & 0x007FFFFFU;

    if (exp == 128) {
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (exp < -14) {
        if (exp < -25) {
            return static_cast<std::uint16_t>(sign);
        }
        mant |= 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        const std::uint32_t half = 1U << (shift - 1U);
        const std::uint32_t rounded = (mant + half + ((mant >> shift) & 1U) - 1U) >> shift;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15) << 10;
    const std::uint32_t round_bit = 0x00001000U;
    const std::uint32_t h_mant = (mant + round_bit - 1U + ((mant >> 13) & 1U)) >> 13;
    return static_cast<std::uint16_t>(sign | (h_exp + h_mant));
}

std::vector<float> prepare_speech_pcm(const float* samples, std::size_t num_samples,
                                      std::int32_t sample_rate, std::int32_t channels,
                                      const RuntimeConfig& cfg) {
    if (samples == nullptr || num_samples == 0U) {
        throw std::invalid_argument("Input audio samples must be non-empty");
    }
    if (sample_rate <= 0 || sample_rate > 384000) {
        throw std::invalid_argument("Input audio sample_rate must lie in [1, 384000]");
    }
    if (channels <= 0 || channels > 64) {
        throw std::invalid_argument("Input audio channels must lie in [1, 64]");
    }
    const std::size_t ch = static_cast<std::size_t>(channels);
    if ((num_samples % ch) != 0U) {
        throw std::invalid_argument("Input audio sample count must be divisible by channels");
    }

    const std::size_t total_frames = num_samples / ch;
    if (total_frames == 0U) {
        throw std::invalid_argument("Input audio contains zero frames");
    }

    // Compute the bounded target window BEFORE allocating, downmixing, or resampling.
    const std::int32_t target_sr = cfg.whisper_sampling_rate;
    const double audio_process_duration =
        static_cast<double>(cfg.num_frames) / static_cast<double>(cfg.fps) + 1.0;
    const std::size_t max_samples = static_cast<std::size_t>(
        std::floor(audio_process_duration * static_cast<double>(target_sr)));
    if (max_samples == 0U) {
        throw std::invalid_argument("Computed target audio window is empty");
    }

    const double ratio = static_cast<double>(target_sr) / static_cast<double>(sample_rate);
    const double full_out_est = static_cast<double>(total_frames) * ratio;
    const std::size_t out_len =
        (full_out_est >= static_cast<double>(max_samples))
            ? max_samples
            : std::max<std::size_t>(1U, static_cast<std::size_t>(std::llround(full_out_est)));

    // Downmix only the exact source frames touched by each output sample in FP64 so large finite
    // multichannel PCM cannot overflow the intermediate channel sum before dividing.
    const double inv_ch = 1.0 / static_cast<double>(channels);
    auto read_mono_frame = [samples, ch, inv_ch](std::size_t frame_idx) -> float {
        const float* base = samples + frame_idx * ch;
        double acc = 0.0;
        for (std::size_t c = 0; c < ch; ++c) {
            const float s = base[c];
            if (!std::isfinite(s)) {
                throw std::invalid_argument("Input audio contains NaN or Inf sample");
            }
            acc += static_cast<double>(s);
        }
        const float mono = static_cast<float>((ch == 1U) ? acc : (acc * inv_ch));
        if (!std::isfinite(mono)) {
            throw std::invalid_argument("Downmixed audio sample is non-finite");
        }
        return mono;
    };

    std::vector<float> resampled(out_len, 0.0F);
    if (sample_rate == target_sr) {
        const std::size_t copy_frames = std::min(total_frames, out_len);
        for (std::size_t i = 0; i < copy_frames; ++i) {
            resampled[i] = read_mono_frame(i);
        }
        resampled.resize(copy_frames);
    } else {
        const std::size_t last_idx = std::min(
            static_cast<std::size_t>(std::floor(static_cast<double>(out_len - 1U) / ratio)) + 1U,
            total_frames - 1U);
        if (sample_rate > target_sr) {
            // Anti-aliased Hann-windowed sinc low-pass resampler for downsampling so energy above
            // the target Nyquist (target_sr / 2) is attenuated instead of aliasing into Whisper.
            const double inv_ratio = 1.0 / ratio;
            constexpr int kZeroCrossings = 8;
            const double half_width = static_cast<double>(kZeroCrossings) * inv_ratio;
            const std::size_t max_tap = static_cast<std::size_t>(std::ceil(half_width));
            const std::size_t needed_end = std::min(total_frames - 1U, last_idx + max_tap);
            std::vector<float> mono_src(needed_end + 1U);
            for (std::size_t f = 0; f <= needed_end; ++f) {
                mono_src[f] = read_mono_frame(f);
            }
            for (std::size_t i = 0; i < out_len; ++i) {
                const double center = static_cast<double>(i) * inv_ratio;
                const std::int64_t lo = std::max<std::int64_t>(
                    0, static_cast<std::int64_t>(std::ceil(center - half_width)));
                const std::int64_t hi = std::min<std::int64_t>(
                    static_cast<std::int64_t>(needed_end),
                    static_cast<std::int64_t>(std::floor(center + half_width)));
                double acc = 0.0;
                double wsum = 0.0;
                for (std::int64_t n = lo; n <= hi; ++n) {
                    const double d = static_cast<double>(n) - center;
                    const double x = d * ratio;
                    const double sinc =
                        (std::abs(x) < 1.0e-12) ? 1.0 : std::sin(kPi * x) / (kPi * x);
                    const double win = 0.5 * (1.0 + std::cos(kPi * d / half_width));
                    const double w = sinc * win;
                    acc += w * static_cast<double>(mono_src[static_cast<std::size_t>(n)]);
                    wsum += w;
                }
                const float out_v = (wsum > 0.0) ? static_cast<float>(acc / wsum) : mono_src[0];
                if (!std::isfinite(out_v)) {
                    throw std::invalid_argument("Resampled audio sample is non-finite");
                }
                resampled[i] = out_v;
            }
        } else {
            const std::size_t raw_span = (last_idx + 1U) * ch;
            for (std::size_t k = 0; k < raw_span; ++k) {
                if (!std::isfinite(samples[k])) {
                    throw std::invalid_argument("Input audio contains NaN or Inf sample");
                }
            }
            for (std::size_t i = 0; i < out_len; ++i) {
                const double src = static_cast<double>(i) / ratio;
                const std::size_t idx0 =
                    std::min(static_cast<std::size_t>(std::floor(src)), total_frames - 1U);
                const std::size_t idx1 = std::min(idx0 + 1U, total_frames - 1U);
                const double frac = src - static_cast<double>(idx0);
                const float v0 = read_mono_frame(idx0);
                const float v1 = (idx1 == idx0) ? v0 : read_mono_frame(idx1);
                resampled[i] = static_cast<float>((1.0 - frac) * v0 + frac * v1);
            }
        }
    }

    const double src_dur = static_cast<double>(resampled.size()) / static_cast<double>(target_sr);
    const std::int64_t added = static_cast<std::int64_t>(
        std::ceil((audio_process_duration - src_dur) * static_cast<double>(target_sr)));
    if (added > 0) {
        resampled.resize(resampled.size() + static_cast<std::size_t>(added), 0.0F);
    }
    return resampled;
}

std::vector<float> extract_whisper_log_mel(const float* samples, std::int32_t n_samples,
                                           const float* mel_filters, std::int32_t n_freq_bins,
                                           std::int32_t n_mel_bins, std::int32_t n_fft,
                                           std::int32_t hop_length, std::int32_t chunk_length_s,
                                           std::int32_t sample_rate) {
    if (n_freq_bins != n_fft / 2 + 1) {
        throw std::invalid_argument("Invalid mel filterbank n_freq_bins for n_fft");
    }
    const std::int32_t audio_len = chunk_length_s * sample_rate;
    std::vector<float> audio_padded(static_cast<std::size_t>(audio_len), 0.0F);
    const std::int32_t copy_len = std::min(std::max<std::int32_t>(0, n_samples), audio_len);
    if (copy_len > 0 && samples != nullptr) {
        std::memcpy(audio_padded.data(), samples,
                    static_cast<std::size_t>(copy_len) * sizeof(float));
    }

    const std::int32_t pad = n_fft / 2;
    std::vector<float> padded(static_cast<std::size_t>(audio_len + 2 * pad), 0.0F);
    std::memcpy(padded.data() + pad, audio_padded.data(),
                static_cast<std::size_t>(audio_len) * sizeof(float));
    for (std::int32_t i = 0; i < pad; ++i) {
        padded[static_cast<std::size_t>(i)] = audio_padded[static_cast<std::size_t>(pad - i)];
        padded[static_cast<std::size_t>(pad + audio_len + i)] =
            audio_padded[static_cast<std::size_t>(audio_len - 2 - i)];
    }

    std::vector<float> window(static_cast<std::size_t>(n_fft));
    for (std::int32_t i = 0; i < n_fft; ++i) {
        window[static_cast<std::size_t>(i)] = static_cast<float>(
            0.5 *
            (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_fft))));
    }

    const std::int32_t n_frames_raw =
        1 + (static_cast<std::int32_t>(padded.size()) - n_fft) / hop_length;
    const std::int32_t n_frames =
        n_frames_raw - 1; // Drop last STFT frame like HF WhisperFeatureExtractor

    RfftPowerPlan fft_plan(n_fft);
    std::vector<float> frame_buf(static_cast<std::size_t>(n_fft));
    std::vector<double> power_buf(static_cast<std::size_t>(n_freq_bins));
    std::vector<float> mel(
        static_cast<std::size_t>(n_mel_bins) * static_cast<std::size_t>(n_frames), 0.0F);

    float max_log = -std::numeric_limits<float>::infinity();
    for (std::int32_t f = 0; f < n_frames; ++f) {
        const std::size_t offset =
            static_cast<std::size_t>(f) * static_cast<std::size_t>(hop_length);
        for (std::int32_t i = 0; i < n_fft; ++i) {
            frame_buf[static_cast<std::size_t>(i)] =
                padded[offset + static_cast<std::size_t>(i)] * window[static_cast<std::size_t>(i)];
        }
        fft_plan.execute(frame_buf.data(), n_freq_bins, power_buf.data());
        for (std::int32_t m = 0; m < n_mel_bins; ++m) {
            double acc = 0.0;
            for (std::int32_t k = 0; k < n_freq_bins; ++k) {
                const double p = power_buf[static_cast<std::size_t>(k)];
                const double w = static_cast<double>(
                    mel_filters[static_cast<std::size_t>(k) * static_cast<std::size_t>(n_mel_bins) +
                                static_cast<std::size_t>(m)]);
                if (!std::isfinite(p) || !std::isfinite(w)) {
                    throw std::invalid_argument(
                        "Non-finite FFT power or mel filter weight during Whisper mel extraction");
                }
                acc += p * w;
            }
            if (!std::isfinite(acc)) {
                throw std::invalid_argument("Whisper mel energy overflowed FP64");
            }
            const float log_v = static_cast<float>(std::log10(std::max(acc, 1e-10)));
            mel[static_cast<std::size_t>(m) * static_cast<std::size_t>(n_frames) +
                static_cast<std::size_t>(f)] = log_v;
            if (log_v > max_log) {
                max_log = log_v;
            }
        }
    }

    const float floor_v = max_log - 8.0F;
    for (float& v : mel) {
        v = (std::max(v, floor_v) + 4.0F) * 0.25F;
        if (!std::isfinite(v)) {
            throw std::invalid_argument("Whisper log-mel feature contains non-finite value");
        }
    }
    return mel;
}

std::vector<float> interpolate_audio_features(const float* features, std::int32_t in_len,
                                              std::int32_t out_len, std::int32_t blocks,
                                              std::int32_t d_model) {
    if (in_len <= 0 || out_len <= 0 || blocks <= 0 || d_model <= 0) {
        throw std::invalid_argument("Invalid dimensions for interpolate_audio_features");
    }
    const std::size_t stride = static_cast<std::size_t>(blocks) * static_cast<std::size_t>(d_model);
    std::vector<float> out(static_cast<std::size_t>(out_len) * stride, 0.0F);
    for (std::int32_t j = 0; j < out_len; ++j) {
        const double src = (out_len > 1 && in_len > 1)
                               ? (static_cast<double>(j) * static_cast<double>(in_len - 1) /
                                  static_cast<double>(out_len - 1))
                               : 0.0;
        const std::int32_t i0 = std::min(static_cast<std::int32_t>(std::floor(src)), in_len - 1);
        const std::int32_t i1 = std::min(i0 + 1, in_len - 1);
        const float w1 = static_cast<float>(src - static_cast<double>(i0));
        const float w0 = 1.0F - w1;
        const float* p0 = features + static_cast<std::size_t>(i0) * stride;
        const float* p1 = features + static_cast<std::size_t>(i1) * stride;
        float* dst = out.data() + static_cast<std::size_t>(j) * stride;
        for (std::size_t k = 0; k < stride; ++k) {
            dst[k] = w0 * p0[k] + w1 * p1[k];
        }
    }
    return out;
}

WindowedAudioInputs build_windowed_audio_inputs(const float* full_audio_emb,
                                                std::int32_t total_video_frames,
                                                const RuntimeConfig& cfg) {
    if (full_audio_emb == nullptr || total_video_frames <= 0) {
        throw std::invalid_argument("Invalid full_audio_emb for windowing");
    }
    const std::int32_t w = cfg.audio_window;
    const std::int32_t half_w = w / 2;
    const std::int32_t vae_scale = cfg.vae_scale_temporal;
    if (w <= 0 || (w % 2) != 1) {
        throw std::invalid_argument("audio_window must be a positive odd integer");
    }
    if (vae_scale < 2) {
        throw std::invalid_argument("vae_scale_temporal must be >= 2 for audio windowing");
    }
    if (cfg.num_latent_frames < 2) {
        throw std::invalid_argument("num_latent_frames must be >= 2 for audio windowing");
    }
    const std::int32_t n_noise = cfg.num_latent_frames - 1;
    const std::int32_t seq_vf = w - 1 + vae_scale;
    const std::size_t elem_per_frame =
        static_cast<std::size_t>(cfg.audio_blocks) * static_cast<std::size_t>(cfg.audio_channels);

    auto clamp_idx = [&](std::int32_t idx) -> std::int32_t {
        return std::max<std::int32_t>(0, std::min<std::int32_t>(idx, total_video_frames - 1));
    };

    WindowedAudioInputs out;
    out.first_frame_bf16.resize(static_cast<std::size_t>(w) * elem_per_frame);
    for (std::int32_t wi = 0; wi < w; ++wi) {
        const std::int32_t src_f = clamp_idx(wi - half_w);
        const float* src = full_audio_emb + static_cast<std::size_t>(src_f) * elem_per_frame;
        std::uint16_t* dst =
            out.first_frame_bf16.data() + static_cast<std::size_t>(wi) * elem_per_frame;
        for (std::size_t k = 0; k < elem_per_frame; ++k) {
            dst[k] = f32_to_bf16(src[k]);
        }
    }

    out.latter_frames_bf16.resize(static_cast<std::size_t>(n_noise) *
                                  static_cast<std::size_t>(seq_vf) * elem_per_frame);
    for (std::int32_t lf = 0; lf < n_noise; ++lf) {
        // Matches LongCatVideoAvatarTransformer3DModel.forward:
        //   latter_first:  frame 1 + lf*vae_scale, window offsets [-half_w .. 0]
        //   latter_middle: frames 2 + lf*vae_scale .. (vae_scale - 1) + lf*vae_scale, offset [0]
        //   latter_last:   frame vae_scale + lf*vae_scale, window offsets [0 .. +half_w]
        std::int32_t slot = 0;
        const std::int32_t base_f = 1 + lf * vae_scale;
        auto write_slot = [&](std::int32_t raw_f) {
            const std::int32_t src_f = clamp_idx(raw_f);
            const float* src = full_audio_emb + static_cast<std::size_t>(src_f) * elem_per_frame;
            std::uint16_t* dst = out.latter_frames_bf16.data() +
                                 (static_cast<std::size_t>(lf) * static_cast<std::size_t>(seq_vf) +
                                  static_cast<std::size_t>(slot)) *
                                     elem_per_frame;
            for (std::size_t k = 0; k < elem_per_frame; ++k) {
                dst[k] = f32_to_bf16(src[k]);
            }
            ++slot;
        };

        for (std::int32_t wi = 0; wi <= half_w; ++wi) {
            write_slot(base_f + wi - half_w);
        }
        for (std::int32_t m = 1; m < vae_scale - 1; ++m) {
            write_slot(base_f + m);
        }
        for (std::int32_t wi = half_w; wi < w; ++wi) {
            write_slot(base_f + (vae_scale - 1) + wi - half_w);
        }
    }
    return out;
}

} // namespace trtmc::longcat_video_avatar

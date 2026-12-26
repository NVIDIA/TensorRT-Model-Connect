/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cohere_asr_v2/runtime/frontend.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <stdexcept>

namespace trtmc::cohere_asr_v2 {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr float kPiF = 3.14159265358979323846F;
constexpr float kLogZeroGuard = 1.0F / 16777216.0F; // 2^-24
constexpr float kNormEpsilon = 1.0e-5F;

// Exact match to PyTorch CPU torch.randn(n, dtype=torch.float32, generator=manual_seed(seed))
// (ATen MT19937 32-bit engine + Box-Muller normal_fill / normal_fill_16).
std::vector<float> torch_cpu_randn_f32(std::size_t n, std::uint64_t seed) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL));
    std::vector<float> out(n, 0.0F);
    auto uniform_f32 = [&rng]() -> float {
        constexpr float kDiv24 = 1.0F / 16777216.0F;
        return static_cast<float>(rng() & 0xFFFFFFU) * kDiv24;
    };
    if (n < 16) {
        auto uniform_f64 = [&rng]() -> double {
            constexpr double kDiv53 = 1.0 / 9007199254740992.0;
            const std::uint64_t hi = static_cast<std::uint64_t>(rng());
            const std::uint64_t lo = static_cast<std::uint64_t>(rng());
            const std::uint64_t bits = ((hi << 32U) | lo) & ((1ULL << 53U) - 1ULL);
            return static_cast<double>(bits) * kDiv53;
        };
        for (std::size_t i = 0; i < n; i += 2) {
            const double u1 = uniform_f64();
            const double u2 = uniform_f64();
            const double r = std::sqrt(-2.0 * std::log1p(-u2));
            const double theta = 2.0 * kPi * u1;
            out[i] = static_cast<float>(r * std::cos(theta));
            if (i + 1 < n)
                out[i + 1] = static_cast<float>(r * std::sin(theta));
        }
        return out;
    }
    for (std::size_t i = 0; i < n; ++i)
        out[i] = uniform_f32();
    auto transform16 = [](float* block) {
        for (std::size_t j = 0; j < 8; ++j) {
            const float r = std::sqrt(-2.0F * std::log1p(-block[j]));
            const float theta = 2.0F * kPiF * block[j + 8];
            block[j] = r * std::cos(theta);
            block[j + 8] = r * std::sin(theta);
        }
    };
    for (std::size_t i = 0; i + 16 <= n; i += 16)
        transform16(out.data() + i);
    if ((n % 16) != 0) {
        float* const tail = out.data() + (n - 16);
        for (std::size_t j = 0; j < 16; ++j)
            tail[j] = uniform_f32();
        transform16(tail);
    }
    return out;
}

// Precomputed real-input radix-2 FFT power plan. For power-of-two n >= 4, packs
// n real samples into an n/2-point complex FFT in bit-reversed order and unpacks
// the n/2 + 1 conjugate-symmetric bins via precomputed twiddle tables.
class RealFftPowerPlan {
  public:
    explicit RealFftPowerPlan(std::size_t n_fft) : n_fft_(n_fft), half_n_(n_fft / 2) {
        if (n_fft_ < 2 || (n_fft_ & (n_fft_ - 1)) != 0)
            throw std::invalid_argument("cohere_asr_v2: n_fft must be a power of two >= 2");
        if (n_fft_ == 2)
            return;

        bit_rev_.resize(half_n_);
        const unsigned log2_m = [&] {
            unsigned bits = 0;
            for (std::size_t v = half_n_; v > 1; v >>= 1U)
                ++bits;
            return bits;
        }();
        for (std::size_t i = 0; i < half_n_; ++i) {
            std::size_t rev = 0;
            std::size_t x = i;
            for (unsigned b = 0; b < log2_m; ++b) {
                rev = (rev << 1U) | (x & 1U);
                x >>= 1U;
            }
            bit_rev_[i] = rev;
        }

        stage_twiddles_.reserve(half_n_ - 1);
        for (std::size_t len = 2; len <= half_n_; len <<= 1U) {
            const std::size_t half = len >> 1U;
            const double base_angle = -2.0 * kPi / static_cast<double>(len);
            for (std::size_t j = 0; j < half; ++j) {
                const double angle = base_angle * static_cast<double>(j);
                stage_twiddles_.emplace_back(std::cos(angle), std::sin(angle));
            }
        }

        const std::size_t quarter = half_n_ / 2;
        unpack_twiddles_.resize(quarter);
        const double unpack_base = -2.0 * kPi / static_cast<double>(n_fft_);
        for (std::size_t k = 1; k < quarter; ++k) {
            const double angle = unpack_base * static_cast<double>(k);
            unpack_twiddles_[k] = std::complex<double>(std::cos(angle), std::sin(angle));
        }

        buf_.resize(half_n_);
    }

    void compute_power(const float* samples, const double* window, double* power_out) {
        if (n_fft_ == 2) {
            const double x0 = static_cast<double>(samples[0]) * window[0];
            const double x1 = static_cast<double>(samples[1]) * window[1];
            const double dc = x0 + x1;
            const double nyq = x0 - x1;
            const double p0 = dc * dc;
            const double p1 = nyq * nyq;
            if (!std::isfinite(p0) || !std::isfinite(p1))
                throw std::invalid_argument("cohere_asr_v2: STFT power spectrum overflowed");
            power_out[0] = p0;
            power_out[1] = p1;
            return;
        }

        for (std::size_t k = 0; k < half_n_; ++k) {
            const double re = static_cast<double>(samples[2 * k]) * window[2 * k];
            const double im = static_cast<double>(samples[2 * k + 1]) * window[2 * k + 1];
            buf_[bit_rev_[k]] = std::complex<double>(re, im);
        }

        std::size_t tw_offset = 0;
        for (std::size_t len = 2; len <= half_n_; len <<= 1U) {
            const std::size_t half = len >> 1U;
            const std::complex<double>* const tw = stage_twiddles_.data() + tw_offset;
            for (std::size_t i = 0; i < half_n_; i += len) {
                for (std::size_t j = 0; j < half; ++j) {
                    const auto u = buf_[i + j];
                    const auto v = buf_[i + j + half] * tw[j];
                    buf_[i + j] = u + v;
                    buf_[i + j + half] = u - v;
                }
            }
            tw_offset += half;
        }

        const double z0_re = buf_[0].real();
        const double z0_im = buf_[0].imag();
        const double dc = z0_re + z0_im;
        const double nyq = z0_re - z0_im;
        power_out[0] = dc * dc;
        power_out[half_n_] = nyq * nyq;

        const std::size_t quarter = half_n_ / 2;
        const double zm_re = buf_[quarter].real();
        const double zm_im = buf_[quarter].imag();
        power_out[quarter] = zm_re * zm_re + zm_im * zm_im;

        for (std::size_t k = 1; k < quarter; ++k) {
            const auto zk = buf_[k];
            const auto zmk = buf_[half_n_ - k];
            const double er = 0.5 * (zk.real() + zmk.real());
            const double ei = 0.5 * (zk.imag() - zmk.imag());
            const double or_ = 0.5 * (zk.imag() + zmk.imag());
            const double oi = 0.5 * (zmk.real() - zk.real());
            const auto w = unpack_twiddles_[k];
            const double tr = w.real() * or_ - w.imag() * oi;
            const double ti = w.real() * oi + w.imag() * or_;
            const double xk_re = er + tr;
            const double xk_im = ei + ti;
            const double xmk_re = er - tr;
            const double xmk_im = ei - ti;
            power_out[k] = xk_re * xk_re + xk_im * xk_im;
            power_out[half_n_ - k] = xmk_re * xmk_re + xmk_im * xmk_im;
        }

        for (std::size_t bin = 0; bin <= half_n_; ++bin) {
            if (!std::isfinite(power_out[bin]))
                throw std::invalid_argument("cohere_asr_v2: STFT power spectrum overflowed");
        }
    }

  private:
    std::size_t n_fft_{0};
    std::size_t half_n_{0};
    std::vector<std::size_t> bit_rev_;
    std::vector<std::complex<double>> stage_twiddles_;
    std::vector<std::complex<double>> unpack_twiddles_;
    std::vector<std::complex<double>> buf_;
};

std::size_t find_split_point_energy(const float* samples, std::size_t start_idx,
                                    std::size_t end_idx, std::size_t min_win) {
    const std::size_t seg_len = end_idx - start_idx;
    if (seg_len <= min_win)
        return (start_idx + end_idx) / 2;

    double min_energy = std::numeric_limits<double>::infinity();
    std::size_t quietest = start_idx;
    const std::size_t upper = seg_len - min_win;
    for (std::size_t i = 0; i < upper; i += min_win) {
        double sum_sq = 0.0;
        for (std::size_t k = 0; k < min_win; ++k) {
            const double v = static_cast<double>(samples[start_idx + i + k]);
            sum_sq += v * v;
        }
        const double energy = std::sqrt(sum_sq / static_cast<double>(min_win));
        if (energy < min_energy) {
            min_energy = energy;
            quietest = start_idx + i;
        }
    }
    return quietest;
}

} // namespace

std::vector<std::pair<std::size_t, std::size_t>>
split_audio_chunks_energy(const float* samples, std::size_t num_samples,
                          const FrontendConfig& cfg) {
    if (!samples || num_samples == 0)
        throw std::invalid_argument("cohere_asr_v2: audio must be non-empty");

    const std::size_t hop = static_cast<std::size_t>(cfg.hop_length);
    const std::size_t min_chunk_samples = 2 * hop;
    const std::size_t chunk_size = static_cast<std::size_t>(cfg.max_chunk_samples);
    if (chunk_size < 2 * min_chunk_samples)
        throw std::invalid_argument("cohere_asr_v2: max_chunk_samples too small to split safely");

    if (num_samples <= chunk_size)
        return {{0, num_samples}};

    const std::size_t overlap_samples = static_cast<std::size_t>(cfg.overlap_samples);
    if (overlap_samples > chunk_size / 2)
        throw std::invalid_argument(
            "cohere_asr_v2: overlap_samples must not exceed half of max_chunk_samples");
    const std::size_t min_win = static_cast<std::size_t>(cfg.min_energy_window_samples);

    std::vector<std::pair<std::size_t, std::size_t>> chunks;
    std::size_t idx = 0;
    while (idx < num_samples) {
        if (idx + chunk_size >= num_samples) {
            chunks.emplace_back(idx, num_samples);
            break;
        }
        const std::size_t min_split = idx + min_chunk_samples;
        const std::size_t max_split = std::min(idx + chunk_size, num_samples - min_chunk_samples);
        std::size_t split_point = max_split;
        if (overlap_samples > 0) {
            const std::size_t search_start =
                (chunk_size > overlap_samples)
                    ? std::max(min_split, idx + chunk_size - overlap_samples)
                    : min_split;
            if (search_start < max_split) {
                split_point = find_split_point_energy(samples, search_start, max_split, min_win);
                split_point = std::max(min_split, std::min(split_point, max_split));
            }
        }
        chunks.emplace_back(idx, split_point);
        idx = split_point;
    }
    return chunks;
}

MelFeatures extract_mel_features(const float* samples, std::size_t num_samples,
                                 const FrontendConfig& cfg, const std::vector<float>& mel_filters) {
    if (!samples || num_samples == 0)
        throw std::invalid_argument("cohere_asr_v2: audio chunk must be non-empty");

    constexpr std::size_t kMaxChunkSamples = 4U * 1024U * 1024U;
    if (num_samples > kMaxChunkSamples)
        throw std::invalid_argument(
            "cohere_asr_v2: audio chunk exceeds 4194304-sample scratch cap");
    const std::size_t n_fft = static_cast<std::size_t>(cfg.n_fft);
    const std::size_t win_length = static_cast<std::size_t>(cfg.win_length);
    const std::size_t hop = static_cast<std::size_t>(cfg.hop_length);
    const std::size_t n_mels = static_cast<std::size_t>(cfg.feature_size);
    const std::size_t n_freq = n_fft / 2 + 1;
    if (mel_filters.size() != n_mels * n_freq)
        throw std::invalid_argument("cohere_asr_v2: mel filterbank size mismatch");
    if (!std::isfinite(cfg.dither) || cfg.dither < 0.0)
        throw std::invalid_argument("cohere_asr_v2: invalid dither value");
    for (float f : mel_filters) {
        if (!std::isfinite(f) || f < 0.0F)
            throw std::invalid_argument("cohere_asr_v2: mel filterbank contains invalid value");
    }

    // Matches CohereAsrFeatureExtractor: valid_frames = N // hop, num_frames = N // hop + 1.
    const std::size_t valid_frames = num_samples / hop;
    const std::size_t num_frames = valid_frames + 1;
    if (valid_frames < 2)
        throw std::invalid_argument(
            "cohere_asr_v2: audio chunk too short (requires at least 2 STFT frames)");
    if (num_frames > static_cast<std::size_t>(cfg.max_mel_frames))
        throw std::invalid_argument("cohere_asr_v2: audio chunk exceeds max_mel_frames");

    // Optional deterministic Gaussian dither matching PyTorch CPU torch.randn(num_samples,
    // dtype=float32, generator=manual_seed(num_samples)) in
    // CohereAsrFeatureExtractor._apply_dither, followed by float32 preemphasis: y[0] = x[0], y[t] =
    // x[t] - preemphasis * x[t - 1].
    const std::size_t pad = n_fft / 2;
    std::vector<float> padded(num_samples + 2 * pad, 0.0F);
    const float preemph = static_cast<float>(cfg.preemphasis);
    const float dither = static_cast<float>(cfg.dither);
    const std::vector<float> dither_noise =
        (cfg.dither > 0.0)
            ? torch_cpu_randn_f32(num_samples, static_cast<std::uint64_t>(num_samples))
            : std::vector<float>{};
    float prev = samples[0];
    if (!std::isfinite(prev))
        throw std::invalid_argument("cohere_asr_v2: audio contains non-finite sample");
    if (cfg.dither > 0.0)
        prev += dither * dither_noise[0];
    if (!std::isfinite(prev))
        throw std::invalid_argument("cohere_asr_v2: preemphasis overflowed float32");
    padded[pad] = prev;
    for (std::size_t i = 1; i < num_samples; ++i) {
        float cur = samples[i];
        if (!std::isfinite(cur))
            throw std::invalid_argument("cohere_asr_v2: audio contains non-finite sample");
        if (cfg.dither > 0.0)
            cur += dither * dither_noise[i];
        const float y = cur - preemph * prev;
        if (!std::isfinite(cur) || !std::isfinite(y))
            throw std::invalid_argument("cohere_asr_v2: preemphasis overflowed float32");
        padded[pad + i] = y;
        prev = cur;
    }

    // Symmetric Hann window (periodic=False), zero-centered in n_fft buffer
    std::vector<double> window(n_fft, 0.0);
    const std::size_t win_offset = (n_fft - win_length) / 2;
    const double denom = static_cast<double>(win_length - 1);
    for (std::size_t i = 0; i < win_length; ++i)
        window[win_offset + i] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / denom));

    RealFftPowerPlan fft_plan(n_fft);
    std::vector<std::pair<std::size_t, std::size_t>> mel_spans(n_mels);
    for (std::size_t mel = 0; mel < n_mels; ++mel) {
        const float* filt = mel_filters.data() + mel * n_freq;
        std::size_t first = 0;
        while (first < n_freq && filt[first] == 0.0F)
            ++first;
        std::size_t last = n_freq;
        while (last > first && filt[last - 1] == 0.0F)
            --last;
        mel_spans[mel] = {first, last};
    }

    MelFeatures out;
    out.num_frames = static_cast<std::int32_t>(num_frames);
    out.valid_frames = static_cast<std::int32_t>(valid_frames);
    out.data.assign(num_frames * n_mels, 0.0F);

    std::vector<double> power(n_freq);
    std::vector<double> mel_sums(n_mels, 0.0);

    for (std::size_t frame = 0; frame < valid_frames; ++frame) {
        fft_plan.compute_power(padded.data() + frame * hop, window.data(), power.data());
        float* const row = out.data.data() + frame * n_mels;
        for (std::size_t mel = 0; mel < n_mels; ++mel) {
            const float* const filt = mel_filters.data() + mel * n_freq;
            const auto [first, last] = mel_spans[mel];
            double acc = 0.0;
            for (std::size_t bin = first; bin < last; ++bin)
                acc += static_cast<double>(filt[bin]) * power[bin];
            if (!std::isfinite(acc))
                throw std::invalid_argument("cohere_asr_v2: mel energy accumulation overflowed");
            const float log_val =
                static_cast<float>(std::log(acc + static_cast<double>(kLogZeroGuard)));
            if (!std::isfinite(log_val))
                throw std::invalid_argument("cohere_asr_v2: log-mel feature is non-finite");
            row[mel] = log_val;
            mel_sums[mel] += static_cast<double>(log_val);
        }
    }

    // Per-feature normalization over valid_frames using Bessel's correction (valid_frames - 1).
    // Frame-major traversal keeps out.data accesses contiguous while preserving exact per-mel
    // frame summation order.
    const double inv_n = 1.0 / static_cast<double>(valid_frames);
    const double inv_nm1 = 1.0 / static_cast<double>(valid_frames - 1);
    std::vector<double> means(n_mels);
    std::vector<double> var_sums(n_mels, 0.0);
    for (std::size_t mel = 0; mel < n_mels; ++mel)
        means[mel] = mel_sums[mel] * inv_n;

    for (std::size_t frame = 0; frame < valid_frames; ++frame) {
        const float* const row = out.data.data() + frame * n_mels;
        for (std::size_t mel = 0; mel < n_mels; ++mel) {
            const double diff = static_cast<double>(row[mel]) - means[mel];
            var_sums[mel] += diff * diff;
        }
    }

    std::vector<float> mean_f(n_mels);
    std::vector<float> denom_f(n_mels);
    for (std::size_t mel = 0; mel < n_mels; ++mel) {
        const float std_val = static_cast<float>(std::sqrt(var_sums[mel] * inv_nm1));
        mean_f[mel] = static_cast<float>(means[mel]);
        denom_f[mel] = std_val + kNormEpsilon;
        if (!std::isfinite(mean_f[mel]) || !std::isfinite(denom_f[mel]) || denom_f[mel] <= 0.0F)
            throw std::invalid_argument("cohere_asr_v2: mel normalization statistics non-finite");
    }

    for (std::size_t frame = 0; frame < valid_frames; ++frame) {
        float* const row = out.data.data() + frame * n_mels;
        for (std::size_t mel = 0; mel < n_mels; ++mel) {
            const float norm = (row[mel] - mean_f[mel]) / denom_f[mel];
            if (!std::isfinite(norm))
                throw std::invalid_argument("cohere_asr_v2: normalized mel feature is non-finite");
            row[mel] = norm;
        }
    }

    return out;
}

} // namespace trtmc::cohere_asr_v2

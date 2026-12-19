/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/scheduler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::longcat_video_avatar {
namespace {

// Adapted from PyTorch ATen MT19937RNGEngine.h (Copyright (c) 2016-present Facebook, Inc. /
// Makoto Matsumoto & Takuji Nishimura, BSD-3-Clause) and DistributionTemplates.h normal_fill_16
// so torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed)) matches bit-for-bit.
// See families/longcat_video_avatar/NOTICE for full upstream copyright and license notices.
class TorchMt19937 {
  public:
    explicit TorchMt19937(std::uint64_t seed) {
        state_[0] = static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL);
        for (std::size_t i = 1; i < kN; ++i) {
            state_[i] = 1812433253U * (state_[i - 1] ^ (state_[i - 1] >> 30)) +
                        static_cast<std::uint32_t>(i);
        }
        left_ = 1;
    }

    std::uint32_t next_u32() {
        if (--left_ == 0) {
            twist();
        }
        std::uint32_t y = *next_++;
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9D2C5680U;
        y ^= (y << 15) & 0xEFC60000U;
        y ^= (y >> 18);
        return y;
    }

    float next_uniform_f32() {
        constexpr float kInv = 1.0F / static_cast<float>(1ULL << 24);
        return static_cast<float>(next_u32() & 0xFFFFFFU) * kInv;
    }

  private:
    static constexpr std::size_t kN = 624;
    static constexpr std::size_t kM = 397;

    void twist() {
        std::uint32_t* p = state_.data();
        for (std::size_t i = 0; i < kN - kM; ++i) {
            const std::uint32_t y = (p[i] & 0x80000000U) | (p[i + 1] & 0x7FFFFFFFU);
            p[i] = p[i + kM] ^ (y >> 1) ^ ((y & 1U) ? 0x9908B0DFU : 0U);
        }
        for (std::size_t i = kN - kM; i < kN - 1; ++i) {
            const std::uint32_t y = (p[i] & 0x80000000U) | (p[i + 1] & 0x7FFFFFFFU);
            p[i] = p[i + kM - kN] ^ (y >> 1) ^ ((y & 1U) ? 0x9908B0DFU : 0U);
        }
        const std::uint32_t y = (p[kN - 1] & 0x80000000U) | (p[0] & 0x7FFFFFFFU);
        p[kN - 1] = p[kM - 1] ^ (y >> 1) ^ ((y & 1U) ? 0x9908B0DFU : 0U);
        left_ = kN;
        next_ = state_.data();
    }

    std::array<std::uint32_t, kN> state_{};
    std::size_t left_{1};
    std::uint32_t* next_{nullptr};
};

} // namespace

DistillSchedule build_distill_schedule(std::int32_t num_steps, const RuntimeConfig& cfg) {
    if (num_steps <= 0) {
        throw std::invalid_argument("num_steps must be positive");
    }
    const std::int32_t n_train = cfg.num_train_timesteps;
    const double shift = static_cast<double>(cfg.flow_shift);

    std::vector<double> raw_sigmas(static_cast<std::size_t>(num_steps), 0.0);
    if (num_steps == 8) {
        // Exact LongCat-Video-Avatar 1.6 8-step distilled schedule:
        //   base = flip(linspace(0, 1, num_train_timesteps))
        //   indices = num_train_timesteps - round([1..8] * (num_train_timesteps // 8))
        //   raw = flip(base[indices])
        const std::int32_t stride = n_train / 8;
        for (std::int32_t k = 0; k < 8; ++k) {
            const std::int32_t rev_k = 7 - k;
            const std::int32_t idx = n_train - (rev_k + 1) * stride;
            // base[idx] = (n_train - 1 - idx) / (n_train - 1)
            raw_sigmas[static_cast<std::size_t>(k)] =
                static_cast<double>(n_train - 1 - idx) / static_cast<double>(n_train - 1);
        }
    } else if (num_steps == 1) {
        raw_sigmas[0] = 1.0;
    } else {
        const double start = 1.0;
        const double end = 1.0 / static_cast<double>(n_train);
        for (std::int32_t k = 0; k < num_steps; ++k) {
            raw_sigmas[static_cast<std::size_t>(k)] =
                start + (end - start) * static_cast<double>(k) / static_cast<double>(num_steps - 1);
        }
    }

    DistillSchedule out;
    out.sigmas.resize(static_cast<std::size_t>(num_steps) + 1U, 0.0F);
    out.timesteps.resize(static_cast<std::size_t>(num_steps), 0.0F);
    for (std::int32_t k = 0; k < num_steps; ++k) {
        const double s = raw_sigmas[static_cast<std::size_t>(k)];
        const double shifted = (shift * s) / (1.0 + (shift - 1.0) * s);
        out.sigmas[static_cast<std::size_t>(k)] = static_cast<float>(shifted);
        out.timesteps[static_cast<std::size_t>(k)] =
            static_cast<float>(shifted * static_cast<double>(n_train));
    }
    out.sigmas[static_cast<std::size_t>(num_steps)] = 0.0F;
    return out;
}

void validate_bf16_distill_schedule(std::int32_t num_steps, const RuntimeConfig& cfg) {
    const auto sched = build_distill_schedule(num_steps, cfg);
    float prev_t_bf16 = std::numeric_limits<float>::infinity();
    for (float t_val : sched.timesteps) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &t_val, sizeof(bits));
        const std::uint32_t exp = (bits >> 23U) & 0xFFU;
        std::uint16_t bf16 = 0;
        if (exp == 0xFFU) {
            const std::uint32_t mant = bits & 0x7FFFFFU;
            bf16 = static_cast<std::uint16_t>((bits >> 16U) | ((mant != 0U) ? 0x0040U : 0U));
        } else {
            const std::uint32_t lsb = (bits >> 16U) & 1U;
            bits += 0x7FFFU + lsb;
            bf16 = static_cast<std::uint16_t>(bits >> 16U);
        }
        const std::uint32_t back = static_cast<std::uint32_t>(bf16) << 16U;
        float t_bf16 = 0.0F;
        std::memcpy(&t_bf16, &back, sizeof(t_bf16));
        if (!std::isfinite(t_bf16) || t_bf16 <= 0.0F || !(t_bf16 < prev_t_bf16)) {
            throw std::invalid_argument(
                "longcat_video_avatar num_steps collapses to repeated or invalid BF16 timesteps");
        }
        prev_t_bf16 = t_bf16;
    }
}

std::pair<float, float> lora_mix_scales(std::int32_t step_index, const RuntimeConfig& cfg) {
    if (step_index < cfg.distill_mix_steps) {
        return {cfg.distill_mix_alpha, 1.0F - cfg.distill_mix_alpha};
    }
    return {0.0F, 1.0F};
}

void apply_euler_flow_step(std::vector<float>& latents, const float* dit_pred,
                           std::int32_t channels, std::int32_t num_latent_frames,
                           std::int32_t h_lat, std::int32_t w_lat, float sigma_cur,
                           float sigma_next) {
    // Upstream: noise_pred = -dit_pred; latents[:, :, 1:] += (sigma_next - sigma_cur) * noise_pred
    //         = latents[:, :, 1:] + (sigma_cur - sigma_next) * dit_pred[:, :, 1:]
    const float step_scale = sigma_cur - sigma_next;
    const std::size_t hw = static_cast<std::size_t>(h_lat) * static_cast<std::size_t>(w_lat);
    const std::size_t t_stride = static_cast<std::size_t>(num_latent_frames) * hw;
    for (std::int32_t c = 0; c < channels; ++c) {
        const std::size_t c_base = static_cast<std::size_t>(c) * t_stride;
        for (std::int32_t t = 1; t < num_latent_frames; ++t) {
            const std::size_t base = c_base + static_cast<std::size_t>(t) * hw;
            for (std::size_t i = 0; i < hw; ++i) {
                latents[base + i] += step_scale * dit_pred[base + i];
            }
        }
    }
}

std::vector<float> torch_cpu_randn(std::size_t count, std::uint64_t seed) {
    // Matches PyTorch CPU normal_fill_16 / Box-Muller fill convention on float32 tensors.
    TorchMt19937 rng(seed);
    std::vector<float> out(count, 0.0F);
    constexpr double kPi = 3.14159265358979323846;
    auto box_muller_16 = [](float* vals) {
        for (std::size_t j = 0; j < 8U; ++j) {
            const float u1 = 1.0F - vals[j];
            const float u2 = vals[j + 8U];
            const float r = std::sqrt(-2.0F * std::log(u1));
            const auto theta = static_cast<float>(2.0 * kPi * static_cast<double>(u2));
            vals[j] = r * std::cos(theta);
            vals[j + 8U] = r * std::sin(theta);
        }
    };
    if (count < 16U) {
        for (std::size_t i = 0; i < count; i += 2U) {
            const std::uint64_t hi1 = rng.next_u32();
            const std::uint64_t lo1 = rng.next_u32();
            const double u1 = static_cast<double>(((hi1 << 32) | lo1) & ((1ULL << 53) - 1ULL)) *
                              (1.0 / static_cast<double>(1ULL << 53));
            const std::uint64_t hi2 = rng.next_u32();
            const std::uint64_t lo2 = rng.next_u32();
            const double u2 = static_cast<double>(((hi2 << 32) | lo2) & ((1ULL << 53) - 1ULL)) *
                              (1.0 / static_cast<double>(1ULL << 53));
            const double r = std::sqrt(-2.0 * std::log(1.0 - u2));
            const double theta = 2.0 * kPi * u1;
            out[i] = static_cast<float>(r * std::cos(theta));
            if (i + 1U < count) {
                out[i + 1U] = static_cast<float>(r * std::sin(theta));
            }
        }
        return out;
    }

    for (std::size_t i = 0; i < count; ++i) {
        out[i] = rng.next_uniform_f32();
    }
    for (std::size_t i = 0; i + 16U <= count; i += 16U) {
        box_muller_16(out.data() + i);
    }
    if (count % 16U != 0U) {
        float* tail = out.data() + count - 16U;
        for (std::size_t k = 0; k < 16U; ++k) {
            tail[k] = rng.next_uniform_f32();
        }
        box_muller_16(tail);
    }
    return out;
}

} // namespace trtmc::longcat_video_avatar

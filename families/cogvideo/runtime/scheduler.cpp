/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogvideo/runtime/scheduler.h"

#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::cogvideo {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Deterministic round-half-to-even (matches np.round), independent of fesetround().
std::int64_t round_half_to_even(double x) noexcept {
    const double floored = std::floor(x);
    const double frac = x - floored;
    if (frac < 0.5)
        return static_cast<std::int64_t>(floored);
    if (frac > 0.5)
        return static_cast<std::int64_t>(floored) + 1;
    const auto base = static_cast<std::int64_t>(floored);
    return (base % 2 == 0) ? base : (base + 1);
}

std::uint16_t float_to_half_bits(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU);
    const std::uint32_t mant = bits & 0x7FFFFFU;

    if (exp == 0xFF) {
        if (mant == 0)
            return static_cast<std::uint16_t>(sign | 0x7C00U); // Inf
        const std::uint16_t payload = static_cast<std::uint16_t>(mant >> 13);
        return static_cast<std::uint16_t>(sign | 0x7E00U | (payload ? payload : 1U)); // qNaN
    }

    const std::int32_t unbiased = exp - 127;
    if (unbiased > 15)
        return static_cast<std::uint16_t>(sign | 0x7C00U); // overflow -> Inf

    if (unbiased < -14) {
        // Subnormal or underflow to zero.
        if (unbiased < -25)
            return sign;
        const std::uint32_t sig = (exp == 0 ? 0U : 0x800000U) | mant;
        const std::int32_t shift = (-14 - unbiased) + 13; // in [14, 24]
        const std::uint32_t half_lsb = 1U << (shift - 1);
        const std::uint32_t low_mask = (1U << shift) - 1U;
        const std::uint32_t remainder = sig & low_mask;
        std::uint32_t rounded = sig >> shift;
        if (remainder > half_lsb || (remainder == half_lsb && (rounded & 1U) != 0U))
            ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }

    // Normal FP16 number.
    std::uint32_t h_exp = static_cast<std::uint32_t>(unbiased + 15);
    std::uint32_t h_mant = mant >> 13;
    const std::uint32_t remainder = mant & 0x1FFFU;
    if (remainder > 0x1000U || (remainder == 0x1000U && (h_mant & 1U) != 0U)) {
        ++h_mant;
        if (h_mant == 0x400U) {
            h_mant = 0;
            ++h_exp;
            if (h_exp >= 31U)
                return static_cast<std::uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10) | h_mant);
}

float half_bits_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    std::uint32_t exp = (h >> 10) & 0x1FU;
    std::uint32_t mant = h & 0x3FFU;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Normalize subnormal.
            std::int32_t e = -14;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFU;
            out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float result = 0.0F;
    std::memcpy(&result, &out, sizeof(result));
    return result;
}

} // namespace

float round_to_fp16(float value) noexcept {
    return half_bits_to_float(float_to_half_bits(value));
}

float round_to_bf16(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        // Inf or NaN: preserve Inf, quiet NaN.
        if ((bits & 0x007FFFFFU) != 0)
            bits |= 0x00400000U;
        bits &= 0xFFFF0000U;
    } else {
        const std::uint32_t lsb = (bits >> 16) & 1U;
        bits = (bits + 0x7FFFU + lsb) & 0xFFFF0000U;
    }
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float quantize_scalar(float value, Precision precision) noexcept {
    switch (precision) {
    case Precision::kFp16:
        return round_to_fp16(value);
    case Precision::kBf16:
        return round_to_bf16(value);
    case Precision::kFp32:
        return value;
    }
    return value;
}

void quantize_buffer(std::vector<float>& values, Precision precision) noexcept {
    if (precision == Precision::kFp32)
        return;
    for (float& value : values)
        value = quantize_scalar(value, precision);
}

std::vector<float> timestep_embedding(std::int32_t timestep, std::int32_t inner_dim) {
    if (inner_dim < 2 || inner_dim % 2 != 0)
        throw std::invalid_argument("CogVideoX timestep_embedding inner_dim must be positive even");
    const std::size_t half = static_cast<std::size_t>(inner_dim / 2);
    const float neg_log_max = static_cast<float>(-std::log(10000.0));
    const float denom = static_cast<float>(half);
    const float t_f = static_cast<float>(timestep);
    std::vector<float> out(static_cast<std::size_t>(inner_dim));
    for (std::size_t i = 0; i < half; ++i) {
        const float exponent = (neg_log_max * static_cast<float>(i)) / denom;
        const float arg = t_f * std::exp(exponent);
        // flip_sin_to_cos=True -> [cos, sin]
        out[i] = std::cos(arg);
        out[half + i] = std::sin(arg);
    }
    return out;
}

double dynamic_cfg_scale(double guidance_scale, std::int32_t num_inference_steps,
                         std::int32_t timestep) {
    if (num_inference_steps <= 0)
        throw std::invalid_argument("CogVideoX num_inference_steps must be positive");
    const double ratio = static_cast<double>(num_inference_steps - timestep) /
                         static_cast<double>(num_inference_steps);
    return 1.0 + guidance_scale * ((1.0 - std::cos(kPi * std::pow(ratio, 5.0))) / 2.0);
}

CogVideoXDDIMScheduler::CogVideoXDDIMScheduler(std::int32_t num_train_timesteps, double beta_start,
                                               double beta_end, double snr_shift_scale)
    : num_train_timesteps_(num_train_timesteps) {
    if (num_train_timesteps < 2)
        throw std::invalid_argument("CogVideoX scheduler num_train_timesteps must be >= 2");
    if (!std::isfinite(beta_start) || !std::isfinite(beta_end) || !std::isfinite(snr_shift_scale) ||
        !(0.0 < beta_start && beta_start < beta_end && beta_end < 1.0) || snr_shift_scale <= 0.0)
        throw std::invalid_argument("CogVideoX scheduler parameters are invalid");

    const std::size_t n = static_cast<std::size_t>(num_train_timesteps);
    const double start_sqrt = std::sqrt(beta_start);
    const double end_sqrt = std::sqrt(beta_end);
    const double span = end_sqrt - start_sqrt;
    const double denom = static_cast<double>(n - 1);

    alphas_cumprod_.resize(n);
    double prod = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double b_sqrt =
            (i + 1 == n) ? end_sqrt : (start_sqrt + span * (static_cast<double>(i) / denom));
        const double beta = b_sqrt * b_sqrt;
        prod *= (1.0 - beta);
        // SNR shift following SD3 / CogVideoXDDIMScheduler.
        const double shifted = prod / (snr_shift_scale + (1.0 - snr_shift_scale) * prod);
        alphas_cumprod_[i] = shifted;
    }

    // Rescale for zero terminal SNR.
    const double sqrt_0 = std::sqrt(alphas_cumprod_.front());
    const double sqrt_T = std::sqrt(alphas_cumprod_.back());
    if (!(sqrt_0 > sqrt_T))
        throw std::invalid_argument("CogVideoX scheduler degenerate alphas_cumprod");
    const double scale = sqrt_0 / (sqrt_0 - sqrt_T);
    for (std::size_t i = 0; i < n; ++i) {
        const double shifted_sqrt = (std::sqrt(alphas_cumprod_[i]) - sqrt_T) * scale;
        alphas_cumprod_[i] = (i + 1 == n) ? 0.0 : (shifted_sqrt * shifted_sqrt);
    }
}

std::vector<std::int32_t>
CogVideoXDDIMScheduler::trailing_timesteps(std::int32_t num_inference_steps) const {
    if (num_inference_steps < 1 || num_inference_steps > num_train_timesteps_)
        throw std::invalid_argument("CogVideoX num_steps must be in [1, num_train_timesteps]");
    // Guard FE_TONEAREST so caller rounding modes cannot perturb the step_ratio / delta tie-breaks.
    struct RoundingGuard {
        int saved{std::fegetround()};
        RoundingGuard() { std::fesetround(FE_TONEAREST); }
        ~RoundingGuard() { std::fesetround(saved); }
    } rounding_guard;
    const double start = static_cast<double>(num_train_timesteps_);
    const double step = -start / static_cast<double>(num_inference_steps);
    // Match NumPy arange element formula (delta = (T + step) - T) with exact length
    // num_inference_steps (unlike Diffusers v0.39.0, which emits an extra invalid -1
    // timestep when ceil(T / step_ratio) == num_inference_steps + 1, e.g. 998 steps).
    const auto count = static_cast<std::size_t>(num_inference_steps);
    const double next = start + step;
    const double delta = next - start;
    std::vector<std::int32_t> timesteps;
    timesteps.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double raw =
            (i == 0) ? start : ((i == 1) ? next : (start + static_cast<double>(i) * delta));
        const std::int64_t t = round_half_to_even(raw) - 1;
        if (t < 0 || t >= num_train_timesteps_)
            throw std::invalid_argument("CogVideoX derived timestep out of valid range");
        if (!timesteps.empty() && static_cast<std::int32_t>(t) >= timesteps.back())
            throw std::invalid_argument("CogVideoX derived timesteps are not strictly decreasing");
        timesteps.push_back(static_cast<std::int32_t>(t));
    }
    return timesteps;
}

void CogVideoXDDIMScheduler::step_v_prediction(const float* model_output, std::int32_t timestep,
                                               std::int32_t num_inference_steps, float* sample,
                                               std::size_t count,
                                               Precision output_precision) const {
    if (model_output == nullptr || sample == nullptr)
        throw std::invalid_argument("CogVideoX scheduler received null buffer");
    if (timestep < 0 || timestep >= num_train_timesteps_)
        throw std::invalid_argument("CogVideoX scheduler timestep out of range");
    if (num_inference_steps < 1 || num_inference_steps > num_train_timesteps_)
        throw std::invalid_argument("CogVideoX scheduler num_inference_steps out of range");

    const std::int32_t prev_timestep = timestep - (num_train_timesteps_ / num_inference_steps);
    const double alpha_t = alphas_cumprod_[static_cast<std::size_t>(timestep)];
    const double alpha_prev =
        (prev_timestep >= 0) ? alphas_cumprod_[static_cast<std::size_t>(prev_timestep)] : 1.0;
    const double beta_t = 1.0 - alpha_t;
    if (!(beta_t > 0.0))
        throw std::runtime_error("CogVideoX scheduler encountered zero beta_prod_t");

    const double sqrt_alpha_t = std::sqrt(alpha_t);
    const double sqrt_beta_t = std::sqrt(beta_t);
    const double sqrt_alpha_prev = std::sqrt(alpha_prev);
    const double a_t = std::sqrt((1.0 - alpha_prev) / beta_t);
    const double b_t = sqrt_alpha_prev - sqrt_alpha_t * a_t;

    for (std::size_t i = 0; i < count; ++i) {
        const double x_t = static_cast<double>(sample[i]);
        const double v = static_cast<double>(model_output[i]);
        const double x0 = sqrt_alpha_t * x_t - sqrt_beta_t * v;
        const double prev = a_t * x_t + b_t * x0;
        sample[i] = quantize_scalar(static_cast<float>(prev), output_precision);
    }
}

} // namespace trtmc::cogvideo

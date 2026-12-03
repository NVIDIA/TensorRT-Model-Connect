/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

namespace trtmc::cosmos2_5 {

struct SampleMix {
    double source{};
    double newest{};
    double previous{};
    double older{};
};

struct UniPcStep {
    float sigma{};
    SampleMix predictor;
    std::optional<SampleMix> corrector;
};

inline std::vector<UniPcStep> make_unipc_schedule(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("Cosmos Transfer2.5 needs at least one inference step");
    }

    // Flow prediction with the published order-two BH2 solver and Karras sigmas.
    constexpr double inverse_rho = 1.0 / 7.0;
    const auto root_max = std::pow(200.0, inverse_rho);
    const auto root_min = std::pow(0.01, inverse_rho);
    std::vector<double> sigmas;
    sigmas.reserve(count);
    std::vector<double> log_snr;
    log_snr.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto ramp =
            count == 1 ? 0.0 : static_cast<double>(index) / static_cast<double>(count - 1);
        const auto strength = std::pow(std::lerp(root_max, root_min, ramp), 7.0);
        const auto sigma = static_cast<double>(static_cast<float>(strength / (1.0 + strength)));
        if (!sigmas.empty() && sigma >= sigmas.back()) {
            throw std::invalid_argument(
                "Cosmos Transfer2.5 sigma schedule is not strictly decreasing");
        }
        sigmas.push_back(sigma);
        log_snr.push_back(std::log1p(-sigma) - std::log(sigma));
    }

    std::vector<UniPcStep> schedule;
    schedule.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto sigma = sigmas[index];
        UniPcStep step;
        step.sigma = static_cast<float>(sigma);
        if (index > 0) {
            const auto source = sigma / sigmas[index - 1];
            const auto delta = 1.0 - source;
            double newest = 0.5;
            double older = 0.0;
            if (index > 1) {
                const auto h = log_snr[index] - log_snr[index - 1];
                const auto rk = (log_snr[index - 2] - log_snr[index - 1]) / h;
                const auto exp_term = std::expm1(-h);
                const auto phi = exp_term / -h - 1.0;
                const auto rhs1 = phi / exp_term;
                const auto rhs2 = 2.0 * (phi / -h - 0.5) / exp_term;
                const auto rho = (rhs1 - rhs2) / (1.0 - rk);
                newest = rhs1 - rho;
                older = rho / rk;
            }
            step.corrector = SampleMix{
                source,
                delta * newest,
                delta * (1.0 - newest - older),
                delta * older,
            };
        }

        if (index + 1 == count) {
            // Sigma zero and first-order final prediction yield x0 directly.
            step.predictor = {0.0, 1.0, 0.0, 0.0};
        } else {
            const auto source = sigmas[index + 1] / sigma;
            const auto delta = 1.0 - source;
            double previous = 0.0;
            if (index > 0) {
                const auto h = log_snr[index + 1] - log_snr[index];
                previous = 0.5 * h / (log_snr[index - 1] - log_snr[index]);
            }
            step.predictor = {source, delta * (1.0 - previous), delta * previous, 0.0};
        }
        schedule.push_back(step);
    }
    return schedule;
}

} // namespace trtmc::cosmos2_5

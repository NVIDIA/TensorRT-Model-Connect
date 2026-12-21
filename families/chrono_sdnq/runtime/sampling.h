/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace trtmc::chrono_sdnq {
class NoiseStream {
  public:
    explicit NoiseStream(uint64_t seed) : state_(seed) {}
    std::vector<float> normal(size_t count) {
        std::vector<float> values(count);
        for (auto& value : values) {
            const double u = uniform(), v = uniform();
            value = static_cast<float>(std::sqrt(-2 * std::log(u)) *
                                       std::cos(6.28318530717958647692 * v));
        }
        return values;
    }

  private:
    double uniform() {
        uint64_t z = (state_ += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        z ^= z >> 31;
        return (static_cast<double>(z >> 11) + .5) * 0x1.0p-53;
    }
    uint64_t state_;
};
inline bool has_unique_initial_timestep(const std::vector<float>& timesteps) {
    // Diffusers starts at the second match when the initial timestep occurs twice.
    return !timesteps.empty() &&
           std::count(timesteps.begin(), timesteps.end(), timesteps.front()) == 1;
}

struct UniPCFlowState {
    std::vector<float> sigmas;
    std::vector<float> timesteps;
    bool lower_order_final{true};

    std::vector<float> older_model_output;
    std::vector<float> previous_model_output;
    std::vector<float> last_sample;
    int32_t lower_order_nums{0};
    int32_t previous_order{0};

    static float flow_lambda(float sigma) {
        if (sigma <= 0.0F) {
            return std::numeric_limits<float>::infinity();
        }
        return std::log1p(-sigma) - std::log(sigma);
    }

    void apply_corrector(const std::vector<float>& model_output, std::vector<float>& corrected,
                         std::size_t count, int32_t step_index) const {
        const float sigma_t = sigmas[static_cast<std::size_t>(step_index)];
        const float sigma_s0 = sigmas[static_cast<std::size_t>(step_index - 1)];
        const float alpha_t = 1.0F - sigma_t;
        const float h = flow_lambda(sigma_t) - flow_lambda(sigma_s0);
        const float hh = -h;
        const float h_phi_1 = std::expm1(hh);
        const float B_h = h_phi_1;
        const float base_sample_coeff = sigma_t / sigma_s0;
        const float base_model_coeff = -alpha_t * h_phi_1;
        const float correction_coeff = -alpha_t * B_h;

        float older_rho = 0.0F;
        float current_rho = 0.5F;
        float older_rk = 1.0F;
        if (previous_order == 2) {
            const float lambda_si = flow_lambda(sigmas[static_cast<std::size_t>(step_index - 2)]);
            const float lambda_s0 = flow_lambda(sigma_s0);
            older_rk = (lambda_si - lambda_s0) / h;

            float h_phi_k = h_phi_1 / hh - 1.0F;
            const float b0 = h_phi_k / B_h;
            h_phi_k = h_phi_k / hh - 0.5F;
            const float b1 = 2.0F * h_phi_k / B_h;
            older_rho = (b0 - b1) / (1.0F - older_rk);
            current_rho = b0 - older_rho;
        }

        corrected.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            float residual = current_rho * (model_output[i] - previous_model_output[i]);
            if (previous_order == 2) {
                residual +=
                    older_rho * ((older_model_output[i] - previous_model_output[i]) / older_rk);
            }
            corrected[i] = base_sample_coeff * last_sample[i] +
                           base_model_coeff * previous_model_output[i] +
                           correction_coeff * residual;
        }
    }

    void apply_predictor(const float* sample, float* output, std::size_t count, int32_t step_index,
                         int32_t order) const {
        const float sigma_s0 = sigmas[static_cast<std::size_t>(step_index)];
        const float sigma_t = sigmas[static_cast<std::size_t>(step_index + 1)];
        if (sigma_t == 0.0F) {
            std::copy(previous_model_output.begin(), previous_model_output.end(), output);
            return;
        }

        const float alpha_t = 1.0F - sigma_t;
        const float h = flow_lambda(sigma_t) - flow_lambda(sigma_s0);
        const float h_phi_1 = std::expm1(-h);
        const float B_h = h_phi_1;
        const float sample_coeff = sigma_t / sigma_s0;
        const float model_coeff = -alpha_t * h_phi_1;
        const float residual_coeff = -alpha_t * B_h * 0.5F;

        float rk = 1.0F;
        if (order == 2) {
            const float lambda_si = flow_lambda(sigmas[static_cast<std::size_t>(step_index - 1)]);
            rk = (lambda_si - flow_lambda(sigma_s0)) / h;
        }
        for (std::size_t i = 0; i < count; ++i) {
            float value = sample_coeff * sample[i] + model_coeff * previous_model_output[i];
            if (order == 2) {
                value += residual_coeff * ((older_model_output[i] - previous_model_output[i]) / rk);
            }
            output[i] = value;
        }
    }

    void step(const float* velocity, const float* sample, float* output, std::size_t count,
              int32_t step_index) {
        const float sigma = sigmas[static_cast<std::size_t>(step_index)];
        std::vector<float> model_output(count);
        for (std::size_t i = 0; i < count; ++i) {
            model_output[i] = sample[i] - sigma * velocity[i];
        }

        std::vector<float> corrected;
        const float* predictor_sample = sample;
        if (step_index > 0 && !last_sample.empty()) {
            apply_corrector(model_output, corrected, count, step_index);
            predictor_sample = corrected.data();
        }

        older_model_output = std::move(previous_model_output);
        previous_model_output = std::move(model_output);

        int32_t order = std::min(2, lower_order_nums + 1);
        if (lower_order_final) {
            order = std::min(order, static_cast<int32_t>(timesteps.size()) - step_index);
        }
        last_sample.assign(predictor_sample, predictor_sample + count);
        apply_predictor(predictor_sample, output, count, step_index, order);
        lower_order_nums = std::min(lower_order_nums + 1, 2);
        previous_order = order;
    }
};

} // namespace trtmc::chrono_sdnq

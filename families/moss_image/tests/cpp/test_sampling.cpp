/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/sampling.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kHashMultiplier = 1315423911ULL;
// Ground-truth totals and IEEE-754 float32 bit checksums produced by PyTorch
// MOSSImageScheduler.set_timesteps(steps) across all steps in [1, 1000].
// Cross-checked directly against PyTorch in tests/test_scheduler_parity.py.
constexpr std::size_t kExpectedTotalActiveSteps = 378084;
constexpr uint64_t kExpectedAllStepsBitChecksum = 0x068c55b16b3d25d3ULL;

bool close_to(float actual, float expected, float tol) {
    return std::isfinite(actual) && std::fabs(actual - expected) <= tol;
}

uint32_t float_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

uint64_t step_bit_checksum(const std::vector<float>& schedule) {
    uint64_t chk = 0;
    for (std::size_t i = 0; i + 1 < schedule.size(); ++i) {
        chk = chk * kHashMultiplier + static_cast<uint64_t>(float_bits(schedule[i])) +
              static_cast<uint64_t>(i) + 1ULL;
    }
    return chk;
}

void dump_all_schedules() {
    for (int64_t steps = 1; steps <= 1000; ++steps) {
        const auto schedule = trtmc::moss_image::sigma_schedule(steps);
        std::cout << steps << ' ' << schedule.size();
        for (const float sigma : schedule)
            std::cout << ' ' << std::hex << std::setfill('0') << std::setw(8) << float_bits(sigma);
        std::cout << std::dec << '\n';
    }
}

void expect_invalid_steps(int64_t steps) {
    bool threw = false;
    try {
        (void)trtmc::moss_image::sigma_schedule(steps);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error("sigma_schedule must reject step count " + std::to_string(steps));
}

void check_named_schedules() {
    using trtmc::moss_image::sigma_schedule;

    const auto one = sigma_schedule(1);
    if (one.size() != 2 || !close_to(one[0], 1.0F, 1e-6F) || one[1] != 0.0F)
        throw std::runtime_error("1-step MOSS-Image sigma schedule mismatch");

    const auto fifty = sigma_schedule(50);
    const std::vector<float> expected_50 = {
        1.000F, 0.996F, 0.992F, 0.987F, 0.983F, 0.978F, 0.973F, 0.968F, 0.963F, 0.957F, 0.952F,
        0.946F, 0.939F, 0.933F, 0.926F, 0.919F, 0.912F, 0.905F, 0.897F, 0.888F, 0.880F, 0.871F,
        0.861F, 0.851F, 0.840F, 0.829F, 0.817F, 0.805F, 0.791F, 0.777F, 0.762F, 0.746F, 0.729F,
        0.711F, 0.692F, 0.671F, 0.648F, 0.623F, 0.597F, 0.568F, 0.536F, 0.501F, 0.463F, 0.421F,
        0.373F, 0.321F, 0.261F, 0.193F, 0.115F, 0.024F, 0.000F};
    if (fifty.size() != expected_50.size())
        throw std::runtime_error("50-step MOSS-Image sigma schedule length mismatch");
    for (std::size_t i = 0; i < expected_50.size(); ++i) {
        if (!close_to(fifty[i], expected_50[i], 1e-6F))
            throw std::runtime_error("50-step MOSS-Image snapped sigma mismatch");
    }

    const auto thousand = sigma_schedule(1000);
    if (thousand.size() != 616 || thousand.front() != 1.0F || thousand.back() != 0.0F)
        throw std::runtime_error("1000-step MOSS-Image deduplicated schedule size mismatch");
    const std::vector<float> expected_1000_head = {1.000F, 0.999F, 0.998F, 0.997F,
                                                   0.996F, 0.995F, 0.994F, 0.993F};
    for (std::size_t i = 0; i < expected_1000_head.size(); ++i) {
        if (!close_to(thousand[i], expected_1000_head[i], 1e-6F))
            throw std::runtime_error("1000-step MOSS-Image schedule head mismatch");
    }
    const std::vector<float> expected_1000_tail = {0.043F, 0.039F, 0.034F, 0.029F, 0.024F, 0.000F};
    for (std::size_t i = 0; i < expected_1000_tail.size(); ++i) {
        const std::size_t pos = thousand.size() - expected_1000_tail.size() + i;
        if (!close_to(thousand[pos], expected_1000_tail[i], 1e-6F))
            throw std::runtime_error("1000-step MOSS-Image schedule tail mismatch");
    }
}

void check_pytorch_fixtures() {
    struct ScheduleFixture {
        int64_t steps;
        std::size_t expected_active;
        uint64_t expected_bit_checksum;
    };
    const ScheduleFixture fixtures[] = {
        {1, 1, 0x000000003f800001ULL},      {20, 20, 0x72d7e23c55bbb7a0ULL},
        {50, 50, 0xd62f1ce29cf7dc4eULL},    {822, 556, 0x452d99c3aae0e9e7ULL},
        {907, 586, 0x91300528cbbe7433ULL},  {984, 610, 0xbd44c5c27174d31dULL},
        {992, 613, 0xdb34f91b43db61d7ULL},  {997, 614, 0x9c3e351e6bcd76dbULL},
        {1000, 615, 0xa88659f20ae8963cULL},
    };
    for (const auto& fx : fixtures) {
        const auto actual = trtmc::moss_image::sigma_schedule(fx.steps);
        if (actual.size() != fx.expected_active + 1 || actual.back() != 0.0F ||
            step_bit_checksum(actual) != fx.expected_bit_checksum) {
            throw std::runtime_error("sigma_schedule PyTorch fixture mismatch for step count " +
                                     std::to_string(fx.steps));
        }
    }
}

void check_all_step_counts() {
    std::size_t total_active = 0;
    uint64_t all_steps_bit_checksum = 0;
    for (int64_t steps = 1; steps <= 1000; ++steps) {
        const auto actual = trtmc::moss_image::sigma_schedule(steps);
        if (actual.size() < 2 || actual.front() != 1.0F || actual.back() != 0.0F) {
            throw std::runtime_error("sigma_schedule endpoints invalid for step count " +
                                     std::to_string(steps));
        }
        for (std::size_t i = 1; i < actual.size(); ++i) {
            if (!(actual[i] < actual[i - 1])) {
                throw std::runtime_error("sigma_schedule must strictly decrease for step count " +
                                         std::to_string(steps));
            }
        }
        total_active += actual.size() - 1;
        for (std::size_t i = 0; i + 1 < actual.size(); ++i) {
            all_steps_bit_checksum = all_steps_bit_checksum * kHashMultiplier +
                                     (static_cast<uint64_t>(steps) << 32) +
                                     static_cast<uint64_t>(float_bits(actual[i])) + 1ULL;
        }
    }
    if (total_active != kExpectedTotalActiveSteps)
        throw std::runtime_error("sigma_schedule 1..1000 total active step count mismatch");
    if (all_steps_bit_checksum != kExpectedAllStepsBitChecksum)
        throw std::runtime_error("sigma_schedule 1..1000 PyTorch bit-exact checksum mismatch");
}

void check_rope_and_euler() {
    using namespace trtmc::moss_image;

    const auto sinu = time_sinusoid(1000.0F);
    if (sinu.size() != 256 || !close_to(sinu[0], static_cast<float>(std::cos(1000.0)), 1e-6F) ||
        !close_to(sinu[128], static_cast<float>(std::sin(1000.0)), 1e-6F))
        throw std::runtime_error("time_sinusoid mismatch");

    const auto rope = build_dit_rope(2, 2, 3);
    if (rope.size() != (4 + 3) * 128)
        throw std::runtime_error("build_dit_rope size mismatch");
    // Text token 0 has coords (0, 0, 0, 0) -> sin=0, cos=1 everywhere.
    const std::size_t text0 = 4 * 128;
    for (std::size_t i = 0; i < 64; ++i) {
        if (rope[text0 + i] != 0.0F || rope[text0 + 64 + i] != 1.0F)
            throw std::runtime_error("build_dit_rope text token 0 must be identity");
    }

    std::vector<float> cos_half, sin_half;
    build_text_rope(0, 4, cos_half, sin_half);
    if (cos_half.size() != 4 * 32 || sin_half.size() != 4 * 32)
        throw std::runtime_error("build_text_rope size mismatch");
    for (std::size_t j = 0; j < 32; ++j) {
        if (cos_half[j] != 1.0F || sin_half[j] != 0.0F)
            throw std::runtime_error("build_text_rope pos 0 must be identity");
    }

    if (!close_to(guided_velocity(2.0F, 1.0F, 3.0F), 4.0F, 1e-6F))
        throw std::runtime_error("CFG formula mismatch");
    if (!close_to(next_latent(1.0F, 2.0F, 0.8F, 0.6F), 0.6F, 1e-6F))
        throw std::runtime_error("Euler update mismatch");
}

template <typename Fn>
void expect_overflow(const char* needle, Fn&& fn) {
    try {
        fn();
    } catch (const std::overflow_error& err) {
        if (std::string(err.what()).find(needle) == std::string::npos)
            throw std::runtime_error(std::string("unexpected overflow message: ") + err.what());
        return;
    }
    throw std::runtime_error(std::string("expected std::overflow_error containing: ") + needle);
}

void check_rope_overflow_guards() {
    using namespace trtmc::moss_image;
    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    expect_overflow("spatial dimensions", [&] { (void)build_dit_rope(max_i64, 2, 1); });
    expect_overflow("token count", [&] { (void)build_dit_rope(1, max_i64, 1); });
    expect_overflow("buffer size", [&] { (void)build_dit_rope(1, max_i64 / 128, 2); });

    std::vector<float> cos_half, sin_half;
    expect_overflow("text RoPE", [&] { build_text_rope(max_i64, 2, cos_half, sin_half); });
    expect_overflow("text RoPE", [&] { build_text_rope(0, max_i64 / 32 + 1, cos_half, sin_half); });
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--dump-schedules") {
        dump_all_schedules();
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument("usage: test_moss_image_sampling [--dump-schedules]");

    expect_invalid_steps(-1);
    expect_invalid_steps(0);
    expect_invalid_steps(1001);
    check_named_schedules();
    check_pytorch_fixtures();
    check_all_step_counts();
    check_rope_and_euler();
    check_rope_overflow_guards();
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana/runtime/scheduler.h"

#include <array>
#include <iostream>
int main() {
    using trtmc::sana::FlowDpmScheduler;
    int errors = 0;
    auto check = [&](bool ok) {
        if (!ok)
            ++errors;
    };
    FlowDpmScheduler scheduler(3);
    check(scheduler.timesteps() == std::vector<int32_t>{999, 856, 599});
    std::vector<float> sample{1, -.5F, 2};
    const std::array<std::array<float, 3>, 3> expected{
        {{{.9857108593F, -.5285782218F, 2.0428674221F}},
         {{.9457086325F, -.5714320540F, 2.1142926216F}},
         {{.8257806897F, -.6553816199F, 2.2701990604F}}}};
    for (size_t step = 0; step < 3; ++step) {
        const float i = static_cast<float>(step);
        scheduler.step({.1F + i * .05F, .2F - i * .03F, -.3F + i * .02F}, sample, step);
        check(sample.size() == expected[step].size());
        if (sample.size() == expected[step].size()) {
            for (size_t j = 0; j < sample.size(); ++j)
                check(std::abs(sample[j] - expected[step][j]) < 2e-6F);
        }
    }
    auto rejects = [&](auto fn) {
        bool failed = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            failed = true;
        }
        check(failed);
    };
    rejects([] { FlowDpmScheduler bad(0); });
    rejects([] { FlowDpmScheduler bad(1001); });
    rejects([&] { scheduler.step({0, 0, 0}, sample, 3); });
    FlowDpmScheduler first(2);
    rejects([&] { first.step({0, 0, 0}, sample, 1); });
    if (errors)
        std::cerr << errors << " Sana scheduler checks failed\n";
    return errors ? 1 : 0;
}

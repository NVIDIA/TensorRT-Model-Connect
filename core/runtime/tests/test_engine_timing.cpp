/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/engine_timing.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

bool near(double actual, double expected) {
    return std::fabs(actual - expected) < 1e-9;
}

} // namespace

int main() {
    expect(trtmc::take_engine_timing().empty(), "a new process has no engine timing");

    trtmc::record_engine_timing("decode", 1.5);
    trtmc::record_engine_timing("prefill", 4.0);
    trtmc::record_engine_timing("decode", 2.5);
    auto window = trtmc::take_engine_timing();
    expect(window.size() == 2, "one entry per label");
    if (window.size() == 2) {
        expect(window[0].label == "decode" && window[1].label == "prefill", "sorted by label");
        expect(near(window[0].execute_ms, 4.0) && window[0].launches == 2, "decode summed");
        expect(near(window[1].execute_ms, 4.0) && window[1].launches == 1, "prefill summed");
    }
    expect(trtmc::take_engine_timing().empty(), "taking starts a new window");

    // A live source records its finished launches when the window is taken.
    int drains = 0;
    auto source = std::make_unique<trtmc::EngineTimingSource>([&drains] {
        ++drains;
        trtmc::record_engine_timing("engine", 0.25);
    });
    window = trtmc::take_engine_timing();
    expect(drains == 1, "take drains each live source once");
    expect(window.size() == 1 && near(window[0].execute_ms, 0.25), "drained launch is counted");

    source.reset();
    window = trtmc::take_engine_timing();
    expect(drains == 1, "a destroyed source is no longer drained");
    expect(window.empty(), "nothing left after the source is gone");

    if (failures != 0)
        return EXIT_FAILURE;
    std::cout << "engine timing: ok\n";
    return EXIT_SUCCESS;
}

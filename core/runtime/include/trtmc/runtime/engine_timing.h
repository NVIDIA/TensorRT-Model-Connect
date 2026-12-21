/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace trtmc {

// GPU execution time of TensorRT engine launches. A backend records a CUDA
// event pair on the engine stream around each enqueue or CUDA graph launch;
// the time between the two events is the launch's GPU execution time. It
// excludes host work around the launch, such as input preparation, copies the
// caller issues outside the launch, and synchronization.
struct EngineTiming {
    std::string label;    // module timing label
    double execute_ms{0}; // summed GPU time of this label's launches
    std::uint64_t launches{0};
};

// Waits for every launch still in flight, returns the time per label since the
// previous call (sorted by label), and starts a new window. The window is
// process-wide. Call it between Task calls on the thread that makes them; it
// must not run concurrently with a Task call or with module destruction.
std::vector<EngineTiming> take_engine_timing();

// Backend side: adds one finished launch to the current window.
void record_engine_timing(const std::string& label, double execute_ms);

// Backend side: while it lives, take_engine_timing() calls drain() first so
// that the owner records its finished launches. drain() may call
// record_engine_timing().
class EngineTimingSource {
  public:
    explicit EngineTimingSource(std::function<void()> drain);
    ~EngineTimingSource();
    EngineTimingSource(const EngineTimingSource&) = delete;
    EngineTimingSource& operator=(const EngineTimingSource&) = delete;

  private:
    std::uint64_t id_{0};
};

} // namespace trtmc

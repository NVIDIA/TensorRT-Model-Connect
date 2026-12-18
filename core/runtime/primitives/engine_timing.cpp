/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/engine_timing.h"

#include <map>
#include <mutex>
#include <utility>

namespace trtmc {

namespace {

struct Registry {
    // Two locks: take_engine_timing() holds sources_mutex while a drain
    // records into totals under totals_mutex.
    std::mutex sources_mutex;
    std::map<std::uint64_t, std::function<void()>> sources;
    std::uint64_t next_id{1};
    std::mutex totals_mutex;
    std::map<std::string, EngineTiming> totals;
};

Registry& registry() {
    // Never destroyed: modules may still be released during static destruction.
    static Registry* instance = new Registry();
    return *instance;
}

} // namespace

std::vector<EngineTiming> take_engine_timing() {
    Registry& state = registry();
    {
        std::lock_guard<std::mutex> lock(state.sources_mutex);
        for (auto& [id, drain] : state.sources) {
            (void)id;
            drain();
        }
    }
    std::map<std::string, EngineTiming> totals;
    {
        std::lock_guard<std::mutex> lock(state.totals_mutex);
        totals.swap(state.totals);
    }
    std::vector<EngineTiming> result;
    result.reserve(totals.size());
    for (auto& [label, timing] : totals) {
        (void)label;
        result.push_back(std::move(timing));
    }
    return result;
}

void record_engine_timing(const std::string& label, double execute_ms) {
    Registry& state = registry();
    std::lock_guard<std::mutex> lock(state.totals_mutex);
    EngineTiming& total = state.totals[label];
    total.label = label;
    total.execute_ms += execute_ms;
    ++total.launches;
}

EngineTimingSource::EngineTimingSource(std::function<void()> drain) {
    Registry& state = registry();
    std::lock_guard<std::mutex> lock(state.sources_mutex);
    id_ = state.next_id++;
    state.sources.emplace(id_, std::move(drain));
}

EngineTimingSource::~EngineTimingSource() {
    Registry& state = registry();
    std::lock_guard<std::mutex> lock(state.sources_mutex);
    state.sources.erase(id_);
}

} // namespace trtmc

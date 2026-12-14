/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdexcept>

namespace trtmc::granitemoeshared {

inline void require_live_profiles(bool prefill, bool decode) {
    if (!prefill || !decode)
        throw std::runtime_error("GraniteMoEShared cannot reuse a failed engine context");
}

template <typename Work, typename Drain>
decltype(auto) drain_on_error(Work work, Drain drain) {
    try {
        return work();
    } catch (...) {
        drain();
        throw;
    }
}

} // namespace trtmc::granitemoeshared

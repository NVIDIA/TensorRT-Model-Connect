/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace trtmc::musicflamingo {

template <class Enqueue, class Sync>
void finish_stream(Enqueue enqueue, Sync sync) {
    try {
        enqueue();
    } catch (...) {
        try {
            sync();
        } catch (...) {
            // Keep the original failure when draining the stream also fails.
        }
        throw;
    }
    sync();
}

} // namespace trtmc::musicflamingo

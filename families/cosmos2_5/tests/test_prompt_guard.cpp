/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "prompt_guard.h"

#include <stdexcept>

int main() {
    using trtmc::cosmos2_5::require_safe_label;
    require_safe_label("Safety: Safe\nCategories: None");
    require_safe_label("\nSafety: Controversial\n");
    try {
        require_safe_label("Safety: Unsafe\n");
        throw std::logic_error("Unsafe label was accepted");
    } catch (const std::invalid_argument&) {
    }
    try {
        require_safe_label("unexpected response\nSafety: Safe");
        throw std::logic_error("Malformed safety response was accepted");
    } catch (const std::runtime_error&) {
    }
}

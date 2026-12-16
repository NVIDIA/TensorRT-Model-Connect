/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <stdexcept>

namespace trtmc::vaultgemma {

// An error belongs to the stream shared by both contexts even when only one
// module observed it during synchronization.
template <class Profile>
void require_healthy_profiles(const Profile& prefill, const Profile& decode) {
    if (!prefill.ok() || !decode.ok())
        throw std::runtime_error(
            "VaultGemma cannot reuse the shared stream after a profile failure");
}

} // namespace trtmc::vaultgemma

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <vector>

namespace trtmc::joyimage {

struct SourceImages {
    std::vector<float> conditioner_chw;
    std::vector<float> vae_chw;
};

SourceImages prepare_image(const internal::ImageView& source, int height, int width);

} // namespace trtmc::joyimage

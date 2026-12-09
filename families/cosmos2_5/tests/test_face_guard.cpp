/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "face_guard.h"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
    using trtmc::cosmos2_5::face_detections;
    using trtmc::cosmos2_5::face_priors;
    using trtmc::cosmos2_5::FaceBox;

    const auto grid = face_priors(32, 48);
    if (grid.size() != 64 || grid[0][2] != 16.0F / 48.0F) {
        throw std::logic_error("Unexpected RetinaFace prior layout");
    }
    constexpr std::array priors{FaceBox{0.5F, 0.5F, 0.5F, 0.5F}, FaceBox{0.5F, 0.5F, 0.5F, 0.5F},
                                FaceBox{0.1F, 0.1F, 0.25F, 0.25F}};
    std::array<float, 12> location{};
    constexpr std::array scores{0.05F, 0.95F, 0.2F, 0.8F, 0.3F, 0.7F};
    const auto boxes = face_detections(priors, location, scores, 32, 48);
    if (boxes != std::vector{FaceBox{12.0F, 8.0F, 36.0F, 24.0F}}) {
        throw std::logic_error("RetinaFace confidence or NMS did not match the reference");
    }
    location[0] = std::numeric_limits<float>::infinity();
    try {
        face_detections(priors, location, scores, 32, 48);
    } catch (const std::runtime_error&) {
        return 0;
    }
    throw std::logic_error("Non-finite RetinaFace output was accepted");
}

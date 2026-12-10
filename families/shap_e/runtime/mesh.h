/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/mesh.h"
#include "trtmc/runtime/span.h"

#include <array>

namespace trtmc::shap_e {

inline constexpr int kFieldGrid = 128;
inline constexpr int kPaddedGrid = kFieldGrid + 2;
inline constexpr int kFieldBatch = 16384;
inline constexpr int kPaddedVolume = kPaddedGrid * kPaddedGrid * kPaddedGrid;
using MeshCases = std::array<std::vector<int>, 256>;

internal::TriangleMesh polygonize(Span<const float> padded_field, const MeshCases& cases);

} // namespace trtmc::shap_e

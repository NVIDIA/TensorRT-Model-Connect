/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/config.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace trtmc::internal {

struct TextToMeshRequest {
    std::string_view prompt;
};

struct TriangleMesh {
    std::vector<float> vertices_xyz; // XYZ triplet per vertex, in the family's coordinates.
    std::vector<std::uint32_t> triangle_indices; // Three zero-based vertex indices per triangle.
    std::vector<float> vertex_rgb; // Empty or one linear RGB triplet in [0,1] per vertex.
};

class ITextToMesh {
  public:
    using TaskInterface = ITextToMesh;
    static constexpr std::string_view kTask = "text_to_mesh";
    virtual ~ITextToMesh() = default;
    virtual TriangleMesh run(const TextToMeshRequest&, ConfigView) = 0;
};

} // namespace trtmc::internal

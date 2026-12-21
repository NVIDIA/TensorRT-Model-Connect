/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "mesh.h"

#include <cmath>
#include <stdexcept>

namespace trtmc::shap_e {
namespace {

constexpr std::array<int, 3> strides{kPaddedGrid * kPaddedGrid, kPaddedGrid, 1};

int corner_mask(Span<const float> field, int origin) {
    int mask = 0;
    for (int corner = 0; corner < 8; ++corner) {
        const int offset =
            (corner & 1) * strides[0] + ((corner >> 1) & 1) * strides[1] + (corner >> 2);
        mask |= (field[origin + offset] > 0) << corner;
    }
    return mask;
}

int edge_id(int origin, int local) {
    constexpr std::array<std::array<int, 2>, 3> transverse{
        {{strides[1], strides[2]}, {strides[0], strides[2]}, {strides[0], strides[1]}}};
    const int axis = local / 4;
    return axis * kPaddedVolume + origin + (local & 1) * transverse[axis][0] +
           ((local >> 1) & 1) * transverse[axis][1];
}

std::array<int, 3> coordinates(int cell) {
    return {cell / strides[0], (cell / strides[1]) % kPaddedGrid, cell % kPaddedGrid};
}

void emit_vertex(Span<const float> field, int edge, std::vector<float>& positions) {
    const int axis = edge / kPaddedVolume;
    const int first = edge % kPaddedVolume, second = first + strides[axis];
    const float a = field[first], b = field[second];
    if ((a > 0) == (b > 0))
        throw std::runtime_error("Shap-E marching cubes edge does not cross the isosurface");
    const float t = a / (a - b);
    const auto start = coordinates(first), end = coordinates(second);
    for (int dim = 0; dim < 3; ++dim) {
        const float left = (static_cast<float>(start[dim]) / (kPaddedGrid - 1)) * 2 - 1;
        const float right = (static_cast<float>(end[dim]) / (kPaddedGrid - 1)) * 2 - 1;
        positions.push_back(t * right + (1 - t) * left);
    }
}

} // namespace

internal::TriangleMesh polygonize(Span<const float> field, const MeshCases& cases) {
    if (field.size() != kPaddedVolume)
        throw std::invalid_argument("Shap-E marching cubes requires a padded 128 cubed field");
    std::vector<int32_t> remap(3 * kPaddedVolume, -1);
    internal::TriangleMesh mesh;
    for (int x = 0; x < kPaddedGrid - 1; ++x) {
        for (int y = 0; y < kPaddedGrid - 1; ++y) {
            for (int z = 0; z < kPaddedGrid - 1; ++z) {
                const int origin = x * strides[0] + y * strides[1] + z;
                for (const int local : cases[corner_mask(field, origin)]) {
                    const int edge = edge_id(origin, local);
                    mesh.triangle_indices.push_back(static_cast<uint32_t>(edge));
                    remap[edge] = 0;
                }
            }
        }
    }
    int32_t next_id = 0;
    for (int edge = 0; edge < 3 * kPaddedVolume; ++edge) {
        if (remap[edge] < 0)
            continue;
        emit_vertex(field, edge, mesh.vertices_xyz);
        remap[edge] = next_id++;
    }
    for (auto& index : mesh.triangle_indices)
        index = static_cast<uint32_t>(remap[index]);
    return mesh;
}

} // namespace trtmc::shap_e

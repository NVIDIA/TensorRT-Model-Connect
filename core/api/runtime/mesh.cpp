/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/mesh.h"

#include "api_internal.h"
#include "trtmc/mesh.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <utility>

namespace trtmc::api {
namespace {

struct MeshStorage final : ResultStorage {
    explicit MeshStorage(internal::TriangleMesh value) : mesh(std::move(value)) {}

    internal::TriangleMesh mesh;
};

void validate_mesh(const internal::TriangleMesh& mesh) {
    const auto& xyz = mesh.vertices_xyz;
    const auto& indices = mesh.triangle_indices;
    const auto& rgb = mesh.vertex_rgb;
    if (xyz.size() % 3 || indices.size() % 3 || (!rgb.empty() && rgb.size() != xyz.size()))
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned an invalid triangle mesh layout"};
    if (!std::all_of(xyz.begin(), xyz.end(), [](float v) { return std::isfinite(v); }))
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned nonfinite mesh coordinates"};
    const auto vertex_count = xyz.size() / 3;
    if (!std::all_of(indices.begin(), indices.end(),
                     [vertex_count](uint32_t index) { return index < vertex_count; }))
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned a mesh index outside its vertices"};
    if (!std::all_of(rgb.begin(), rgb.end(), [](float v) { return v >= 0 && v <= 1; }))
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned a mesh color outside [0,1]"};
}

trtmc_status TRTMC_CALL run(trtmc_model* model, const trtmc_text_to_mesh_request_v1* input,
                            const trtmc_config_view_v1* config, trtmc_result** out,
                            trtmc_error** error) noexcept {
    if (out)
        *out = nullptr;
    return guarded(error, [&] {
        require(input && out, "text-to-mesh request and output are required");
        const auto prompt = string_view(input->prompt);
        const ConvertedConfig options(config);
        using Interface = internal::ITextToMesh;
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<Interface>(model, Interface::kTask);
        validate_task_config(model_owner(model), internal::contract_key<Interface>(),
                             options.view());
        auto mesh = family.run({prompt}, options.view());
        validate_mesh(mesh);
        *out = make_result<MeshStorage>(std::move(mesh));
    });
}

trtmc_status TRTMC_CALL result_view(const trtmc_result* result, trtmc_triangle_mesh_view_v1* out,
                                    trtmc_error** error) noexcept {
    if (out)
        *out = {};
    return guarded(error, [&] {
        require(out != nullptr, "triangle mesh view output is required");
        const auto& mesh = require_result<MeshStorage>(result).mesh;
        *out = {{mesh.vertices_xyz.data(), mesh.vertices_xyz.size()},
                mesh.triangle_indices.data(),
                mesh.triangle_indices.size(),
                {mesh.vertex_rgb.data(), mesh.vertex_rgb.size()}};
    });
}

const trtmc_text_to_mesh_api_v1 text_to_mesh_api = {
    {1, 0, sizeof(trtmc_text_to_mesh_api_v1)}, run, result_view};
static_assert(offsetof(trtmc_text_to_mesh_api_v1, header) == 0);

const TaskBinding bindings[] = {
    {internal::ITextToMesh::kTask, 1, 0, &text_to_mesh_api.header},
};

} // namespace

Span<const TaskBinding> mesh_task_bindings() noexcept {
    return bindings;
}

} // namespace trtmc::api

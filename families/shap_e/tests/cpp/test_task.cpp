/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../runtime/mesh.h"
#include "trtmc/trtmc.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace {

void check_polygonize() {
    using namespace trtmc::shap_e;
    MeshCases cases;
    for (int corner = 0; corner < 8; ++corner) {
        const int x = corner & 1, y = (corner >> 1) & 1, z = corner >> 2;
        cases[1 << corner] = {y + 2 * z, 4 + x + 2 * z, 8 + x + 2 * y};
    }
    std::vector<float> field(kPaddedVolume, -1);
    field[(1 * kPaddedGrid + 1) * kPaddedGrid + 1] = 1;
    const auto mesh = polygonize({field.data(), field.size()}, cases);
    if (mesh.vertices_xyz.size() != 18 || mesh.triangle_indices.size() != 24)
        throw std::runtime_error("Shap-E polygonization must share six edges across eight faces");
}

template <class T>
void save(const std::filesystem::path& path, const T* data, std::uint64_t size) {
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    if (size)
        output.write(reinterpret_cast<const char*>(data), size * sizeof(T));
}

void infer(const char* root, const char* bundle, const char* spec, const char* destination) {
    std::ifstream manifest(spec);
    const auto input = nlohmann::json::parse(manifest);
    trtmc::LoadOptions options;
    options.runtime_root = root;
    const auto model = trtmc::Model::load(bundle, options);
    if (model.info().bundle_task != trtmc::TextToMesh::kTask)
        throw std::runtime_error("Shap-E bundle declares the wrong Task");
    const auto task = model.task<trtmc::TextToMesh>();
    const auto result = task.run({input.at("prompt").get<std::string>()},
                                 {{"seed", input.at("seed").get<int64_t>()},
                                  {"guidance_scale", input.at("guidance_scale").get<double>()}});
    const auto view = result.view();
    const std::filesystem::path directory(destination);
    save(directory / "vertices.f32", view.vertices_xyz.data, view.vertices_xyz.size);
    save(directory / "faces.u32", view.triangle_indices, view.triangle_index_count);
    save(directory / "colors.f32", view.vertex_rgb.data, view.vertex_rgb.size);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1)
            check_polygonize();
        else if (argc == 5)
            infer(argv[1], argv[2], argv[3], argv[4]);
        else
            return 2;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

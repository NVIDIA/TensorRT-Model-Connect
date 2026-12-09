/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m2/runtime/pipeline.h"

#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        const auto path = std::filesystem::path(argv[2]) / "libtrtmc_backend_trt.so";
        std::unique_ptr<void, int (*)(void*)> library(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL),
                                                      dlclose);
        if (!library)
            throw std::runtime_error(dlerror());
        auto create =
            reinterpret_cast<trtmc::IBackend* (*)()>(dlsym(library.get(), "trtmc_create_backend"));
        auto destroy = reinterpret_cast<void (*)(trtmc::IBackend*)>(
            dlsym(library.get(), "trtmc_destroy_backend"));
        if (!create || !destroy)
            throw std::runtime_error("missing backend factory");
        std::unique_ptr<trtmc::IBackend, decltype(destroy)> backend(create(), destroy);
        trtmc::minimax_m2::Pipeline model(trtmc::BundleReader(argv[1]), *backend);
        const auto ids = nlohmann::json::parse(argv[3]).get<std::vector<int32_t>>();
        std::filesystem::create_directories(argv[4]);
        const auto destination = std::filesystem::path(argv[4]);
        const auto values = model.logits(ids, [&](int layer, const std::vector<float>& hidden) {
            std::cerr << "completed layer " << layer << '\n';
            if (layer == 0 || layer == 2 || layer == 3 || layer == 15 || layer == 31 ||
                layer == 61) {
                std::ofstream file(destination / ("layer-" + std::to_string(layer) + ".f32"),
                                   std::ios::binary);
                file.write(reinterpret_cast<const char*>(hidden.data()),
                           hidden.size() * sizeof(float));
                if (!file)
                    throw std::runtime_error("cannot write native layer capture");
            }
        });
        std::ofstream file(destination / "logits.f32", std::ios::binary);
        file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        if (!file)
            throw std::runtime_error("cannot write native logits");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

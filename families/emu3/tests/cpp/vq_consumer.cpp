/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/emu3/runtime/preprocess.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/trt_backend.h"

#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: emu3_vq BUNDLE RUNTIME_ROOT REQUESTS");
        auto* handle = dlopen((std::string(argv[2]) + "/libtrtmc_backend_trt.so").c_str(),
                              RTLD_NOW | RTLD_LOCAL);
        if (!handle)
            throw std::runtime_error(dlerror());
        const auto create =
            reinterpret_cast<trtmc::IBackend* (*)()>(dlsym(handle, "trtmc_create_backend"));
        const auto destroy =
            reinterpret_cast<void (*)(trtmc::IBackend*)>(dlsym(handle, "trtmc_destroy_backend"));
        if (!create || !destroy)
            throw std::runtime_error("emu3 VQ backend ABI missing");
        std::unique_ptr<trtmc::IBackend, decltype(destroy)> backend(create(), destroy);
        const trtmc::BundleReader reader(argv[1]);
        const auto plan = reader.read_section("vision.plan");
        auto module = backend->create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error("emu3 VQ plan load failed");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto results = nlohmann::json::array();
        for (const auto& request : requests) {
            std::vector<float> pixels(512 * 512 * 3);
            std::ifstream input(request.at("file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!input)
                throw std::runtime_error("emu3 VQ input is incomplete");
            auto prepared =
                trtmc::emu3::preprocess(pixels.data(), 512, 512, {.5F, .5F, .5F}, {.5F, .5F, .5F});
            trtmc::Tensor value;
            value.data = prepared.data();
            value.shape = {1, 3, 512, 512};
            value.dtype = trtmc::DType::kFloat32;
            const auto outputs = module->forward({{"pixel_values", value}});
            const auto& codes = outputs.at("image_codes");
            if (!codes.data || codes.dtype != trtmc::DType::kInt32 ||
                codes.shape != std::vector<std::int64_t>{64, 64})
                throw std::runtime_error("emu3 VQ output shape or dtype differs");
            const auto* first = static_cast<const std::int32_t*>(codes.data);
            results.push_back(std::vector<std::int32_t>(first, first + 4096));
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

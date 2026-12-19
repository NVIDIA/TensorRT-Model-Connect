/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/runtime/image.h"
#include "families/deepseek_vl_hybrid/tests/cpp/image_io.h"

#include <fstream>
#include <memory>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    int width = 0, height = 0;
    std::unique_ptr<unsigned char, decltype(&deepseek_vl_hybrid_free_rgb)> image(
        deepseek_vl_hybrid_load_rgb(argv[1], &width, &height), deepseek_vl_hybrid_free_rgb);
    if (!image || width <= 0 || height <= 0)
        return 1;
    using namespace trtmc::deepseek_vl_hybrid;
    const auto pixels =
        preprocess({image.get(), static_cast<std::size_t>(width) * height * 3,
                    static_cast<std::uint32_t>(height), static_cast<std::uint32_t>(width), 3,
                    trtmc::internal::ImageFormat::UInt8});
    std::ofstream output(argv[2], std::ios::binary);
    for (const auto* tensor : {&pixels.high, &pixels.low})
        output.write(reinterpret_cast<const char*>(tensor->data()), tensor->size() * sizeof(float));
    output.close();
    return output ? 0 : 1;
}

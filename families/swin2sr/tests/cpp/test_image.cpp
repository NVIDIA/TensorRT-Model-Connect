/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swin2sr/runtime/contract.h"
#include "families/swin2sr/runtime/image.h"

#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Function>
void require_invalid(Function&& fn, const char* message) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

} // namespace

int main() {
    using namespace trtmc::swin2sr;
    for (const auto* malformed : {
             R"({"input_height": 8.5, "input_width": 9})",
             R"({"input_height": 4294967304, "input_width": 9})",
             R"({"input_height": 8, "input_height": 9, "input_width": 9})",
         }) {
        require_invalid([&] { parse_geometry(malformed); }, "invalid geometry was accepted");
    }
    const Geometry geometry = parse_geometry(R"({"input_height": 8, "input_width": 9})");
    const std::vector<trtmc::TensorInfo> input{{"pixel_values", {1, 3, 16, 16}}};
    const std::vector<trtmc::TensorInfo> output_bindings{
        {"reconstruction", {1, 3, 32, 32}, trtmc::DType::kFloat32, false}};
    validate_bindings(input, output_bindings, geometry);
    auto bad = output_bindings;
    bad[0].shape[2] = 31;
    require_invalid([&] { validate_bindings(input, bad, geometry); }, "wrong shape was accepted");
    bad = output_bindings;
    bad[0].dtype = trtmc::DType::kFloat16;
    require_invalid([&] { validate_bindings(input, bad, geometry); }, "wrong dtype was accepted");
    require(geometry.padded_height() == 16 && geometry.padded_width() == 16,
            "padding must advance to the next window, even on an aligned side");

    std::vector<float> rgb(8 * 9 * 3);
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 9; ++col) {
            const auto offset = (row * 9 + col) * 3;
            rgb[offset] = row / 8.0F;
            rgb[offset + 1] = col / 16.0F;
            rgb[offset + 2] = 1.0F;
        }
    const auto padded = prepare_image(rgb.data(), geometry);
    require(padded.size() == 3 * 16 * 16, "padded tensor must be planar RGB");
    require(padded[8 * 16] == 7 / 8.0F && padded[15 * 16] == 0.0F,
            "symmetric bottom extension must repeat the border");
    require(padded[16 * 16 + 9] == 8 / 16.0F && padded[16 * 16 + 15] == 2 / 16.0F,
            "symmetric right extension must repeat the border");
    require(padded[2 * 16 * 16 + 15 * 16 + 15] == 1.0F, "blue plane was rearranged");

    std::vector<float> planes(3 * 32 * 32);
    planes[1] = 1.5F;
    planes[32 * 32 + 1] = 0.25F;
    planes[2 * 32 * 32 + 1] = -0.1F;
    planes[32] = 0.5F;
    const auto output = unpack_image(planes.data(), geometry);
    require(output.height == 16 && output.width == 18,
            "output must be the original size times two");
    require(output.pixels.size() == 16 * 18 * 3, "output buffer must exclude padded pixels");
    require(output.pixels[3] == 1.0F && output.pixels[4] == 0.25F && output.pixels[5] == 0.0F,
            "output must be interleaved RGB with bounded pixels");
    require(output.pixels[18 * 3] == 0.5F, "crop must retain the original padded row stride");
}

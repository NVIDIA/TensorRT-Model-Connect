/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <trtmc/trtmc.hpp>
#include <vector>

namespace {
std::uint32_t dimension(std::string_view text) {
    std::uint32_t value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !value || value > INT32_MAX)
        throw std::invalid_argument("invalid image dimension");
    return value;
}

template <class F>
void expect_error(trtmc_status status, F run) {
    try {
        run();
    } catch (const trtmc::Error& error) {
        if (error.code() == status)
            return;
        throw;
    }
    throw std::runtime_error("BiRefNet accepted an invalid request");
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    try {
        const auto height = dimension(argv[4]);
        const auto width = dimension(argv[5]);
        const auto count = std::uint64_t{height} * width;
        if (count > std::numeric_limits<std::streamsize>::max() / (3 * sizeof(float)))
            throw std::invalid_argument("image exceeds stream limits");
        const auto result = [&] {
            std::vector<float> rgb(count * 3);
            std::ifstream input(argv[3], std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(rgb.data()), rgb.size() * sizeof(float)) ||
                input.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("incorrect RGB fixture size");
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            auto task = model.task<trtmc::ImageToSemanticSegmentation>();
            const trtmc::ImageInput image({rgb.data(), rgb.size()}, height, width);
            const auto first = rgb.front();
            rgb.front() = -1.0F;
            expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({image}); });
            rgb.front() = first;
            expect_error(TRTMC_INVALID_CONFIG, [&] { task.run({image}, {{"unknown", true}}); });
            return task.run({image});
        }();
        const auto view = result.view();
        if (view.height != height || view.width != width || view.pixel_count != count ||
            !view.labels || view.class_ids.size != 2 || view.class_ids.data[0] != 0 ||
            view.class_ids.data[1] != 1 || !view.has_background_label || view.background_label != 0)
            throw std::runtime_error("wrong label map shape or class metadata");
        std::ofstream output(argv[6], std::ios::binary);
        output.write(reinterpret_cast<const char*>(view.labels), count * sizeof(std::int32_t));
        output.close();
        return output ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

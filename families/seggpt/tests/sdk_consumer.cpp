/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <trtmc/perception.hpp>

namespace {

std::uint32_t dimension(std::string_view text) {
    std::uint32_t value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value == 0 ||
        value > 8192)
        throw std::invalid_argument("image dimension must be in [1, 8192]");
    return value;
}

template <class T>
std::vector<T> read(const char* name, std::size_t count) {
    std::vector<T> values(count);
    std::ifstream file(name, std::ios::binary);
    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(count * sizeof(T)));
    if (!file || file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error(std::string("image or mask byte count mismatch: ") + name);
    return values;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 11) {
        std::cerr << "Usage: seggpt_sdk BUNDLE RUNTIME_ROOT TARGET_RGB H W EXEMPLAR_RGB H W "
                     "MASK_I32 OUTPUT_I32\n";
        return 2;
    }
    try {
        const auto height = dimension(argv[4]), width = dimension(argv[5]);
        const auto exemplar_h = dimension(argv[7]), exemplar_w = dimension(argv[8]);
        const auto pixels = static_cast<std::size_t>(height) * width;
        const auto exemplar_pixels = static_cast<std::size_t>(exemplar_h) * exemplar_w;
        const auto target = read<std::uint8_t>(argv[3], pixels * 3);
        const auto exemplar = read<std::uint8_t>(argv[6], exemplar_pixels * 3);
        const auto labels = read<std::int32_t>(argv[9], exemplar_pixels);

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto result = model.task<trtmc::ImageMaskExemplarToSemanticSegmentation>().run(
            {{{target.data(), target.size()}, height, width},
             {{exemplar.data(), exemplar.size()}, exemplar_h, exemplar_w},
             {{labels.data(), labels.size()}, exemplar_h, exemplar_w}});
        const auto view = result.view();
        if (view.height != height || view.width != width || view.pixel_count != pixels ||
            !view.has_background_label || view.background_label != 0)
            throw std::runtime_error(
                "SegGPT did not return an aligned label map with background ID 0");
        std::ofstream output(argv[10], std::ios::binary);
        output.write(reinterpret_cast<const char*>(view.labels),
                     static_cast<std::streamsize>(pixels * sizeof(std::int32_t)));
        output.close();
        if (!output)
            throw std::runtime_error("could not write the segmentation");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

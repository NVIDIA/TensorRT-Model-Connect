/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for Kandinsky ImageSR 2.0 E2E validation.
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <trtmc/image.hpp>
#include <unistd.h>
#include <vector>

namespace {

void write_regular_fd(int fd, const void* data, std::size_t nbytes) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
        throw std::runtime_error("output descriptor is not a regular file");
    const auto* ptr = static_cast<const std::uint8_t*>(data);
    std::size_t done = 0;
    while (done < nbytes) {
        const ssize_t n = ::write(fd, ptr + done, nbytes - done);
        if (n <= 0)
            throw std::runtime_error("failed writing output descriptor");
        done += static_cast<std::size_t>(n);
    }
}

std::vector<std::uint8_t> read_raw_file(const std::string& path, std::size_t expected) {
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0)
        throw std::runtime_error("failed to open raw RGB input: " + path);
    struct Guard {
        int fd;
        ~Guard() noexcept {
            if (fd >= 0)
                (void)::close(fd);
        }
    } guard{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<std::size_t>(st.st_size) != expected) {
        throw std::runtime_error("raw RGB input size mismatch or non-regular file");
    }
    std::vector<std::uint8_t> buf(expected);
    std::size_t done = 0;
    while (done < expected) {
        const ssize_t n = ::read(fd, buf.data() + done, expected - done);
        if (n <= 0)
            throw std::runtime_error("failed reading raw RGB input");
        done += static_cast<std::size_t>(n);
    }
    return buf;
}

std::int64_t parse_i64(const char* raw, std::int64_t lo, std::int64_t hi) {
    const std::string s(raw);
    std::size_t idx = 0;
    const auto v = std::stoll(s, &idx);
    if (idx != s.size() || v < lo || v > hi)
        throw std::invalid_argument("integer argument out of range: " + s);
    return v;
}

double parse_f64(const char* raw) {
    const std::string s(raw);
    std::size_t idx = 0;
    const double v = std::stod(s, &idx);
    if (idx != s.size() || !std::isfinite(v))
        throw std::invalid_argument("float argument invalid: " + s);
    return v;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 10) {
        std::cerr << "usage: test_kandinsky_imagesr_sdk_cpp <bundle> <runtime_root> "
                     "<raw_rgb_u8> <height> <width> <upscale_factor> <creativity> "
                     "<overlap> <out_fd>\n";
        return 2;
    }
    try {
        const std::string bundle_path = argv[1];
        const std::string runtime_root = argv[2];
        const std::string raw_path = argv[3];
        const auto height = static_cast<std::uint32_t>(parse_i64(argv[4], 1, 16384));
        const auto width = static_cast<std::uint32_t>(parse_i64(argv[5], 1, 16384));
        const auto upscale_factor = parse_i64(argv[6], 1, 16);
        const auto creativity = parse_i64(argv[7], 0, 8);
        const double overlap = parse_f64(argv[8]);
        const int out_fd = static_cast<int>(parse_i64(argv[9], 3, 1024));

        const auto raw_u8 = read_raw_file(raw_path, static_cast<std::size_t>(height) *
                                                        static_cast<std::size_t>(width) * 3U);
        std::vector<float> rgb_f32(raw_u8.size());
        for (std::size_t i = 0; i < raw_u8.size(); ++i)
            rgb_f32[i] = static_cast<float>(raw_u8[i]) / 255.0F;

        auto result = [&]() {
            trtmc::LoadOptions load_opts;
            load_opts.runtime_root = runtime_root;
            auto model = trtmc::Model::load(bundle_path, load_opts);
            auto task = model.task<trtmc::ImagesTextToImageEdit>();

            const auto fields = task.config_fields();
            if (fields.size() != 4)
                throw std::runtime_error("unexpected config_fields count");

            trtmc::Config cfg;
            cfg.add("upscale_factor", upscale_factor);
            cfg.add("creativity", creativity);
            cfg.add("overlap", overlap);

            trtmc::ImagesTextToImageEditRequest req;
            req.images.emplace_back(trtmc::Span<const float>{rgb_f32.data(), rgb_f32.size()},
                                    height, width);
            return task.run(req, cfg);
        }();

        const auto expected_h = static_cast<std::uint32_t>(height * upscale_factor);
        const auto expected_w = static_cast<std::uint32_t>(width * upscale_factor);
        if (result.height() != expected_h || result.width() != expected_w ||
            result.channels() != 3 ||
            result.pixels().size() !=
                static_cast<std::size_t>(expected_h) * static_cast<std::size_t>(expected_w) * 3U) {
            throw std::runtime_error("SDK output dimensions mismatch");
        }
        for (float v : result.pixels()) {
            if (!std::isfinite(v) || v < 0.0F || v > 1.0F)
                throw std::runtime_error("SDK output pixel violates finite [0, 1] contract");
        }
        write_regular_fd(out_fd, result.pixels().data(), result.pixels().size() * sizeof(float));
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "test_kandinsky_imagesr_sdk_cpp error: " << ex.what() << "\n";
        return 1;
    }
}

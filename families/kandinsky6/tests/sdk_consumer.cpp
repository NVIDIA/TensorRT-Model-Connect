/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for Kandinsky 6 E2E.
// Supports both trtmc::TextToAudioVideo and trtmc::InitialImageTextToAudioVideo,
// releases trtmc::Model before reading trtmc::AudioVideoGenerationResult, and writes float32 media.
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <trtmc/video.hpp>
#include <unistd.h>
#include <vector>

namespace {

void write_regular_fd(int fd, const void* data, std::size_t nbytes) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
        throw std::runtime_error("Inherited output descriptor is not a regular file");
    const auto* ptr = static_cast<const std::uint8_t*>(data);
    std::size_t done = 0;
    while (done < nbytes) {
        const ssize_t n = ::write(fd, ptr + done, nbytes - done);
        if (n <= 0)
            throw std::runtime_error("Failed writing inherited output descriptor");
        done += static_cast<std::size_t>(n);
    }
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

std::vector<std::uint8_t> read_raw_rgb(const std::string& path, std::size_t expected) {
    int flags = O_RDONLY | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0)
        throw std::runtime_error("failed to open regular raw RGB image: " + path);
    struct FdGuard {
        int fd;
        ~FdGuard() noexcept {
            if (fd >= 0)
                (void)::close(fd);
        }
    } guard{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<std::size_t>(st.st_size) != expected) {
        throw std::runtime_error("raw RGB image size mismatch or non-regular file: " + path);
    }
    std::vector<std::uint8_t> out(expected);
    std::size_t done = 0;
    while (done < expected) {
        const ssize_t n = ::read(fd, out.data() + done, expected - done);
        if (n <= 0)
            throw std::runtime_error("failed to read raw RGB image");
        done += static_cast<std::size_t>(n);
    }
    std::uint8_t extra = 0;
    if (::read(fd, &extra, 1) != 0)
        throw std::runtime_error("raw RGB image grew during read");
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 13) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT PROMPT IMAGE_RAW_U8 IMG_H IMG_W SEED STEPS GUIDANCE FPS "
                     "VIDEO_FD AUDIO_FD\n";
        return 2;
    }
    try {
        const std::string bundle(argv[1]);
        const std::string runtime_root(argv[2]);
        const std::string prompt(argv[3]);
        const std::string image_path(argv[4]);
        const auto img_h = parse_i64(argv[5], 0, 8192);
        const auto img_w = parse_i64(argv[6], 0, 8192);
        const auto seed = parse_i64(argv[7], 0, 4294967295LL);
        const auto steps = parse_i64(argv[8], 1, 1000);
        const double guidance = parse_f64(argv[9]);
        const double fps = parse_f64(argv[10]);
        const auto v_fd = static_cast<int>(parse_i64(argv[11], 3, 1048576));
        const auto a_fd = static_cast<int>(parse_i64(argv[12], 3, 1048576));
        if (guidance < 0.0 || !(fps > 0.0 && fps <= 240.0) || v_fd == a_fd)
            throw std::invalid_argument("guidance, fps, or output fds invalid");

        const bool use_image = (image_path != "-");
        std::string task_name;
        auto av = [&]() -> trtmc::AudioVideoGenerationResult {
            trtmc::LoadOptions opts;
            opts.runtime_root = runtime_root;
            auto model = trtmc::Model::load(bundle, opts);
            trtmc::Config cfg;
            cfg.add("seed", seed);
            cfg.add("num_steps", steps);
            cfg.add("guidance_scale", guidance);
            cfg.add("fps", fps);
            if (use_image) {
                task_name = std::string(trtmc::InitialImageTextToAudioVideo::kTask);
                if (img_h <= 0 || img_w <= 0)
                    throw std::invalid_argument("positive image dimensions required");
                auto raw = read_raw_rgb(image_path, static_cast<std::size_t>(img_h * img_w * 3));
                const auto task = model.task<trtmc::InitialImageTextToAudioVideo>();
                if (task.config_fields().size() != 5)
                    throw std::runtime_error("expected 5 Config fields");
                return task.run(
                    {trtmc::ImageInput({raw.data(), raw.size()}, static_cast<std::uint32_t>(img_h),
                                       static_cast<std::uint32_t>(img_w)),
                     prompt},
                    cfg);
            }
            task_name = std::string(trtmc::TextToAudioVideo::kTask);
            const auto task = model.task<trtmc::TextToAudioVideo>();
            if (task.config_fields().size() != 5)
                throw std::runtime_error("expected 5 Config fields");
            return task.run({prompt}, cfg);
        }();

        const auto frames = av.frames();
        const auto ts = av.timestamps_seconds();
        const auto audio = av.audio();
        const auto sample_rate = audio.sample_rate.value_or(0);
        if (frames.empty() || ts.size() != frames.size() ||
            av.video_view().conditioned_prefix_frames != 0 || av.audio_start_seconds() != 0.0 ||
            audio.channels != 1 || sample_rate != 44100 || audio.samples.empty()) {
            throw std::runtime_error("C++ AudioVideoGenerationResult contract mismatch");
        }

        for (std::size_t i = 0; i < frames.size(); ++i) {
            const auto& fr = frames[i];
            if (fr.channels != 3 || fr.height != frames[0].height || fr.width != frames[0].width ||
                fr.pixel_count != static_cast<std::size_t>(fr.height) * fr.width * 3 ||
                !fr.pixels || !std::isfinite(ts[i]) ||
                std::fabs(ts[i] - static_cast<double>(i) / fps) > 1e-12) {
                throw std::runtime_error("frame metadata mismatch");
            }
            for (std::size_t k = 0; k < fr.pixel_count; ++k) {
                if (!(fr.pixels[k] >= 0.0F && fr.pixels[k] <= 1.0F))
                    throw std::runtime_error("pixel outside [0, 1]");
            }
            write_regular_fd(v_fd, fr.pixels, fr.pixel_count * sizeof(float));
        }
        for (const float s : audio.samples) {
            if (!(s >= -1.0F && s <= 1.0F))
                throw std::runtime_error("audio sample outside [-1, 1]");
        }
        write_regular_fd(a_fd, audio.samples.data(), audio.samples.size() * sizeof(float));

        std::cout << "{\"task\":\"" << task_name << "\",\"frames\":" << frames.size()
                  << ",\"height\":" << frames[0].height << ",\"width\":" << frames[0].width
                  << ",\"audio_samples\":" << audio.samples.size()
                  << ",\"sample_rate\":" << sample_rate << "}\n";
        std::cout.flush();
        return std::cout ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}

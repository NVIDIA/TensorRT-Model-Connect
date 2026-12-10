/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for edgetam_video E2E validation.
// Passes Float32 [0, 1] RGB frames with monotonic timestamps, runs the typed
// C++ tracking API, closes session and model handles before inspecting owned
// results, writes float32 logits, and prints a JSON summary.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <trtmc/tracking.hpp>
#include <vector>

namespace {

std::vector<std::uint8_t> read_bytes(const std::string& path, std::size_t expected) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || static_cast<std::size_t>(in.tellg()) != expected)
        throw std::runtime_error("input byte count mismatch: " + path);
    std::vector<std::uint8_t> buf(expected);
    in.seekg(0);
    if (expected > 0)
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expected));
    if (!in)
        throw std::runtime_error("failed reading: " + path);
    return buf;
}

std::vector<float> split_floats(const std::string& s, std::size_t count) {
    std::vector<float> vals;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        vals.push_back(std::stof(tok));
    if (vals.size() != count)
        throw std::invalid_argument("unexpected coordinate count in: " + s);
    return vals;
}

std::uint32_t parse_bounded_u32(const std::string& s, std::uint32_t max_val, const char* what) {
    if (s.empty() || s[0] == '-' || s[0] == '+')
        throw std::invalid_argument(std::string("invalid ") + what);
    std::size_t idx = 0;
    const unsigned long v = std::stoul(s, &idx, 10);
    if (idx != s.size() || v == 0UL || v > static_cast<unsigned long>(max_val))
        throw std::invalid_argument(std::string("out-of-range ") + what);
    return static_cast<std::uint32_t>(v);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[3]) == "load_only") {
        try {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            const auto model = trtmc::Model::load(argv[1], options);
            (void)model;
            std::cout << "{\"consumer\":\"cpp\",\"loaded\":true}\n";
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << "SDK C++ consumer load_only error: " << ex.what() << '\n';
            return 1;
        }
    }
    if (argc != 9 && argc != 10) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT (load_only | FRAMES_RAW NUM_FRAMES H W MODE PROMPT "
                     "[--float32])\n";
        return 2;
    }
    try {
        const bool use_float32 = (argc == 10 && std::string(argv[9]) == "--float32");
        if (argc == 10 && !use_float32)
            throw std::invalid_argument("unexpected optional flag: " + std::string(argv[9]));

        const auto num_frames = parse_bounded_u32(argv[4], 1024U, "num_frames");
        const auto height = parse_bounded_u32(argv[5], 4096U, "height");
        const auto width = parse_bounded_u32(argv[6], 4096U, "width");
        const std::string mode = argv[7];
        const std::string prompt_arg = argv[8];
        const std::size_t area = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
        const std::size_t frame_elems = area * 3U;
        const std::size_t elem_size = use_float32 ? sizeof(float) : sizeof(std::uint8_t);
        if (area / static_cast<std::size_t>(height) != static_cast<std::size_t>(width) ||
            frame_elems / 3U != area ||
            static_cast<std::size_t>(num_frames) > ((512ULL << 20) / elem_size) / frame_elems ||
            static_cast<std::size_t>(num_frames) >
                (std::numeric_limits<std::size_t>::max() / sizeof(float)) / frame_elems)
            throw std::invalid_argument("clip byte count exceeds 512 MiB test limit");
        const std::size_t total_elems = static_cast<std::size_t>(num_frames) * frame_elems;

        std::vector<std::uint8_t> raw_u8;
        std::vector<float> float_pixels;
        if (use_float32) {
            const auto raw_bytes = read_bytes(argv[3], total_elems * sizeof(float));
            float_pixels.resize(total_elems);
            std::memcpy(float_pixels.data(), raw_bytes.data(), raw_bytes.size());
        } else {
            raw_u8 = read_bytes(argv[3], total_elems);
        }

        std::vector<double> timestamps(num_frames);
        for (std::uint32_t i = 0; i < num_frames; ++i)
            timestamps[i] = static_cast<double>(i) / 30.0;

        std::vector<trtmc::TrackClipResult> collected;
        {
            trtmc::VideoInput clip;
            clip.timestamps_seconds = timestamps;
            for (std::uint32_t i = 0; i < num_frames; ++i) {
                if (use_float32) {
                    clip.frames.emplace_back(
                        trtmc::Span<const float>{float_pixels.data() +
                                                     static_cast<std::size_t>(i) * frame_elems,
                                                 frame_elems},
                        height, width, 3U);
                } else {
                    clip.frames.emplace_back(
                        trtmc::Span<const std::uint8_t>{
                            raw_u8.data() + static_cast<std::size_t>(i) * frame_elems, frame_elems},
                        height, width, 3U);
                }
            }

            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);

            auto started = [&]() -> trtmc::MaskTrackingStart {
                if (mode == "point") {
                    const auto xy = split_floats(prompt_arg, 2U);
                    const trtmc::PointPrompt pt{{xy[0], xy[1]}, true};
                    return model.task<trtmc::FramesPointsToMaskTracks>().create(
                        clip, {0, 1, {&pt, 1}, trtmc::PointUpdate::Replace});
                }
                if (mode == "box") {
                    const auto b = split_floats(prompt_arg, 4U);
                    return model.task<trtmc::FramesBoxToMaskTracks>().create(
                        clip, {0, 1, {b[0], b[1], b[2], b[3]}, {}});
                }
                if (mode == "mask") {
                    const auto m = read_bytes(prompt_arg, area);
                    return model.task<trtmc::FramesMaskToMaskTracks>().create(
                        clip, {0, 1, {m.data(), m.size()}, height, width});
                }
                throw std::invalid_argument("unknown mode: " + mode);
            }();

            raw_u8.clear();
            raw_u8.shrink_to_fit();
            float_pixels.clear();
            float_pixels.shrink_to_fit();

            auto prop =
                started.session.propagate({0, num_frames, trtmc::PropagationDirection::Forward});
            collected.reserve(num_frames);
            while (auto step = prop.next()) {
                if (collected.size() >= num_frames)
                    throw std::runtime_error("propagation emitted more frames than requested");
                collected.push_back(std::move(*step));
            }
            prop.close();
            started.session.close();
        }

        if (collected.size() != num_frames)
            throw std::runtime_error("unexpected propagated frame count");

        std::vector<float> all_logits(static_cast<std::size_t>(num_frames) * area);
        std::cout << "{\"consumer\":\"cpp\",\"scores\":[";
        std::cout.precision(std::numeric_limits<float>::max_digits10);
        for (std::uint32_t i = 0; i < num_frames; ++i) {
            const auto view = collected[i].view();
            if (view.frame_count != 1U)
                throw std::runtime_error("expected single-frame step view");
            const auto& fv = view.frames[0];
            if (fv.frame_index != i || fv.height != height || fv.width != width ||
                fv.object_ids.size != 1U || fv.object_ids.data[0] != 1 ||
                fv.element_type != TRTMC_TRACK_FLOAT32 || fv.mask_kind != TRTMC_MASK_LOGITS ||
                fv.mask_byte_size != area * sizeof(float) || fv.tracker_score_count != 1U ||
                !std::isfinite(fv.tracker_scores[0]))
                throw std::runtime_error("track frame view violated contract");
            std::memcpy(all_logits.data() + static_cast<std::size_t>(i) * area, fv.masks,
                        area * sizeof(float));
            std::cout << (i ? "," : "") << fv.tracker_scores[0];
        }
        std::cout << "]}\n";
        std::cout.write(reinterpret_cast<const char*>(all_logits.data()),
                        static_cast<std::streamsize>(all_logits.size() * sizeof(float)));
        if (!std::cout.flush())
            throw std::runtime_error("failed writing C++ SDK output to stdout");
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for the cosmos3 family (text_to_video). */
#include "sdk_video_check.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT PROMPT\n";
        return 2;
    }
    try {
        auto result = [&] {
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);
            auto task = model.task<trtmc::TextToVideo>();

            bool threw = false;
            try {
                task.run(trtmc::TextToVideoRequest{""});
            } catch (const trtmc::Error& error) {
                threw = error.code() == TRTMC_INVALID_ARGUMENT;
            }
            if (!threw)
                throw std::runtime_error("expected empty prompt to fail");

            trtmc::Config bad_cfg;
            bad_cfg.add("unknown_option", std::int64_t{1});
            threw = false;
            try {
                task.run(trtmc::TextToVideoRequest{argv[3]}, bad_cfg);
            } catch (const trtmc::Error& error) {
                threw = error.code() == TRTMC_INVALID_CONFIG;
            }
            if (!threw)
                throw std::runtime_error("expected unknown config to fail");

            return task.run(trtmc::TextToVideoRequest{argv[3]});
        }();
        const auto frames = result.frames();
        const auto times = result.timestamps_seconds();
        return report_video(frames.data(), frames.size(), times.data(), times.size());
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

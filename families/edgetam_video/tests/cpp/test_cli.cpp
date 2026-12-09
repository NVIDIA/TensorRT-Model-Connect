/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/internal/cli.h"

#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <unistd.h>

namespace {

struct Captured {
    std::string out;
    std::string err;
};

void write_out(void* ctx, const char* data, std::size_t size) {
    static_cast<Captured*>(ctx)->out.append(data, size);
}

void write_err(void* ctx, const char* data, std::size_t size) {
    static_cast<Captured*>(ctx)->err.append(data, size);
}

void expect_fail(const char* handler, const std::string& json_str, const std::string& substr) {
    Captured cap;
    const int rc =
        trtmc_family_cli_v1(handler, json_str.c_str(), "/tmp", &cap, write_out, write_err);
    if (rc == 0 || cap.err.find(substr) == std::string::npos) {
        std::cerr << "Expected failure containing '" << substr << "', got rc=" << rc
                  << " err=" << cap.err << '\n';
        std::exit(1);
    }
}

} // namespace

int main() {
    Captured cap;
    if (trtmc_family_cli_v1("track", "{}", "/tmp", &cap, write_out, nullptr) == 0)
        return 1;
    if (trtmc_family_cli_v1(nullptr, "{}", "/tmp", &cap, write_out, write_err) == 0)
        return 1;
    expect_fail("unknown_cmd", "{}", "unknown edgetam_video command");
    expect_fail("track", "{\"bundle\":\"a\",\"bundle\":\"b\"}", "duplicate JSON key");
    expect_fail("track", "{\"bundle\":\"/nonexistent/edgetam.bundle\",\"frames\":[\"a.png\"]}",
                "Error:");

    // Create a private subdirectory inside the current test build working directory via mkdtemp,
    // and clean up only the two named files via unlinkat + rmdir (no recursive deletion).
    char tmpl[] = "./edgetam_cli_XXXXXX";
    const char* created_dir = ::mkdtemp(tmpl);
    if (created_dir == nullptr) {
        std::cerr << "mkdtemp failed\n";
        return 1;
    }
    const int dirfd = ::open(created_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dirfd < 0) {
        (void)::rmdir(created_dir);
        return 1;
    }
    struct ScopedFixtureCleanup {
        int dfd;
        std::string dir_name;
        ~ScopedFixtureCleanup() {
            (void)::unlinkat(dfd, "minimal.bundle", 0);
            (void)::unlinkat(dfd, "huge_header.png", 0);
            (void)::close(dfd);
            (void)::rmdir(dir_name.c_str());
        }
    } cleanup{dirfd, created_dir};

    const std::filesystem::path dir(created_dir);
    const auto bundle_path = dir / "minimal.bundle";
    {
        const std::string hdr =
            "{\"format\":1,\"family\":\"edgetam_video\",\"task\":"
            "\"frames_points_to_mask_tracks\",\"backend\":\"trt\",\"sections\":{}}";
        const std::uint64_t len = hdr.size();
        std::ofstream out(bundle_path, std::ios::binary | std::ios::trunc);
        out.write("BUNDLE\x01\x00", 8);
        for (int b = 0; b < 8; ++b) {
            const char byte = static_cast<char>((len >> (8 * b)) & 0xFFU);
            out.write(&byte, 1);
        }
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    }
    const auto huge_png = dir / "huge_header.png";
    {
        // Valid PNG signature + IHDR chunk declaring width=20000 (0x00004E20), height=1 + IDAT
        // chunk header so stbi_info_from_memory parses dimensions cleanly.
        const unsigned char png_hdr[] = {
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D,
            'I',  'H',  'D',  'R',  0x00, 0x00, 0x4E, 0x20, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 'I',  'D',  'A',  'T',  0x00, 0x00, 0x00, 0x00,
        };
        std::ofstream out(huge_png, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(png_hdr), sizeof(png_hdr));
    }

    const nlohmann::json bad_prompt_req = {
        {"bundle", bundle_path.string()},
        {"frames", {"/nonexistent/unreadable_frame.png"}},
        {"prompt_frame", 1},
        {"points", {"10,10,1"}},
    };
    expect_fail("track", bad_prompt_req.dump(), "--prompt-frame is outside [0, num_frames)");

    const nlohmann::json req = {
        {"bundle", bundle_path.string()},
        {"frames", {huge_png.string()}},
        {"points", {"10,10,1"}},
    };
    expect_fail("track", req.dump(), "dimensions exceed runtime limit");
    return 0;
}

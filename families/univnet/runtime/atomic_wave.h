/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace trtmc::univnet {

template <typename Writer>
void write_atomic_wave(const std::filesystem::path& destination,
                       const std::array<std::filesystem::path, 2>& sources, const Writer& write) {
    namespace fs = std::filesystem;
    const auto parent = destination.has_parent_path() ? destination.parent_path() : fs::path(".");
    const auto filename = destination.filename().string();
    const int parent_fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (parent_fd < 0)
        throw std::runtime_error("Cannot open the UnivNet waveform directory");

    std::string private_name;
    int private_fd = -1, file_fd = -1;
    FILE* stream = nullptr;
    const auto cleanup = [&] {
        if (stream)
            std::fclose(stream);
        if (file_fd >= 0)
            close(file_fd);
        if (private_fd >= 0) {
            unlinkat(private_fd, "waveform", 0);
            close(private_fd);
        }
        if (!private_name.empty())
            unlinkat(parent_fd, private_name.c_str(), AT_REMOVEDIR);
        close(parent_fd);
    };

    try {
        auto staging = (parent / ".univnet-wave-XXXXXX").string();
        if (!mkdtemp(staging.data()))
            throw std::runtime_error("Cannot stage the UnivNet waveform");
        private_name = fs::path(staging).filename().string();
        private_fd = openat(parent_fd, private_name.c_str(),
                            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        struct stat private_info{};
        if (private_fd < 0 || fstat(private_fd, &private_info) != 0 ||
            private_info.st_uid != geteuid() || (private_info.st_mode & (S_IRWXG | S_IRWXO)) != 0)
            throw std::runtime_error("Cannot open the private UnivNet waveform staging directory");
        file_fd = openat(private_fd, "waveform",
                         O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR);
        if (file_fd < 0 || !(stream = fdopen(file_fd, "wb")))
            throw std::runtime_error("Cannot open the staged UnivNet waveform");
        file_fd = -1;
        write(stream);
        const bool failed = std::ferror(stream) != 0;
        const int closed = std::fclose(stream);
        stream = nullptr;
        if (failed || closed != 0)
            throw std::runtime_error("Failed writing UnivNet output WAV");

        struct stat target{};
        if (fstatat(parent_fd, filename.c_str(), &target, AT_SYMLINK_NOFOLLOW) == 0) {
            if (!S_ISREG(target.st_mode))
                throw std::invalid_argument("UnivNet output must be a regular file");
            for (const auto& source : sources) {
                struct stat input{};
                if (stat(source.c_str(), &input) != 0)
                    throw std::runtime_error("Cannot verify the UnivNet input file identity");
                if (input.st_dev == target.st_dev && input.st_ino == target.st_ino)
                    throw std::invalid_argument("UnivNet output must be distinct from its inputs");
            }
        } else if (errno != ENOENT) {
            throw std::runtime_error("Cannot verify the UnivNet waveform destination");
        }
        // Both descriptors pin their directories. Rename replaces the directory
        // entry atomically and never follows a symlink substituted at the target.
        if (renameat(private_fd, "waveform", parent_fd, filename.c_str()) != 0)
            throw std::runtime_error("Cannot publish the UnivNet output WAV");
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

} // namespace trtmc::univnet

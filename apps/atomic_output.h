/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace trtmc::app {
namespace detail {

// Unbuffered writes retain the descriptor created exclusively for this output.
class AtomicOutputBuffer final : public std::streambuf {
  public:
    explicit AtomicOutputBuffer(int fd) : fd_(fd) {}

  protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        std::streamsize written = 0;
        while (written < count) {
            const auto result =
                ::write(fd_, data + written, static_cast<std::size_t>(count - written));
            if (result < 0 && errno == EINTR)
                continue;
            if (result <= 0)
                break;
            written += result;
        }
        return written;
    }
    int_type overflow(int_type value) override {
        if (traits_type::eq_int_type(value, traits_type::eof()))
            return traits_type::not_eof(value);
        const char byte = traits_type::to_char_type(value);
        return xsputn(&byte, 1) == 1 ? value : traits_type::eof();
    }

  private:
    int fd_;
};

} // namespace detail

// Publish only after the writer returns and the staged file closes successfully.
template <typename Writer>
void write_atomic_output(const std::string& path, const std::string& description,
                         const Writer& write) {
    namespace fs = std::filesystem;
    std::error_code error;
    const auto status = fs::symlink_status(path, error);
    const auto message = "unable to write " + description + ": " + path;
    if ((error && error != std::errc::no_such_file_or_directory) ||
        (fs::exists(status) && !fs::is_regular_file(status)))
        throw std::runtime_error(message);
    const fs::path destination(path);
    const auto parent = destination.has_parent_path() ? destination.parent_path() : fs::path(".");
    const auto filename = destination.filename().string();
    // A valid destination may already use the full NAME_MAX.
    std::string temporary = (parent / ".trtmc-XXXXXX").string();
    std::string temporary_name;
    const int parent_fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (parent_fd < 0)
        throw std::runtime_error(message);
    int directory_fd = -1, fd = -1;
    auto cleanup = [&] {
        if (fd >= 0)
            close(fd);
        if (directory_fd >= 0) {
            unlinkat(directory_fd, "output", 0);
            close(directory_fd);
        }
        if (!temporary_name.empty())
            unlinkat(parent_fd, temporary_name.c_str(), AT_REMOVEDIR);
        close(parent_fd);
    };
    try {
        if (!mkdtemp(temporary.data()))
            throw std::runtime_error(message);
        temporary_name = fs::path(temporary).filename().string();
        directory_fd = openat(parent_fd, temporary_name.c_str(),
                              O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        struct stat info{};
        if (directory_fd < 0 || fstat(directory_fd, &info) != 0 || info.st_uid != geteuid() ||
            (info.st_mode & (S_IRWXG | S_IRWXO)) != 0)
            throw std::runtime_error(message);
        fd = openat(directory_fd, "output", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                    S_IRUSR | S_IWUSR);
        if (fd < 0)
            throw std::runtime_error(message);
        detail::AtomicOutputBuffer buffer(fd);
        std::ostream output(&buffer);
        write(output);
        output.flush();
        const int closed = close(fd);
        fd = -1;
        if (!output || closed != 0)
            throw std::runtime_error(message);
        // The private directory and both directory descriptors preserve the
        // source identity even when its public directory entry is replaced.
        if (renameat(directory_fd, "output", parent_fd, filename.c_str()) != 0)
            throw std::runtime_error(message);
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}
} // namespace trtmc::app

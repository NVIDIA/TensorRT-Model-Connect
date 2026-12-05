/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/qwen4_moe/runtime/lexical_table.h"

#include "families/qwen4_moe/runtime/json_util.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <ostream>
#include <random>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace trtmc::qwen4_moe {
namespace fs = std::filesystem;

namespace {

class FdOutBuf final : public std::streambuf {
  public:
    explicit FdOutBuf(int fd) : fd_(fd) {}

  protected:
    int_type overflow(int_type ch) override {
        if (ch == traits_type::eof())
            return traits_type::not_eof(ch);
        const char c = traits_type::to_char_type(ch);
        return write_all(&c, 1) ? ch : traits_type::eof();
    }

    std::streamsize xsputn(const char* s, std::streamsize count) override {
        if (count <= 0)
            return 0;
        return write_all(s, static_cast<std::size_t>(count)) ? count : 0;
    }

  private:
    bool write_all(const char* data, std::size_t len) {
        std::size_t done = 0;
        while (done < len) {
            const ssize_t n = ::write(fd_, data + done, len - done);
            if (n < 0) {
                if (errno == EINTR)
                    continue;
                return false;
            }
            done += static_cast<std::size_t>(n);
        }
        return true;
    }

    int fd_;
};

void pread_exact(int fd, void* dst, std::size_t len, std::uint64_t offset) {
    auto* out = static_cast<char*>(dst);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, out + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("Failed to read Qwen4-MoE BF16 lexical table row");
        }
        if (n == 0)
            throw std::runtime_error("Unexpected EOF reading Qwen4-MoE BF16 lexical table row");
        done += static_cast<std::size_t>(n);
    }
}

void validate_parent_dir_fd(int dir_fd) {
    struct stat st{};
    if (::fstat(dir_fd, &st) != 0 || !S_ISDIR(st.st_mode))
        throw std::runtime_error("Qwen4-MoE temporary parent is not an accessible directory");
    const uid_t euid = ::geteuid();
    if (st.st_uid != euid && st.st_uid != 0)
        throw std::runtime_error(
            "Qwen4-MoE temporary directory must be owned by current user or root");
    const bool shared_write = (st.st_mode & (S_IWGRP | S_IWOTH)) != 0;
    const bool sticky = (st.st_mode & S_ISVTX) != 0;
    if (shared_write && !sticky)
        throw std::runtime_error(
            "Qwen4-MoE temporary directory is writable by other users without the sticky bit");
}

struct ScopedFd {
    int fd{-1};
    explicit ScopedFd(int f = -1) noexcept : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0)
            ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    int release() noexcept {
        const int out = fd;
        fd = -1;
        return out;
    }
};

} // namespace

int open_safe_scratch_file(const fs::path& parent, bool allow_tmpfile) {
    ScopedFd dir_fd(::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (dir_fd.fd < 0)
        throw std::runtime_error("Cannot open temporary directory for Qwen4-MoE lexical table");
    validate_parent_dir_fd(dir_fd.fd);

#ifdef O_TMPFILE
    if (allow_tmpfile) {
        // Preferred path: anonymous unlinked inode created atomically with 0600 permissions.
        ScopedFd tmp(
            ::openat(dir_fd.fd, ".", O_TMPFILE | O_RDWR | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR));
        if (tmp.fd >= 0)
            return tmp.release();
        const int err = errno;
        if (err != EOPNOTSUPP && err != EINVAL && err != EISDIR && err != ENOENT) {
            throw std::runtime_error(
                "Cannot create anonymous scratch file for Qwen4-MoE lexical table");
        }
    }
#else
    (void)allow_tmpfile;
#endif

    // Fallback when filesystem lacks O_TMPFILE: keep the validated dir_fd open under ScopedFd and
    // create/unlink directly relative to dir_fd via openat(O_CREAT|O_EXCL|O_NOFOLLOW) + unlinkat.
    std::random_device rd;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const std::string name =
            "trtmc-qwen4-ngram-" + std::to_string(rd()) + "-" + std::to_string(rd()) + ".bin";
        ScopedFd file_fd(::openat(dir_fd.fd, name.c_str(),
                                  O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC,
                                  S_IRUSR | S_IWUSR));
        if (file_fd.fd < 0) {
            if (errno == EEXIST)
                continue;
            throw std::runtime_error("Cannot create temporary file for Qwen4-MoE lexical table");
        }
        if (::unlinkat(dir_fd.fd, name.c_str(), 0) != 0)
            throw std::runtime_error("Cannot unlink temporary file for Qwen4-MoE lexical table");
        if (::fchmod(file_fd.fd, S_IRUSR | S_IWUSR) != 0)
            throw std::runtime_error(
                "Cannot restrict permissions on Qwen4-MoE lexical scratch file");
        return file_fd.release();
    }
    throw std::runtime_error("Cannot create unique temporary file for Qwen4-MoE lexical table");
}

std::vector<std::uint16_t> read_ple_bf16_rows(std::istream& source, std::uint64_t section_start,
                                              std::uint64_t section_bytes, std::size_t head_dim,
                                              std::size_t num_heads,
                                              const std::vector<std::int64_t>& row_ids) {
    if (head_dim == 0 || num_heads == 0 || row_ids.size() % num_heads != 0)
        throw std::invalid_argument("Invalid Qwen4-MoE lexical lookup geometry");
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(head_dim) * sizeof(std::uint16_t);
    if (row_bytes == 0 || section_bytes % row_bytes != 0)
        throw std::invalid_argument("Corrupt Qwen4-MoE lexical table size");
    const std::uint64_t table_rows = section_bytes / row_bytes;
    if (row_ids.size() > std::numeric_limits<std::size_t>::max() / head_dim)
        throw std::invalid_argument("Qwen4-MoE lexical lookup buffer overflow");

    std::vector<std::uint16_t> result(row_ids.size() * head_dim);
    const auto max_off = static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
    if (section_start > max_off || section_bytes > max_off - section_start)
        throw std::overflow_error("Qwen4-MoE lexical table offset exceeds streamoff range");
    for (std::size_t i = 0; i < row_ids.size(); ++i) {
        const std::int64_t id = row_ids[i];
        if (id < 0 || static_cast<std::uint64_t>(id) >= table_rows)
            throw std::out_of_range("Qwen4-MoE lexical row id out of range");
        const std::uint64_t rel = static_cast<std::uint64_t>(id) * row_bytes;
        const std::uint64_t offset = section_start + rel;
        source.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        source.read(reinterpret_cast<char*>(result.data() + i * head_dim),
                    static_cast<std::streamsize>(row_bytes));
        if (!source)
            throw std::runtime_error("Failed to read Qwen4-MoE BF16 lexical table row");
    }
    return result;
}

LexicalTable::LexicalTable(const BundleReader& bundle) {
    const auto* section = bundle.find_section("ngram_bf16.bin");
    const auto raw_meta = bundle.read_section("ngram_layout.json");
    const auto meta = parse_json_strict({raw_meta.data(), raw_meta.size()});
    const auto table_rows = require_int64(meta, "table_rows", 1, 1'000'000'000LL);
    const auto head_dim = require_int32(meta, "head_dim", 1, 4096);
    const auto hpn = require_int32(meta, "heads_per_ngram", 1, 64);
    const auto ngram_size = require_int32(meta, "ngram_size", 3, 3);
    head_dim_ = static_cast<std::size_t>(head_dim);
    num_heads_ = static_cast<std::size_t>(hpn) * static_cast<std::size_t>(ngram_size - 1);
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(head_dim_) * sizeof(std::uint16_t);

    if (!section ||
        static_cast<std::uint64_t>(table_rows) >
            std::numeric_limits<std::uint64_t>::max() / row_bytes ||
        section->length != static_cast<std::uint64_t>(table_rows) * row_bytes)
        throw std::runtime_error("Invalid Qwen4-MoE lexical table section length");
    bytes_ = section->length;

    const fs::path parent = fs::temp_directory_path();
    std::error_code ec;
    const auto temp_space = fs::space(parent, ec);
    if (ec || temp_space.available < bytes_) {
        throw std::runtime_error("Not enough space in temporary directory (set TMPDIR) to extract "
                                 "Qwen4-MoE lexical table");
    }

    fd_ = open_safe_scratch_file(parent);
    try {
        FdOutBuf fd_buf(fd_);
        std::ostream out(&fd_buf);
        bundle.copy_section("ngram_bf16.bin", out);
        out.flush();
        struct stat st{};
        if (!out || ::fstat(fd_, &st) != 0 || static_cast<std::uint64_t>(st.st_size) != bytes_)
            throw std::runtime_error("Incomplete Qwen4-MoE lexical table extraction");
    } catch (...) {
        cleanup();
        throw;
    }
}

LexicalTable::~LexicalTable() {
    cleanup();
}

void LexicalTable::cleanup() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

std::vector<std::uint16_t> LexicalTable::rows(const std::vector<std::int64_t>& ids) {
    if (head_dim_ == 0 || num_heads_ == 0 || ids.size() % num_heads_ != 0)
        throw std::invalid_argument("Invalid Qwen4-MoE lexical lookup geometry");
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(head_dim_) * sizeof(std::uint16_t);
    const std::uint64_t table_rows = bytes_ / row_bytes;
    if (ids.size() > std::numeric_limits<std::size_t>::max() / head_dim_)
        throw std::invalid_argument("Qwen4-MoE lexical lookup buffer overflow");
    if (bytes_ > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()))
        throw std::overflow_error("Qwen4-MoE lexical table size exceeds off_t range");
    std::vector<std::uint16_t> result(ids.size() * head_dim_);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::int64_t id = ids[i];
        if (id < 0 || static_cast<std::uint64_t>(id) >= table_rows)
            throw std::out_of_range("Qwen4-MoE lexical row id out of range");
        pread_exact(fd_, result.data() + i * head_dim_, static_cast<std::size_t>(row_bytes),
                    static_cast<std::uint64_t>(id) * row_bytes);
    }
    return result;
}

} // namespace trtmc::qwen4_moe

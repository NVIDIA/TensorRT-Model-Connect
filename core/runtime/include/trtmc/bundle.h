/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc {

struct BundleSectionInfo {
    std::string name;
    std::uint64_t offset{0};
    std::uint64_t length{0};

    BundleSectionInfo() = default;
    BundleSectionInfo(std::string section_name, std::uint64_t section_offset,
                      std::uint64_t section_length)
        : name(std::move(section_name)), offset(section_offset), length(section_length) {}
};

struct BundleInfo {
    std::int32_t format{0};
    std::string family;
    std::string task;
    std::string backend;
    std::vector<BundleSectionInfo> sections;
};

class BundleSectionHandle;

// Validates a bundle once and reads named sections from the same open file.
// Copies share the file handle. Publish updates by replacing the file, and
// keep the contents of each opened bundle immutable.
class BundleReader {
  public:
    explicit BundleReader(std::string bundle_path);

    const std::string& path() const noexcept { return path_; }
    const BundleInfo& info() const noexcept { return info_; }

    // Average O(1) lookup via a bounded open-addressed index (falling back to
    // O(log N) binary search on pathological hash collisions). Assumes local
    // trusted bundles.
    const BundleSectionInfo* find_section(std::string_view name) const noexcept;
    BundleSectionHandle open_section(std::string_view name) const;
    std::vector<char> read_section(std::string_view name) const;

    // Read a bounded range relative to one validated section. The range cannot
    // cross into another section, including when offset + length overflows.
    std::vector<char> read_section_range(std::string_view name, std::uint64_t offset,
                                         std::uint64_t length) const;

    /// Copy a named section to an output stream using bounded working memory.
    /// @param name Validated bundle section name.
    /// @param output Caller-owned stream; may contain partial data on failure.
    /// @throws std::runtime_error If the section is absent or input/output fails.
    void copy_section(std::string_view name, std::ostream& output) const;

  private:
    struct File;
    friend class BundleSectionHandle;
    std::string path_;
    BundleInfo info_;
    std::uint64_t data_offset_{0};
    std::uint64_t file_size_{0};
    std::shared_ptr<File> file_;
};

// Validated handle to one bundle section backed by the reader's open file.
// Copies share the underlying file handle, and reads stay bounded to this
// section without repeating section-table lookups.
class BundleSectionHandle {
  public:
    BundleSectionHandle() = default;

    explicit operator bool() const noexcept { return file_ != nullptr; }
    const std::string& name() const noexcept { return name_; }
    std::uint64_t length() const noexcept { return length_; }

    // Read a bounded range relative to this section into a new buffer.
    std::vector<char> read_range(std::uint64_t offset, std::uint64_t length) const;

    // Read a bounded range relative to this section directly into caller storage.
    void read_range_into(std::uint64_t offset, char* destination, std::size_t length) const;

  private:
    friend class BundleReader;
    BundleSectionHandle(std::shared_ptr<BundleReader::File> file, std::string name,
                        std::string path, std::uint64_t file_offset, std::uint64_t length)
        : file_(std::move(file)), name_(std::move(name)), path_(std::move(path)),
          file_offset_(file_offset), length_(length) {}

    std::shared_ptr<BundleReader::File> file_;
    std::string name_;
    std::string path_;
    std::uint64_t file_offset_{0};
    std::uint64_t length_{0};
};

// Read metadata without loading the engine.
BundleInfo InspectBundle(const std::string& bundle_path);

} // namespace trtmc

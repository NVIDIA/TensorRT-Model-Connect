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

// Validates a bundle once and reads named sections from the same open file.
// Copies share the file handle. Publish updates by replacing the file, and
// keep the contents of each opened bundle immutable.
class BundleReader {
  public:
    explicit BundleReader(std::string bundle_path);

    const std::string& path() const noexcept { return path_; }
    const BundleInfo& info() const noexcept { return info_; }
    const BundleSectionInfo* find_section(std::string_view name) const noexcept;
    // Return the validated absolute byte offset of a section in the bundle.
    // Large TensorRT plans can be stream-deserialized from this range without
    // first duplicating the entire section in host memory.
    std::uint64_t section_file_offset(std::string_view name) const;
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
    std::string path_;
    BundleInfo info_;
    std::uint64_t data_offset_{0};
    std::uint64_t file_size_{0};
    std::shared_ptr<File> file_;
};

// Read metadata without loading the engine.
BundleInfo InspectBundle(const std::string& bundle_path);

} // namespace trtmc

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/bundle/bundle_format.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <fstream>
#include <mutex>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace trtmc {

#if defined(_WIN32)
struct BundleReader::File {
    explicit File(const std::string& path) {
        // Section reads supply their own buffers.
        stream.rdbuf()->pubsetbuf(nullptr, 0);
        stream.open(path, std::ios::binary);
        if (!stream)
            return;
        stream.seekg(0, std::ios::end);
        const auto end = stream.tellg();
        if (end < 0) {
            stream.close();
            return;
        }
        size = static_cast<std::uint64_t>(end);
    }

    bool ok() const noexcept { return static_cast<bool>(stream); }

    bool read(std::uint64_t offset, char* data, std::size_t count) {
        const std::scoped_lock lock(mutex);
        stream.clear();
        stream.seekg(static_cast<std::streamoff>(offset));
        return static_cast<bool>(stream.read(data, static_cast<std::streamsize>(count)));
    }

    std::ifstream stream;
    std::mutex mutex;
    std::uint64_t size{0};
    std::vector<std::size_t> section_index;
};
#else
struct BundleReader::File {
    explicit File(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            return;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            ::close(fd);
            fd = -1;
            return;
        }
        size = static_cast<std::uint64_t>(st.st_size);
    }

    ~File() {
        if (fd >= 0)
            ::close(fd);
    }

    File(const File&) = delete;
    File& operator=(const File&) = delete;

    bool ok() const noexcept { return fd >= 0; }

    bool read(std::uint64_t offset, char* data, std::size_t count) const noexcept {
        std::size_t done = 0;
        while (done < count) {
            const auto pos = static_cast<off_t>(offset + done);
            const ssize_t got = ::pread(fd, data + done, count - done, pos);
            if (got > 0) {
                done += static_cast<std::size_t>(got);
                continue;
            }
            if (got < 0 && errno == EINTR)
                continue;
            return false;
        }
        return true;
    }

    int fd{-1};
    std::uint64_t size{0};
    std::vector<std::size_t> section_index;
};
#endif

namespace {

constexpr std::size_t kEmptySectionSlot = std::numeric_limits<std::size_t>::max();

using BundleSectionLocation = std::pair<std::uint64_t, std::uint64_t>;
using BundleSectionEntry = std::pair<std::string, BundleSectionLocation>;
using BundleSectionTable = std::vector<BundleSectionEntry>;

std::uint64_t max_file_offset() noexcept {
    std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
#if !defined(_WIN32)
    limit = std::min(limit, static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()));
#endif
    return limit;
}

std::vector<std::size_t> build_section_index(const std::vector<BundleSectionInfo>& sections) {
    if (sections.empty())
        return {};
    std::size_t capacity = 16;
    while (capacity < sections.size() * 2)
        capacity <<= 1U;
    std::vector<std::size_t> slots(capacity, kEmptySectionSlot);
    const std::size_t mask = capacity - 1;
    const std::hash<std::string_view> hasher;
    for (std::size_t i = 0; i < sections.size(); ++i) {
        std::size_t pos = hasher(sections[i].name) & mask;
        while (slots[pos] != kEmptySectionSlot)
            pos = (pos + 1) & mask;
        slots[pos] = i;
    }
    return slots;
}

uint64_t decode_u64_le(const unsigned char bytes[8]) {
    uint64_t value = 0;
    for (int i = 7; i >= 0; --i) {
        value = (value << 8) | bytes[i];
    }
    return value;
}

void require_exact_keys(const nlohmann::json& object,
                        std::initializer_list<std::string_view> expected,
                        const std::string& context) {
    if (!object.is_object())
        throw std::runtime_error(context + " must be a JSON object");

    for (const auto& [key, value] : object.items()) {
        (void)value;
        const bool known = std::find(expected.begin(), expected.end(), key) != expected.end();
        if (!known)
            throw std::runtime_error(context + " contains unsupported field '" + key + "'");
    }
    for (const auto key : expected) {
        if (!object.contains(std::string(key)))
            throw std::runtime_error(context + " missing required field '" + std::string(key) +
                                     "'");
    }
}

std::string require_nonempty_string(const nlohmann::json& object, const char* field,
                                    const std::string& context) {
    const auto& value = object.at(field);
    if (!value.is_string())
        throw std::runtime_error(context + " field '" + field + "' must be a string");
    std::string result = value.get<std::string>();
    if (result.empty())
        throw std::runtime_error(context + " field '" + field + "' must not be empty");
    return result;
}

std::uint64_t require_uint64(const nlohmann::json& object, const char* field,
                             const std::string& context) {
    const auto& value = object.at(field);
    if (value.is_number_unsigned())
        return value.get<std::uint64_t>();
    if (value.is_number_integer()) {
        const auto signed_value = value.get<std::int64_t>();
        if (signed_value >= 0)
            return static_cast<std::uint64_t>(signed_value);
    }
    throw std::runtime_error(context + " field '" + field + "' must be a non-negative integer");
}

BundleInfo BundleInfoFromJson(const std::string& json, BundleSectionTable& sections_out) {
    nlohmann::json header;
    try {
        header = nlohmann::json::parse(json);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("Invalid bundle header JSON: " + std::string(error.what()));
    }

    require_exact_keys(header, {"format", "family", "task", "backend", "sections"},
                       "Bundle header");
    const std::uint64_t format = require_uint64(header, "format", "Bundle header");
    if (format != 1)
        throw std::runtime_error("Unsupported bundle format: " + std::to_string(format));

    BundleInfo info;
    info.format = 1;
    info.family = require_nonempty_string(header, "family", "Bundle header");
    info.task = require_nonempty_string(header, "task", "Bundle header");
    info.backend = require_nonempty_string(header, "backend", "Bundle header");

    const auto& sections = header.at("sections");
    if (!sections.is_object())
        throw std::runtime_error("Bundle header field 'sections' must be a JSON object");

    sections_out.clear();
    info.sections.clear();
    sections_out.reserve(sections.size());
    info.sections.reserve(sections.size());
    for (const auto& [name, descriptor] : sections.items()) {
        if (name.empty())
            throw std::runtime_error("Bundle section name must not be empty");
        const std::string context = "Bundle section '" + name + "'";
        require_exact_keys(descriptor, {"offset", "length"}, context);
        const std::uint64_t offset = require_uint64(descriptor, "offset", context);
        const std::uint64_t length = require_uint64(descriptor, "length", context);
        sections_out.push_back({name, {offset, length}});
        info.sections.emplace_back(name, offset, length);
    }

    return info;
}

std::uint64_t checked_section_file_offset(const BundleSectionInfo& section,
                                          std::uint64_t data_start, std::uint64_t file_size,
                                          const std::string& path) {
    if (data_start > file_size || section.offset > file_size - data_start ||
        section.length > file_size - data_start - section.offset) {
        throw std::runtime_error("Bundle section '" + section.name +
                                 "' extends outside file: " + path);
    }
    if (section.length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
        section.length > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("Bundle section '" + section.name +
                                 "' is too large to read: " + path);
    }
    return data_start + section.offset;
}

} // namespace

void BundleSectionHandle::read_range_into(std::uint64_t offset, char* destination,
                                          std::size_t length) const {
    if (!file_)
        throw std::runtime_error("Bundle section handle is not open");
    const auto count = static_cast<std::uint64_t>(length);
    if (offset > length_ || count > length_ - offset)
        throw std::runtime_error("Bundle section range out of bounds: " + name_);
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("Bundle section range cannot be represented: " + name_);
    if (length == 0)
        return;
    if (destination == nullptr)
        throw std::invalid_argument("Bundle section destination buffer must not be null");
    if (!file_->read(file_offset_ + offset, destination, length)) {
        throw std::runtime_error("Failed to read bundle section '" + name_ + "' from: " + path_);
    }
}

std::vector<char> BundleSectionHandle::read_range(std::uint64_t offset,
                                                  std::uint64_t length) const {
    if (!file_)
        throw std::runtime_error("Bundle section handle is not open");
    if (offset > length_ || length > length_ - offset)
        throw std::runtime_error("Bundle section range out of bounds: " + name_);
    if (length > std::vector<char>().max_size() ||
        length > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("Bundle section range cannot be represented: " + name_);
    std::vector<char> data(static_cast<std::size_t>(length));
    read_range_into(offset, data.data(), data.size());
    return data;
}

BundleReader::BundleReader(std::string bundle_path) {
    std::error_code error;
    path_ = std::filesystem::absolute(std::filesystem::path(bundle_path), error)
                .lexically_normal()
                .string();
    if (error)
        throw std::runtime_error("Failed to resolve bundle path: " + error.message());
    file_ = std::make_shared<File>(path_);
    if (!file_->ok()) {
        throw std::runtime_error("Failed to open bundle file: " + path_);
    }

    unsigned char prefix[kBundleHeaderOffset];
    if (!file_->read(0, reinterpret_cast<char*>(prefix), sizeof(prefix)) ||
        std::memcmp(prefix, kBundleMagic, sizeof(kBundleMagic)) != 0) {
        throw std::runtime_error("Invalid bundle magic in: " + path_);
    }

    const uint64_t header_length = decode_u64_le(prefix + sizeof(kBundleMagic));
    if (header_length > 100 * 1024 * 1024) {
        throw std::runtime_error("Bundle header too large: " + path_);
    }

    std::string header_json(static_cast<std::size_t>(header_length), '\0');
    if (!file_->read(kBundleHeaderOffset, header_json.data(), header_json.size())) {
        throw std::runtime_error("Failed to read bundle header: " + path_);
    }

    BundleSectionTable section_table;
    info_ = BundleInfoFromJson(header_json, section_table);
    file_->section_index = build_section_index(info_.sections);

    file_size_ = file_->size;
    data_offset_ = kBundleHeaderOffset + header_length;
    for (const auto& section : info_.sections)
        (void)checked_section_file_offset(section, data_offset_, file_size_, path_);
}

const BundleSectionInfo* BundleReader::find_section(std::string_view name) const noexcept {
    if (!file_ || file_->section_index.empty())
        return nullptr;
    const auto& index = file_->section_index;
    const std::size_t mask = index.size() - 1;
    std::size_t pos = std::hash<std::string_view>{}(name)&mask;
    while (true) {
        const std::size_t slot = index[pos];
        if (slot == kEmptySectionSlot)
            return nullptr;
        if (info_.sections[slot].name == name)
            return &info_.sections[slot];
        pos = (pos + 1) & mask;
    }
}

BundleSectionHandle BundleReader::open_section(std::string_view name) const {
    const auto* section = find_section(name);
    if (section == nullptr)
        throw std::runtime_error("Bundle section not found: " + std::string(name));
    const std::uint64_t file_offset =
        checked_section_file_offset(*section, data_offset_, file_size_, path_);
    const std::uint64_t max_offset = max_file_offset();
    if (file_offset > max_offset || section->length > max_offset - file_offset)
        throw std::runtime_error("Bundle section '" + section->name +
                                 "' has an unsupported file offset: " + path_);
    return BundleSectionHandle(file_, section->name, path_, file_offset, section->length);
}

std::vector<char> BundleReader::read_section(std::string_view name) const {
    const auto section = open_section(name);
    return section.read_range(0, section.length());
}

std::vector<char> BundleReader::read_section_range(std::string_view name, std::uint64_t offset,
                                                   std::uint64_t length) const {
    return open_section(name).read_range(offset, length);
}

void BundleReader::copy_section(std::string_view name, std::ostream& output) const {
    const auto section = open_section(name);
    if (!output)
        throw std::runtime_error("Cannot copy bundle section: " + std::string(name));
    std::array<char, 64 * 1024> buffer;
    std::uint64_t offset = 0;
    auto remaining = section.length();
    while (remaining != 0) {
        const auto count =
            static_cast<std::size_t>(std::min<std::uint64_t>(remaining, buffer.size()));
        section.read_range_into(offset, buffer.data(), count);
        output.write(buffer.data(), static_cast<std::streamsize>(count));
        if (!output)
            throw std::runtime_error("Failed writing bundle section: " + std::string(name));
        remaining -= static_cast<std::uint64_t>(count);
        offset += static_cast<std::uint64_t>(count);
    }
}

BundleInfo InspectBundle(const std::string& bundle_path) {
    return BundleReader(bundle_path).info();
}

} // namespace trtmc

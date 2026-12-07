/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/bundle/bundle_format.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

std::filesystem::path temp_dir() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path =
        std::filesystem::temp_directory_path() / ("trtmc-bundle-v1-" + std::to_string(nonce));
    if (!std::filesystem::create_directory(path))
        throw std::runtime_error("failed to create temporary test directory");
    return path;
}

void write_bundle(const std::filesystem::path& path, const std::string& header,
                  const std::string& payload = {}) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(trtmc::kBundleMagic), 8);
    const std::uint64_t length = header.size();
    for (int shift = 0; shift < 64; shift += 8)
        output.put(static_cast<char>((length >> shift) & 0xffU));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
}

bool read_throws(const std::filesystem::path& path) {
    try {
        (void)trtmc::BundleReader(path.string());
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

/// Verify bounded-chunk section boundaries, empty sections and late I/O failures.
void test_copy_section(const std::filesystem::path& directory) {
    const auto path = directory / "stream.bundle";
    const std::string payload(2 * 64 * 1024 + 17, 'x');
    const std::string header =
        R"({"format":1,"family":"fake","task":"text","backend":"fake","sections":{"data":{"offset":3,"length":)" +
        std::to_string(payload.size()) + R"(},"empty":{"offset":0,"length":0}}})";
    write_bundle(path, header, "PRE" + payload + "POST");
    const trtmc::BundleReader reader(path.string());
    std::ostringstream output;
    reader.copy_section("data", output);
    check(output.str() == payload, "stream copy preserves boundaries across chunks");
    reader.copy_section("empty", output);
    check(output.str() == payload, "empty section appends nothing");
    auto fails = [&](const char* section, std::ostream& destination) {
        try {
            reader.copy_section(section, destination);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    check(fails("missing", output), "stream copy rejects missing sections");
    std::ostringstream broken;
    broken.setstate(std::ios::badbit);
    check(fails("data", broken), "stream copy reports output failure");
    std::filesystem::resize_file(path, 16 + header.size() + 3 + payload.size() - 1);
    check(fails("data", output), "stream copy detects truncation after validation");
}

void test_replaced_bundle(const std::filesystem::path& directory) {
    const auto path = directory / "published.bundle";
    const auto replacement = directory / "replacement.bundle";
    const std::string header =
        R"({"format":1,"family":"fake","task":"text","backend":"fake","sections":{"data":{"offset":0,"length":4}}})";
    write_bundle(path, header, "old!");
    const auto open_reader = [&] {
        const trtmc::BundleReader reader(path.string());
        return trtmc::BundleReader(reader);
    };
    const auto existing = open_reader();
    write_bundle(replacement, header, "new!");
    std::filesystem::rename(replacement, path);

    const auto range = existing.read_section_range("data", 0, 3);
    check(std::string(range.begin(), range.end()) == "old", "open reader keeps original range");
    std::ostringstream original;
    existing.copy_section("data", original);
    check(original.str() == "old!", "open reader streams original file");
    const auto current = open_reader().read_section("data");
    check(std::string(current.begin(), current.end()) == "new!", "new reader sees replacement");
}

} // namespace

int main() {
    const auto directory = temp_dir();
    const auto valid = directory / "valid.bundle";
    write_bundle(
        valid,
        R"({"format":1,"family":"fake","task":"time_series_forecast","backend":"fake","sections":{"engine.plan":{"offset":0,"length":4}}})",
        "PLAN");

    const trtmc::BundleReader valid_reader(valid.string());
    check(valid_reader.info().format == 1, "format is one");
    check(valid_reader.info().family == "fake", "family parsed");
    check(valid_reader.info().task == "time_series_forecast", "task parsed");
    check(valid_reader.info().backend == "fake", "backend parsed");
    check(valid_reader.info().sections.size() == 1, "one section descriptor");
    check(valid_reader.info().sections.front().length == 4, "section length parsed");
    check(valid_reader.read_section("engine.plan").size() == 4, "section payload read");
    const auto range = valid_reader.read_section_range("engine.plan", 1, 2);
    check(std::string(range.begin(), range.end()) == "LA", "bounded section range read");
    check(valid_reader.read_section_range("engine.plan", 4, 0).empty(),
          "empty range at section endpoint is valid");
    const auto adjacent = directory / "adjacent.bundle";
    write_bundle(
        adjacent,
        R"({"format":1,"family":"fake","task":"time_series_forecast","backend":"fake","sections":{"first":{"offset":0,"length":4},"next":{"offset":4,"length":4}}})",
        "PLANnext");
    const trtmc::BundleReader adjacent_reader(adjacent.string());
    bool crossed = false;
    try {
        (void)adjacent_reader.read_section_range("first", 3, 2);
    } catch (const std::runtime_error&) {
        crossed = true;
    }
    check(crossed, "range cannot expose a valid neighboring section");
    for (const auto& bounds : std::vector<std::pair<uint64_t, uint64_t>>{
             {5, 0}, {3, 2}, {1, UINT64_MAX}, {UINT64_MAX, 1}}) {
        bool rejected = false;
        try {
            (void)valid_reader.read_section_range("engine.plan", bounds.first, bounds.second);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "range cannot cross section boundary or wrap around");
    }

    const auto original_directory = std::filesystem::current_path();
    std::filesystem::current_path(directory);
    std::filesystem::create_directory(directory / "nested");
    const trtmc::BundleReader reader("nested/../valid.bundle");
    std::filesystem::current_path(original_directory);
    check(std::filesystem::path(reader.path()).is_absolute(), "reader path is absolute");
    check(std::filesystem::path(reader.path()) == valid.lexically_normal(),
          "reader path is lexically normalized");
    const auto lazy_plan = reader.read_section("engine.plan");
    check(std::string(lazy_plan.begin(), lazy_plan.end()) == "PLAN",
          "file-backed reader owns an absolute path");

    const auto old_size = directory / "old-size.bundle";
    write_bundle(
        old_size,
        R"({"format":1,"family":"fake","task":"time_series_forecast","backend":"fake","sections":{"engine.plan":{"offset":0,"size":4}}})",
        "PLAN");
    check(read_throws(old_size), "old size field rejected");

    const auto old_header = directory / "old-header.bundle";
    write_bundle(
        old_header,
        R"({"format":1,"family":"fake","task":"time_series_forecast","backend":"fake","model_id":"legacy","sections":{}})");
    check(read_throws(old_header), "extra legacy header field rejected");

    const auto out_of_bounds = directory / "out-of-bounds.bundle";
    write_bundle(
        out_of_bounds,
        R"({"format":1,"family":"fake","task":"time_series_forecast","backend":"fake","sections":{"engine.plan":{"offset":0,"length":5}}})",
        "PLAN");
    check(read_throws(out_of_bounds), "out of bounds section rejected");

    test_copy_section(directory);
    test_replaced_bundle(directory);
    std::filesystem::remove_all(directory);
    std::cerr << (failures == 0 ? "ALL PASSED\n" : "SOME FAILED\n");
    return failures;
}

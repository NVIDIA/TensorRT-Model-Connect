/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/bundle/bundle_format.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

std::filesystem::path temp_dir() {
    char pattern[] = "/tmp/trtmc_bundle_v1_XXXXXX";
    char* path = mkdtemp(pattern);
    if (path == nullptr)
        throw std::runtime_error("mkdtemp failed");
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

bool throws_runtime_error(const std::function<void()>& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

void test_indexed_lookup_and_section_bounds(const std::filesystem::path& directory) {
    const trtmc::BundleSectionHandle unopened;
    check(!static_cast<bool>(unopened), "default section handle is unopened");
    check(throws_runtime_error([&] { (void)unopened.read_range(0, 0); }),
          "unopened section handle rejects read_range");
    check(throws_runtime_error([&] { unopened.read_range_into(0, nullptr, 0); }),
          "unopened section handle rejects read_range_into");

    // Build a bundle with 512 sections to exercise indexed lookup and hash-table growth.
    constexpr std::size_t kSections = 512;
    std::string header =
        R"({"format":1,"family":"fake","task":"text","backend":"fake","sections":{)";
    std::string payload;
    for (std::size_t i = 0; i < kSections; ++i) {
        if (i != 0)
            header += ',';
        const std::string tag = "s" + std::to_string(i) + "_payload";
        header += R"("expert.)" + std::to_string(i) + R"(.w":{"offset":)" +
                  std::to_string(payload.size()) + R"(,"length":)" + std::to_string(tag.size()) +
                  '}';
        payload += tag;
    }
    header += "}}";
    const auto many_path = directory / "many.bundle";
    write_bundle(many_path, header, payload);

    const trtmc::BundleReader original_reader(many_path.string());
    const trtmc::BundleReader copied_reader(original_reader);
    for (std::size_t i = 0; i < kSections; ++i) {
        const std::string name = "expert." + std::to_string(i) + ".w";
        const std::string expected = "s" + std::to_string(i) + "_payload";
        const auto* info = copied_reader.find_section(name);
        check(info != nullptr && info->name == name && info->length == expected.size(),
              "copied reader resolves indexed section");
    }
    check(copied_reader.find_section("expert.512.w") == nullptr,
          "indexed lookup returns null for missing section");
    check(throws_runtime_error([&] { (void)copied_reader.open_section("expert.512.w"); }),
          "open_section rejects missing section");

    const auto middle = copied_reader.open_section("expert.255.w");
    check(static_cast<bool>(middle) && middle.name() == "expert.255.w" &&
              middle.length() == std::string("s255_payload").size(),
          "open_section returns validated handle");
    const auto slice = middle.read_range(1, 3);
    check(std::string(slice.begin(), slice.end()) == "255",
          "section handle read_range returns exact bytes");
    std::string into(4, '\0');
    middle.read_range_into(5, into.data(), into.size());
    check(into == "payl", "section handle read_range_into populates caller storage");
    middle.read_range_into(middle.length(), nullptr, 0);
    check(middle.read_range(middle.length(), 0).empty(),
          "section handle accepts empty read at endpoint");

    bool rejected_null_dst = false;
    try {
        middle.read_range_into(0, nullptr, 1);
    } catch (const std::invalid_argument&) {
        rejected_null_dst = true;
    }
    check(rejected_null_dst, "section handle rejects null destination for nonzero read");

    for (const auto& bounds :
         std::vector<std::pair<std::uint64_t, std::uint64_t>>{{middle.length() + 1, 0},
                                                              {middle.length() - 1, 2},
                                                              {1, UINT64_MAX},
                                                              {UINT64_MAX, 1}}) {
        check(throws_runtime_error([&] { (void)middle.read_range(bounds.first, bounds.second); }),
              "section handle rejects out-of-range or overflowing read_range");
        std::array<char, 4> scratch{};
        check(throws_runtime_error([&] {
                  middle.read_range_into(bounds.first, scratch.data(),
                                         static_cast<std::size_t>(bounds.second));
              }),
              "section handle rejects out-of-range or overflowing read_range_into");
    }
}

void test_section_handle_replacement_and_truncation(const std::filesystem::path& directory) {
    // Handle remains pinned to original open file across atomic replacement even after reader
    // drops.
    const auto live_path = directory / "handle_replaced.bundle";
    const auto next_path = directory / "handle_replacement.bundle";
    const std::string small_header =
        R"({"format":1,"family":"fake","task":"text","backend":"fake","sections":{"data":{"offset":0,"length":6}}})";
    write_bundle(live_path, small_header, "OLDROW");
    trtmc::BundleSectionHandle pinned;
    {
        const trtmc::BundleReader temp_reader(live_path.string());
        pinned = temp_reader.open_section("data");
    }
    write_bundle(next_path, small_header, "NEWROW");
    std::filesystem::rename(next_path, live_path);
    std::string pinned_buf(6, '\0');
    pinned.read_range_into(0, pinned_buf.data(), pinned_buf.size());
    check(pinned_buf == "OLDROW", "section handle keeps original file after replacement");
    const auto replaced_bytes = trtmc::BundleReader(live_path.string()).read_section("data");
    check(std::string(replaced_bytes.begin(), replaced_bytes.end()) == "NEWROW",
          "new reader observes replaced file");

    // Truncating an open file after open_section causes reads to fail cleanly.
    const auto trunc_path = directory / "handle_truncated.bundle";
    write_bundle(trunc_path, small_header, "ABCDEF");
    const trtmc::BundleReader trunc_reader(trunc_path.string());
    const auto trunc_section = trunc_reader.open_section("data");
    std::filesystem::resize_file(trunc_path, 16 + small_header.size() + 3);
    std::string trunc_buf(6, '\0');
    check(throws_runtime_error([&] { trunc_section.read_range_into(0, trunc_buf.data(), 6); }),
          "section handle detects post-open truncation");
}

void test_section_handle_concurrent_reads(const std::filesystem::path& directory) {
    const auto path = directory / "concurrent.bundle";
    const std::string header =
        R"({"format":1,"family":"fake","task":"text","backend":"fake","sections":{"rows":{"offset":0,"length":256}}})";
    std::string payload(256, '\0');
    for (std::size_t i = 0; i < payload.size(); ++i)
        payload[i] = static_cast<char>((i * 29 + 7) & 0xFF);
    write_bundle(path, header, payload);

    const trtmc::BundleReader reader(path.string());
    const auto section = reader.open_section("rows");
    std::array<bool, 4> thread_ok{true, true, true, true};
    std::vector<std::thread> workers;
    workers.reserve(thread_ok.size());
    for (std::size_t tid = 0; tid < thread_ok.size(); ++tid) {
        workers.emplace_back([section, &payload, &thread_ok, tid] {
            std::string buf(32, '\0');
            for (int iter = 0; iter < 64; ++iter) {
                const std::size_t off = ((tid * 37 + static_cast<std::size_t>(iter) * 11) % 224);
                section.read_range_into(off, buf.data(), buf.size());
                if (payload.compare(off, buf.size(), buf) != 0)
                    thread_ok[tid] = false;
            }
        });
    }
    for (auto& worker : workers)
        worker.join();
    check(thread_ok[0] && thread_ok[1] && thread_ok[2] && thread_ok[3],
          "section handles support concurrent positional reads");
}

void test_section_index_full_collision_fallback() {
    // All 512 section names collide in bucket 0: build work must stay within the
    // checkable probe budget (far below N*(N-1)/2) and fall back to O(log N) lookup.
    constexpr std::size_t kCluster = 512;
    std::vector<trtmc::BundleSectionInfo> sorted_sections;
    sorted_sections.reserve(kCluster);
    for (std::size_t i = 0; i < kCluster; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "sec_%04zu", i);
        sorted_sections.emplace_back(buf, i * 4, 4);
    }
    const auto constant_hash = [](std::string_view) noexcept { return std::size_t{0}; };
    const auto fallback_idx = trtmc::build_section_name_index(sorted_sections, constant_hash);
    const std::size_t budget = trtmc::max_section_index_build_probes(kCluster);
    check(fallback_idx.use_binary_search, "full collision cluster triggers binary-search fallback");
    check(fallback_idx.slots.empty(), "fallback releases hash-table slots");
    check(fallback_idx.sorted_order.empty(), "sorted sections reuse vector directly on fallback");
    check(fallback_idx.build_probes <= budget,
          "collision cluster build stays within checkable probe budget");
    check(fallback_idx.build_probes < (kCluster * (kCluster - 1)) / 2,
          "collision cluster avoids quadratic probe work");
    for (const auto& sec : sorted_sections) {
        const auto* hit = fallback_idx.find(sorted_sections, sec.name, constant_hash);
        check(hit == &sec, "sorted fallback resolves colliding section");
    }
    check(fallback_idx.find(sorted_sections, "sec_9999", constant_hash) == nullptr,
          "sorted fallback returns null for missing section");

    // Unsorted sections also resolve accurately when fallback builds sorted_order.
    std::vector<trtmc::BundleSectionInfo> unsorted_sections(sorted_sections.rbegin(),
                                                            sorted_sections.rend());
    const auto unsorted_idx = trtmc::build_section_name_index(unsorted_sections, constant_hash);
    check(unsorted_idx.use_binary_search && unsorted_idx.sorted_order.size() == kCluster,
          "unsorted fallback indexes section order");
    check(unsorted_idx.build_probes <= budget, "unsorted fallback stays within probe budget");
    for (const auto& sec : unsorted_sections) {
        const auto* hit = unsorted_idx.find(unsorted_sections, sec.name, constant_hash);
        check(hit == &sec, "unsorted fallback resolves colliding section");
    }
    check(unsorted_idx.find(unsorted_sections, "missing", constant_hash) == nullptr,
          "unsorted fallback returns null for missing section");
}

void test_section_index_moderate_collisions() {
    // Moderate collision cluster (11 colliding keys out of 64) stays in hash table
    // within the probe bound and resolves both hits and misses accurately.
    std::vector<trtmc::BundleSectionInfo> moderate_sections;
    moderate_sections.reserve(64);
    for (std::size_t i = 0; i < 64; ++i)
        moderate_sections.emplace_back("m_" + std::to_string(i), i, 1);
    const auto partial_collision_hash = [](std::string_view name) noexcept -> std::size_t {
        if (name.size() >= 3 && name[2] == '1')
            return 7;
        return trtmc::section_name_hash(name);
    };
    const auto moderate_idx =
        trtmc::build_section_name_index(moderate_sections, partial_collision_hash);
    check(!moderate_idx.use_binary_search, "moderate collision cluster keeps hash index");
    check(moderate_idx.max_probe_len <= trtmc::kMaxSectionIndexProbeLength,
          "moderate collision cluster stays within per-key probe cap");
    check(moderate_idx.build_probes <= trtmc::max_section_index_build_probes(64),
          "moderate collision cluster stays within total probe budget");
    for (const auto& sec : moderate_sections) {
        const auto* hit = moderate_idx.find(moderate_sections, sec.name, partial_collision_hash);
        check(hit == &sec, "moderate collision hash resolves section");
    }
    check(moderate_idx.find(moderate_sections, "m_1999", partial_collision_hash) == nullptr,
          "moderate collision hash returns null for colliding missing key");
}

void test_bundle_reader_real_hash_collision_cluster(const std::filesystem::path& directory) {
    // End-to-end BundleReader test with 128 real section names that collide in
    // bucket 0 under the production section_name_hash (capacity=256, mask=0xFF).
    constexpr std::size_t kRealCollisions = 128;
    constexpr std::size_t kRealMask = 255;
    std::vector<std::string> colliding_names;
    colliding_names.reserve(kRealCollisions + 1);
    for (std::size_t candidate = 0; colliding_names.size() < kRealCollisions + 1; ++candidate) {
        std::string name = "col." + std::to_string(candidate);
        if ((trtmc::section_name_hash(name) & kRealMask) == 0)
            colliding_names.push_back(std::move(name));
    }
    const std::string missing_colliding = colliding_names.back();
    colliding_names.pop_back();

    std::string header =
        R"({"format":1,"family":"fake","task":"text","backend":"fake","sections":{)";
    std::string payload;
    for (std::size_t i = 0; i < colliding_names.size(); ++i) {
        if (i != 0)
            header += ',';
        const std::string tag = "v" + std::to_string(i);
        header += '"' + colliding_names[i] + R"(":{"offset":)" + std::to_string(payload.size()) +
                  R"(,"length":)" + std::to_string(tag.size()) + '}';
        payload += tag;
    }
    header += "}}";
    const auto collision_path = directory / "collision_cluster.bundle";
    write_bundle(collision_path, header, payload);

    const trtmc::BundleReader reader(collision_path.string());
    for (std::size_t i = 0; i < colliding_names.size(); ++i) {
        const std::string expected = "v" + std::to_string(i);
        const auto bytes = reader.read_section(colliding_names[i]);
        check(std::string(bytes.begin(), bytes.end()) == expected,
              "BundleReader resolves real production-hash collision cluster");
    }
    check(reader.find_section(missing_colliding) == nullptr,
          "BundleReader returns null for missing key hashing to colliding bucket");

    // Out-of-bounds section in a colliding bundle is rejected during range validation.
    const auto bad_collision_path = directory / "collision_oob.bundle";
    write_bundle(bad_collision_path, header, payload.substr(0, payload.size() - 1));
    check(read_throws(bad_collision_path),
          "out-of-bounds colliding bundle rejected before index use");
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
    test_indexed_lookup_and_section_bounds(directory);
    test_section_handle_replacement_and_truncation(directory);
    test_section_handle_concurrent_reads(directory);
    test_section_index_full_collision_fallback();
    test_section_index_moderate_collisions();
    test_bundle_reader_real_hash_collision_cluster(directory);
    std::filesystem::remove_all(directory);
    std::cerr << (failures == 0 ? "ALL PASSED\n" : "SOME FAILED\n");
    return failures;
}

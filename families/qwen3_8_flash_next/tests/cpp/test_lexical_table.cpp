/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_8_flash_next/runtime/lexical_table.h"
#include "trtmc/bundle.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr unsigned char kBundleMagic[8] = {'B', 'U', 'N', 'D', 'L', 'E', '\x01', '\0'};
constexpr std::size_t kRowWidth = 160;
int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

std::filesystem::path temp_dir() {
    char pattern[] = "/tmp/trtmc_flash_next_lex_XXXXXX";
    char* path = mkdtemp(pattern);
    if (path == nullptr)
        throw std::runtime_error("mkdtemp failed");
    return path;
}

std::vector<std::uint8_t> make_row_bytes(std::int64_t row_id, std::uint8_t salt) {
    std::vector<std::uint8_t> row(kRowWidth);
    for (std::size_t i = 0; i < kRowWidth; ++i) {
        row[i] = static_cast<std::uint8_t>(
            (row_id * 37 + static_cast<std::int64_t>(i) * 13 + static_cast<std::int64_t>(salt)) &
            0xFF);
    }
    return row;
}

void write_bundle(const std::filesystem::path& path,
                  const std::vector<std::pair<std::string, std::string>>& sections) {
    nlohmann::json section_map = nlohmann::json::object();
    std::string payload;
    for (const auto& [name, bytes] : sections) {
        section_map[name] = {{"offset", payload.size()}, {"length", bytes.size()}};
        payload += bytes;
    }
    const nlohmann::json header = {
        {"format", 1},      {"family", "qwen3_8_flash_next"}, {"task", "text_generation"},
        {"backend", "trt"}, {"sections", section_map},
    };
    const std::string header_json = header.dump();
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(kBundleMagic), 8);
    const std::uint64_t header_len = header_json.size();
    for (int shift = 0; shift < 64; shift += 8)
        output.put(static_cast<char>((header_len >> shift) & 0xFFU));
    output.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
}

std::string build_rows_blob(std::int64_t first_row, std::int64_t count, std::uint8_t salt) {
    std::string blob;
    blob.reserve(static_cast<std::size_t>(count) * kRowWidth);
    for (std::int64_t r = 0; r < count; ++r) {
        const auto row = make_row_bytes(first_row + r, salt);
        blob.append(reinterpret_cast<const char*>(row.data()), row.size());
    }
    return blob;
}

void test_sharded_and_many_sections(const std::filesystem::path& directory) {
    const auto path = directory / "sharded.bundle";
    std::vector<std::pair<std::string, std::string>> sections;
    sections.emplace_back("ngram_layout.json",
                          nlohmann::json{{"table_rows", 16}, {"shard_rows", {3, 5, 8}}}.dump());
    for (int i = 0; i < 512; ++i) {
        sections.emplace_back("expert." + std::to_string(i) + ".bin", "E");
    }
    sections.emplace_back("ngram.0.e4m3", build_rows_blob(0, 3, 1));
    sections.emplace_back("ngram.1.e4m3", build_rows_blob(3, 5, 1));
    sections.emplace_back("ngram.2.e4m3", build_rows_blob(8, 8, 1));
    write_bundle(path, sections);

    const trtmc::BundleReader reader(path.string());
    trtmc::qwen3_8_flash_next::LexicalTable table(reader);
    const std::vector<std::int64_t> ids{15, 0, 7, 3, 8, 2, 14, 1, 6, 4, 11, 5, 10, 9, 13, 12};
    const auto actual = table.rows(ids);
    check(actual.size() == ids.size() * kRowWidth, "sharded table returns 16 packed rows");
    bool exact = true;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto expected = make_row_bytes(ids[i], 1);
        for (std::size_t b = 0; b < kRowWidth; ++b) {
            if (actual[i * kRowWidth + b] != expected[b]) {
                exact = false;
                break;
            }
        }
    }
    check(exact, "sharded table matches exact row bytes across shards");

    bool bad_count = false;
    try {
        (void)table.rows({0, 1, 2});
    } catch (const std::invalid_argument&) {
        bad_count = true;
    }
    check(bad_count, "lexical table rejects non-multiple-of-16 id count");

    for (const std::int64_t invalid_id : {std::int64_t{-1}, std::int64_t{16}}) {
        std::vector<std::int64_t> bad_ids(16, 0);
        bad_ids[7] = invalid_id;
        bool rejected = false;
        try {
            (void)table.rows(bad_ids);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        check(rejected, "lexical table rejects out-of-range row id");
    }
}

void test_legacy_table_and_file_replacement(const std::filesystem::path& directory) {
    const auto live = directory / "legacy.bundle";
    const auto next = directory / "legacy_next.bundle";
    const std::string layout = nlohmann::json{{"table_rows", 4}}.dump();
    write_bundle(live,
                 {{"ngram_layout.json", layout}, {"ngram_e4m3.bin", build_rows_blob(0, 4, 7)}});
    write_bundle(next,
                 {{"ngram_layout.json", layout}, {"ngram_e4m3.bin", build_rows_blob(0, 4, 99)}});

    const trtmc::BundleReader reader(live.string());
    trtmc::qwen3_8_flash_next::LexicalTable table(reader);
    std::filesystem::rename(next, live);

    const std::vector<std::int64_t> ids(16, 2);
    const auto actual = table.rows(ids);
    const auto expected = make_row_bytes(2, 7);
    bool pinned_original = actual.size() == 16 * kRowWidth;
    for (std::size_t i = 0; i < 16 && pinned_original; ++i) {
        for (std::size_t b = 0; b < kRowWidth; ++b) {
            if (actual[i * kRowWidth + b] != expected[b]) {
                pinned_original = false;
                break;
            }
        }
    }
    check(pinned_original, "legacy table keeps reading original file after atomic replacement");
}

void test_missing_and_truncated_shards(const std::filesystem::path& directory) {
    const auto missing_path = directory / "missing.bundle";
    write_bundle(missing_path, {{"ngram_layout.json",
                                 nlohmann::json{{"table_rows", 4}, {"shard_rows", {2, 2}}}.dump()},
                                {"ngram.0.e4m3", build_rows_blob(0, 2, 1)}});
    bool rejected_missing = false;
    try {
        const trtmc::BundleReader reader(missing_path.string());
        trtmc::qwen3_8_flash_next::LexicalTable table(reader);
    } catch (const std::runtime_error&) {
        rejected_missing = true;
    }
    check(rejected_missing, "lexical table rejects missing shard section");

    const auto trunc_path = directory / "truncated.bundle";
    write_bundle(trunc_path, {{"ngram_layout.json",
                               nlohmann::json{{"table_rows", 4}, {"shard_rows", {2, 2}}}.dump()},
                              {"ngram.0.e4m3", build_rows_blob(0, 2, 1)},
                              {"ngram.1.e4m3", build_rows_blob(2, 2, 1)}});
    const trtmc::BundleReader trunc_reader(trunc_path.string());
    trtmc::qwen3_8_flash_next::LexicalTable trunc_table(trunc_reader);
    const auto original_size = std::filesystem::file_size(trunc_path);
    std::filesystem::resize_file(trunc_path, original_size - 80);
    bool rejected_trunc = false;
    try {
        (void)trunc_table.rows(std::vector<std::int64_t>(16, 3));
    } catch (const std::runtime_error&) {
        rejected_trunc = true;
    }
    check(rejected_trunc, "lexical table detects post-open shard truncation");
}

} // namespace

int main() {
    const auto directory = temp_dir();
    test_sharded_and_many_sections(directory);
    test_legacy_table_and_file_replacement(directory);
    test_missing_and_truncated_shards(directory);
    std::filesystem::remove_all(directory);
    std::cerr << (failures == 0 ? "ALL PASSED\n" : "SOME FAILED\n");
    return failures;
}

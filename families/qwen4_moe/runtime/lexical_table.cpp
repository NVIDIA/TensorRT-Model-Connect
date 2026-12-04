/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "lexical_table.h"

#include "json_util.h"

#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace trtmc::qwen4_moe {
namespace fs = std::filesystem;

std::vector<std::uint16_t> read_ple_bf16_rows(std::istream& source, std::uint64_t section_start,
                                              std::uint64_t section_bytes, std::size_t head_dim,
                                              std::size_t num_heads,
                                              const std::vector<std::int64_t>& row_ids) {
    if (head_dim == 0 || num_heads == 0 ||
        head_dim > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t))
        throw std::invalid_argument("Invalid Qwen4-MoE PLE head dimensions");
    const std::size_t row_bytes = head_dim * sizeof(std::uint16_t);
    constexpr std::uint64_t kMaxOff =
        static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
    if (section_bytes == 0 || section_bytes % row_bytes != 0 || section_start > kMaxOff ||
        section_bytes > kMaxOff - section_start)
        throw std::invalid_argument("Invalid Qwen4-MoE BF16 lexical table extent");
    if (row_ids.empty() || row_ids.size() % num_heads != 0 ||
        row_ids.size() > std::vector<std::uint16_t>().max_size() / head_dim)
        throw std::invalid_argument("Invalid Qwen4-MoE lexical head-row count");
    const std::uint64_t table_rows = section_bytes / row_bytes;
    for (const std::int64_t id : row_ids) {
        if (id < 0 || static_cast<std::uint64_t>(id) >= table_rows)
            throw std::out_of_range("Qwen4-MoE lexical row id outside table");
    }
    std::vector<std::uint16_t> result(row_ids.size() * head_dim);
    for (std::size_t i = 0; i < row_ids.size(); ++i) {
        const std::uint64_t pos =
            section_start + static_cast<std::uint64_t>(row_ids[i]) * row_bytes;
        source.seekg(static_cast<std::streamoff>(pos));
        if (!source.read(reinterpret_cast<char*>(result.data() + i * head_dim),
                         static_cast<std::streamsize>(row_bytes)))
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

    fs::path parent = fs::temp_directory_path();
    std::error_code ec;
    const auto temp_space = fs::space(parent, ec);
    if (ec || temp_space.available < bytes_) {
        const fs::path bundle_dir = fs::path(bundle.path()).parent_path();
        ec.clear();
        const auto fallback_space = fs::space(bundle_dir.empty() ? fs::path(".") : bundle_dir, ec);
        if (!ec && fallback_space.available >= bytes_) {
            parent = bundle_dir.empty() ? fs::path(".") : bundle_dir;
        } else {
            throw std::runtime_error(
                "Not enough temporary disk space to extract Qwen4-MoE lexical table");
        }
    }

    std::random_device rd;
    for (int attempt = 0; attempt < 16 && directory_.empty(); ++attempt) {
        const fs::path trial =
            parent / ("trtmc-qwen4-ngram-" + std::to_string(rd()) + "-" + std::to_string(rd()));
        std::error_code mkdir_ec;
        if (fs::create_directory(trial, mkdir_ec))
            directory_ = trial;
    }
    if (directory_.empty())
        throw std::runtime_error("Cannot create temporary directory for Qwen4-MoE lexical table");

    try {
        fs::permissions(directory_, fs::perms::owner_all, fs::perm_options::replace);
        const fs::path file_path = directory_ / "rows.bin";
        std::ofstream out(file_path, std::ios::binary);
        if (!out)
            throw std::runtime_error("Cannot open temporary file for Qwen4-MoE lexical table");
        bundle.copy_section("ngram_bf16.bin", out);
        out.close();
        if (!out || fs::file_size(file_path) != bytes_)
            throw std::runtime_error("Incomplete Qwen4-MoE lexical table extraction");
        stream_.open(file_path, std::ios::binary);
        if (!stream_)
            throw std::runtime_error("Cannot reopen extracted Qwen4-MoE lexical table");
    } catch (...) {
        cleanup();
        throw;
    }
}

LexicalTable::~LexicalTable() {
    cleanup();
}

void LexicalTable::cleanup() noexcept {
    if (stream_.is_open())
        stream_.close();
    std::error_code ignored;
    if (!directory_.empty())
        fs::remove_all(directory_, ignored);
}

std::vector<std::uint16_t> LexicalTable::rows(const std::vector<std::int64_t>& ids) {
    stream_.clear();
    return read_ple_bf16_rows(stream_, 0, bytes_, head_dim_, num_heads_, ids);
}

} // namespace trtmc::qwen4_moe

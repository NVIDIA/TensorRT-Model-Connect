/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "lexical_table.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::qwen4_moe_fp8 {
namespace {
constexpr char kSection[] = "ngram_e4m3.bin";
constexpr std::uint64_t kWidth = 128;
constexpr std::size_t kHeads = 16;
} // namespace

LexicalTable::LexicalTable(const BundleReader& bundle) : reader_(bundle) {
    const auto* section = reader_.find_section(kSection);
    const auto raw = reader_.read_section("ngram_layout.json");
    const auto count = nlohmann::json::parse(raw.begin(), raw.end()).at("table_rows");
    if (!section || !count.is_number_unsigned())
        throw std::runtime_error("Invalid Qwen4 FP8 lexical table metadata");
    row_count_ = count.get<std::uint64_t>();
    if (!row_count_ || row_count_ > std::numeric_limits<std::uint64_t>::max() / kWidth ||
        section->length != row_count_ * kWidth)
        throw std::runtime_error("Invalid Qwen4 FP8 lexical table section length");
}

std::vector<std::uint8_t> LexicalTable::rows(const std::vector<std::int64_t>& ids) const {
    std::vector<std::uint8_t> result;
    if (ids.size() % kHeads || ids.size() > result.max_size() / kWidth)
        throw std::invalid_argument("Invalid Qwen4 FP8 lexical head-row count");
    for (const auto id : ids)
        if (id < 0 || static_cast<std::uint64_t>(id) >= row_count_)
            throw std::out_of_range("Qwen4 FP8 lexical row is outside the table");
    result.reserve(ids.size() * kWidth);
    for (const auto id : ids) {
        const auto row =
            reader_.read_section_range(kSection, static_cast<std::uint64_t>(id) * kWidth, kWidth);
        if (std::any_of(row.begin(), row.end(),
                        [](unsigned char byte) { return (byte & 0x7fU) == 0x7fU; }))
            throw std::runtime_error("Qwen4 FP8 lexical row contains a nonfinite value");
        result.insert(result.end(), row.begin(), row.end());
    }
    return result;
}
} // namespace trtmc::qwen4_moe_fp8

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "lexical_table.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::qwen3_8_flash_next {
namespace {
constexpr std::uint64_t row_width = 160;
}
LexicalTable::LexicalTable(const BundleReader& bundle) {
    const auto raw = bundle.read_section("ngram_layout.json");
    const auto layout = nlohmann::json::parse(raw.begin(), raw.end());
    const auto total = layout.at("table_rows").get<std::int64_t>();
    if (total <= 0 ||
        static_cast<std::uint64_t>(total) > std::numeric_limits<std::uint64_t>::max() / row_width)
        throw std::runtime_error("Invalid Flash-Next lexical table size");
    const bool sharded = layout.contains("shard_rows");
    const auto counts = sharded ? layout.at("shard_rows").get<std::vector<std::int64_t>>()
                                : std::vector<std::int64_t>{total};
    shards_.reserve(counts.size());
    ends_.reserve(counts.size());
    std::int64_t end = 0;
    for (auto count : counts) {
        if (count <= 0 || count > total - end)
            throw std::runtime_error("Invalid Flash-Next lexical shard size");
        const auto name =
            sharded ? "ngram." + std::to_string(shards_.size()) + ".e4m3" : "ngram_e4m3.bin";
        const auto* info = bundle.find_section(name);
        if (!info || info->length != static_cast<std::uint64_t>(count) * row_width)
            throw std::runtime_error("Invalid Flash-Next lexical section: " + name);
        shards_.push_back(bundle.open_section(name));
        ends_.push_back(end += count);
    }
    if (end != total)
        throw std::runtime_error("Incomplete Flash-Next lexical table");
}
std::vector<std::uint8_t> LexicalTable::rows(const std::vector<std::int64_t>& ids) {
    if (ids.size() % 16 || ids.size() > std::vector<std::uint8_t>().max_size() / row_width)
        throw std::invalid_argument("Invalid Flash-Next FP8 head-row count");
    std::vector<std::uint8_t> out(ids.size() * row_width);
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        if (id < 0 || id >= ends_.back())
            throw std::out_of_range("Flash-Next FP8 row outside table");
        const size_t shard = std::upper_bound(ends_.begin(), ends_.end(), id) - ends_.begin();
        const auto offset =
            static_cast<std::uint64_t>(id - (shard ? ends_[shard - 1] : 0)) * row_width;
        shards_[shard].read_range_into(offset, reinterpret_cast<char*>(out.data() + i * row_width),
                                       row_width);
    }
    return out;
}
} // namespace trtmc::qwen3_8_flash_next

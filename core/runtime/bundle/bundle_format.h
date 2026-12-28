/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Internal bundle format: read .bundle files.
// Format:
//   Bytes 0-7:    Magic "BUNDLE\x01\x00"
//   Bytes 8-15:   uint64_t json_header_length (LE)
//   Bytes 16..N:  JSON metadata header (UTF-8)
//   Bytes N..EOF: Binary sections referenced by offset in the header

#include "trtmc/bundle.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc {

// Magic bytes for .bundle files.
static constexpr unsigned char kBundleMagic[8] = {'B', 'U', 'N', 'D', 'L', 'E', '\x01', '\0'};
static constexpr std::size_t kBundleHeaderOffset = 16; // 8 magic + 8 length

inline constexpr std::size_t kEmptySectionSlot = std::numeric_limits<std::size_t>::max();
inline constexpr std::size_t kMaxSectionIndexProbeLength = 64;
inline constexpr std::size_t kMaxSectionIndexAvgProbes = 8;

// Mix all bits of std::hash<std::string_view> into the low bits used for
// power-of-two bucket masking. Assumes local trusted bundles.
inline std::size_t section_name_hash(std::string_view name) noexcept {
    std::uint64_t h = static_cast<std::uint64_t>(std::hash<std::string_view>{}(name));
    h ^= h >> 33U;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33U;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33U;
    return static_cast<std::size_t>(h);
}

struct SectionNameHash {
    std::size_t operator()(std::string_view name) const noexcept { return section_name_hash(name); }
};

inline std::size_t max_section_index_build_probes(std::size_t section_count) noexcept {
    if (section_count == 0)
        return 0;
    const std::size_t max_count =
        std::numeric_limits<std::size_t>::max() / kMaxSectionIndexAvgProbes;
    if (section_count >= max_count)
        return std::numeric_limits<std::size_t>::max();
    return std::max<std::size_t>(kMaxSectionIndexProbeLength,
                                 section_count * kMaxSectionIndexAvgProbes);
}

// Bounded open-addressed section-name index offering average O(1) lookup for
// local trusted bundles. If construction hits either the per-key probe cap
// (kMaxSectionIndexProbeLength) or the total build-probe budget
// (max_section_index_build_probes), construction stops with O(N) hash work and
// falls back to O(log N) binary search over sorted section names.
struct SectionNameIndex {
    std::vector<std::size_t> slots;
    std::vector<std::size_t> sorted_order;
    std::size_t max_probe_len{0};
    std::size_t build_probes{0};
    bool use_binary_search{false};

    template <typename Hash = SectionNameHash>
    const BundleSectionInfo* find(const std::vector<BundleSectionInfo>& sections,
                                  std::string_view name, Hash hash = Hash{}) const
        noexcept(noexcept(hash(name))) {
        if (sections.empty())
            return nullptr;
        if (use_binary_search)
            return find_binary_search(sections, name);
        return find_hash(sections, name, hash);
    }

  private:
    const BundleSectionInfo* find_binary_search(const std::vector<BundleSectionInfo>& sections,
                                                std::string_view name) const noexcept {
        if (sorted_order.empty()) {
            const auto it = std::lower_bound(
                sections.begin(), sections.end(), name,
                [](const BundleSectionInfo& section, std::string_view key) noexcept {
                    return std::string_view(section.name) < key;
                });
            return (it != sections.end() && it->name == name) ? &(*it) : nullptr;
        }
        const auto it =
            std::lower_bound(sorted_order.begin(), sorted_order.end(), name,
                             [&sections](std::size_t idx, std::string_view key) noexcept {
                                 return std::string_view(sections[idx].name) < key;
                             });
        return (it != sorted_order.end() && sections[*it].name == name) ? &sections[*it] : nullptr;
    }

    template <typename Hash>
    const BundleSectionInfo* find_hash(const std::vector<BundleSectionInfo>& sections,
                                       std::string_view name, Hash hash) const
        noexcept(noexcept(hash(name))) {
        if (slots.empty() || max_probe_len == 0)
            return nullptr;
        const std::size_t mask = slots.size() - 1;
        const std::size_t start = hash(name) & mask;
        for (std::size_t step = 0; step < max_probe_len; ++step) {
            const std::size_t slot = slots[(start + step) & mask];
            if (slot == kEmptySectionSlot)
                return nullptr;
            if (sections[slot].name == name)
                return &sections[slot];
        }
        return nullptr;
    }
};

inline void enable_section_index_binary_search(SectionNameIndex& index,
                                               const std::vector<BundleSectionInfo>& sections) {
    index.slots.clear();
    index.max_probe_len = 0;
    index.use_binary_search = true;
    const bool sorted =
        std::is_sorted(sections.begin(), sections.end(),
                       [](const BundleSectionInfo& a, const BundleSectionInfo& b) noexcept {
                           return a.name < b.name;
                       });
    if (sorted)
        return;
    index.sorted_order.resize(sections.size());
    for (std::size_t i = 0; i < sections.size(); ++i)
        index.sorted_order[i] = i;
    std::sort(index.sorted_order.begin(), index.sorted_order.end(),
              [&sections](std::size_t lhs, std::size_t rhs) noexcept {
                  return sections[lhs].name < sections[rhs].name;
              });
}

inline std::size_t section_index_capacity(std::size_t section_count) noexcept {
    constexpr std::size_t kMaxPowerOfTwo = std::size_t{1}
                                           << (std::numeric_limits<std::size_t>::digits - 1);
    if (section_count > kMaxPowerOfTwo / 2)
        return 0;
    std::size_t capacity = 16;
    const std::size_t target_capacity = section_count * 2;
    while (capacity < target_capacity)
        capacity <<= 1U;
    return capacity;
}

inline bool insert_section_index_slot(SectionNameIndex& index, std::size_t section_idx,
                                      std::size_t start_pos, std::size_t mask,
                                      std::size_t probe_budget) noexcept {
    std::size_t pos = start_pos;
    for (std::size_t probe_len = 1; probe_len <= kMaxSectionIndexProbeLength; ++probe_len) {
        if (index.build_probes == probe_budget)
            return false;
        ++index.build_probes;
        if (index.slots[pos] == kEmptySectionSlot) {
            index.slots[pos] = section_idx;
            if (probe_len > index.max_probe_len)
                index.max_probe_len = probe_len;
            return true;
        }
        pos = (pos + 1) & mask;
    }
    return false;
}

template <typename Hash = SectionNameHash>
SectionNameIndex build_section_name_index(const std::vector<BundleSectionInfo>& sections,
                                          Hash hash = Hash{}) {
    SectionNameIndex index;
    if (sections.empty())
        return index;
    const std::size_t capacity = section_index_capacity(sections.size());
    if (capacity == 0) {
        enable_section_index_binary_search(index, sections);
        return index;
    }
    index.slots.assign(capacity, kEmptySectionSlot);
    const std::size_t mask = capacity - 1;
    const std::size_t probe_budget = max_section_index_build_probes(sections.size());
    for (std::size_t i = 0; i < sections.size(); ++i) {
        if (!insert_section_index_slot(index, i, hash(sections[i].name) & mask, mask,
                                       probe_budget)) {
            enable_section_index_binary_search(index, sections);
            return index;
        }
    }
    return index;
}

} // namespace trtmc

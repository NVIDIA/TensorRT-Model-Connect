/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::inkling2_loop {

enum class ExpertFormat {
    kNvfp4,
    kMxfp8,
};

struct ExpertGeometry {
    std::int32_t hidden_size{0};
    std::int32_t moe_intermediate_size{0};
    std::int32_t num_experts{0};
    std::int32_t num_experts_per_tok{0};
    ExpertFormat format{ExpertFormat::kNvfp4};
};

// Byte-bounded LRU host cache for compressed quantized expert records.
class BoundedExpertCache {
  public:
    explicit BoundedExpertCache(std::size_t max_bytes) : max_bytes_(max_bytes) {
        if (max_bytes_ == 0U)
            throw std::invalid_argument("BoundedExpertCache max_bytes must be positive");
    }

    const std::vector<char>& get_or_load(std::uint32_t key,
                                         const std::function<std::vector<char>()>& loader) {
        const auto it = index_.find(key);
        if (it != index_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->second;
        }
        auto data = loader();
        const std::size_t nbytes = data.size();
        if (nbytes > max_bytes_)
            throw std::invalid_argument(
                "Inkling2-Loop expert record exceeds host expert cache budget");
        while (!lru_.empty() && current_bytes_ + nbytes > max_bytes_) {
            const auto& victim = lru_.back();
            current_bytes_ -= victim.second.size();
            index_.erase(victim.first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, std::move(data));
        index_.emplace(key, lru_.begin());
        current_bytes_ += nbytes;
        return lru_.front().second;
    }

    std::size_t bytes() const noexcept { return current_bytes_; }
    std::size_t size() const noexcept { return lru_.size(); }
    bool contains(std::uint32_t key) const noexcept { return index_.count(key) != 0U; }

  private:
    using List = std::list<std::pair<std::uint32_t, std::vector<char>>>;
    std::size_t max_bytes_{0};
    std::size_t current_bytes_{0};
    List lru_;
    std::unordered_map<std::uint32_t, List::iterator> index_;
};

// Validate a compressed NVFP4 or MXFP8 expert record (magic, size, non-NaN, finite decoded range).
void validate_expert_record(const std::vector<char>& packed, const ExpertGeometry& geom,
                            std::int32_t expert_id);

// Execute all selected routed experts for a chunk of tokens using the shared NVFP4/MXFP8 TRT
// engine. Set prevalidated=true only when load() already validated records via
// validate_expert_record on cache insertion.
std::vector<std::uint16_t> run_experts(
    ITrtModule& module, const ExpertGeometry& geom, const Tensor& tokens, const Tensor& selected,
    const std::function<const std::vector<char>&(std::int32_t)>& load, bool prevalidated = false);

} // namespace trtmc::inkling2_loop

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/mirage/runtime/image_preprocess.h"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace trtmc::mirage {

struct Proposal {
    float score{0.0F};
    std::int32_t row{0};
    std::int32_t col{0};
    std::array<float, 4> norm_box{};
    std::array<std::int32_t, 4> bbox{};
    std::int32_t ref_id{0};
    bool is_text{false};
};

struct MemoryPlan {
    std::vector<Proposal> objects;
    std::vector<Proposal> texts;
    // Padded inputs for cross_kv.plan: [96, 192], [96, 512], [96]
    std::vector<float> slot_features;
    std::vector<float> slot_pooled;
    std::vector<std::int32_t> slot_ref_ids;
    // Validity mask (0/1 int32) for decoder cross-attention [352]
    std::vector<std::int32_t> cross_valid;
    // Allowed vocabulary mask [vocab_size]
    std::vector<std::uint8_t> allowed_vocab;
    // Map from ref_id -> [x1, y1, x2, y2] (0..1000 integer coordinates)
    std::unordered_map<std::int32_t, std::array<std::int32_t, 4>> ref_bboxes;
};

struct ProposalConfig {
    std::int32_t canvas{512};
    std::int32_t dim{512};
    std::int32_t dense_dim{128};
    std::int32_t coarse_grid{16};
    std::int32_t max_objects{64};
    std::int32_t max_text_lines{32};
    std::int32_t vocab_size{8299};
    std::int32_t ref_base{8203};
    std::int32_t lang_tag_start{8192};
    std::int32_t pad_id{0};
    std::int32_t bos_id{2};
    std::int32_t unk_id{3};
    float conf{0.3F};
    float text_conf{0.3F};
};

MemoryPlan build_memory_plan(const float* encoder_memory, const float* dense_map,
                             const float* det_map, const LetterboxResult& lb,
                             const ProposalConfig& cfg);

} // namespace trtmc::mirage

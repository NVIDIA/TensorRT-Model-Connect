/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/geometry.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

std::string valid_json() {
    return R"({
        "tensor_parallel_size": 1,
        "max_text_len": 256,
        "max_voice_len": 256,
        "max_style_len": 256,
        "max_caption_len": 256,
        "max_ctx_len": 768,
        "max_latent_frames": 1500,
        "min_latent_frames": 25,
        "max_cfg_batch": 5,
        "latent_dim": 32,
        "model_dim": 1280,
        "num_layers": 12,
        "num_heads": 20,
        "head_dim": 64,
        "text_dim": 512,
        "caption_dim": 512,
        "duration_hidden_dim": 1024,
        "norm_eps": 1e-5,
        "sample_rate": 48000,
        "hop_length": 1920,
        "vocab_size": 102414,
        "base_vocab_size": 102400,
        "bos_token_id": 1,
        "pad_token_id": 3,
        "unk_token_id": 0,
        "text_add_bos": true,
        "scope_open_ids": [102400, 102402],
        "scope_close_ids": [102401, 102403]
    })";
}

} // namespace

int main() {
    using namespace trtmc::irodori_tts;
    const auto cfg = parse_runtime_config(valid_json());
    if (cfg.model_dim != 1280 || cfg.num_layers != 12 || cfg.sample_rate != 48000 ||
        cfg.scope_open_ids.size() != 2) {
        std::cerr << "Unexpected parsed RuntimeConfig values\n";
        return 1;
    }

    auto expect_reject = [](const std::string& payload, const char* label) -> bool {
        try {
            (void)parse_runtime_config(payload);
            std::cerr << "Expected rejection for " << label << '\n';
            return false;
        } catch (const std::exception&) {
            return true;
        }
    };

    auto bad_tp = nlohmann::json::parse(valid_json());
    bad_tp["tensor_parallel_size"] = 2;
    if (!expect_reject(bad_tp.dump(), "tensor_parallel_size==2"))
        return 1;

    // Embedded NUL and trailing garbage must be rejected.
    std::string nul_payload = valid_json();
    nul_payload.push_back('\0');
    if (!expect_reject(nul_payload, "embedded NUL"))
        return 1;
    if (!expect_reject(valid_json() + " trailing", "trailing bytes"))
        return 1;

    // Head upper bounds must reject oversized num_heads and head_dim even when geometry and KV
    // budget are otherwise valid.
    auto bad_heads = nlohmann::json::parse(valid_json());
    bad_heads["num_heads"] = kMaxHeadsLimit + 2;
    bad_heads["head_dim"] = 2;
    bad_heads["model_dim"] = (kMaxHeadsLimit + 2) * 2;
    if (!expect_reject(bad_heads.dump(), "num_heads > kMaxHeadsLimit"))
        return 1;
    auto bad_head_dim = nlohmann::json::parse(valid_json());
    bad_head_dim["num_heads"] = 2;
    bad_head_dim["head_dim"] = kMaxHeadDimLimit + 2;
    bad_head_dim["model_dim"] = 2 * (kMaxHeadDimLimit + 2);
    bad_head_dim["num_layers"] = 2;
    if (!expect_reject(bad_head_dim.dump(), "head_dim > kMaxHeadDimLimit"))
        return 1;

    // unk_token_id must lie within base_vocab_size, not added scope token IDs.
    auto bad_unk = nlohmann::json::parse(valid_json());
    bad_unk["unk_token_id"] = 102400;
    if (!expect_reject(bad_unk.dump(), "unk_token_id >= base_vocab_size"))
        return 1;

    auto bad_sr = nlohmann::json::parse(valid_json());
    bad_sr["sample_rate"] = 1000;
    if (!expect_reject(bad_sr.dump(), "sample_rate < 8000"))
        return 1;

    auto bad_scope = nlohmann::json::parse(valid_json());
    bad_scope["scope_open_ids"] = {10, 11};
    bad_scope["scope_close_ids"] = {12, 13};
    if (!expect_reject(bad_scope.dump(), "scope ID below base_vocab_size"))
        return 1;

    // max_cfg_batch < 5 cannot cover all guidance branches and must be rejected.
    auto bad_cfg_batch = nlohmann::json::parse(valid_json());
    bad_cfg_batch["max_cfg_batch"] = 1;
    if (!expect_reject(bad_cfg_batch.dump(), "max_cfg_batch==1"))
        return 1;
    bad_cfg_batch["max_cfg_batch"] = 4;
    if (!expect_reject(bad_cfg_batch.dump(), "max_cfg_batch==4"))
        return 1;

    // Separate voice/style caption limits must stay consistent with max_caption_len and
    // max_ctx_len.
    auto bad_cap = nlohmann::json::parse(valid_json());
    bad_cap["max_voice_len"] = 64;
    bad_cap["max_style_len"] = 128;
    bad_cap["max_caption_len"] = 256;
    if (!expect_reject(bad_cap.dump(), "mismatched max_caption_len"))
        return 1;
    auto bad_ctx = nlohmann::json::parse(valid_json());
    bad_ctx["max_ctx_len"] = 512;
    if (!expect_reject(bad_ctx.dump(), "max_ctx_len < text + voice + style"))
        return 1;

    // Too many scope pairs (> 64) must be rejected.
    auto many_scopes = nlohmann::json::parse(valid_json());
    many_scopes["vocab_size"] = 102600;
    nlohmann::json open_ids = nlohmann::json::array();
    nlohmann::json close_ids = nlohmann::json::array();
    for (int i = 0; i < 65; ++i) {
        open_ids.push_back(102400 + 2 * i);
        close_ids.push_back(102401 + 2 * i);
    }
    many_scopes["scope_open_ids"] = open_ids;
    many_scopes["scope_close_ids"] = close_ids;
    if (!expect_reject(many_scopes.dump(), "scope pairs > 64"))
        return 1;

    std::vector<float> vals{1.0F, 2.0F, 0.5F, -0.5F, 3.25F};
    std::vector<char> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    const auto head = parse_unit_head(bytes, 2);
    if (head.norm_weight.size() != 2 || head.proj_weight.size() != 2 ||
        std::fabs(head.norm_weight[0] - 1.0F) > 1e-6F ||
        std::fabs(head.norm_weight[1] - 2.0F) > 1e-6F ||
        std::fabs(head.proj_weight[0] - 0.5F) > 1e-6F ||
        std::fabs(head.proj_weight[1] - (-0.5F)) > 1e-6F ||
        std::fabs(head.proj_bias - 3.25F) > 1e-6F) {
        std::cerr << "Unexpected parsed DurationUnitHead\n";
        return 1;
    }

    // Isolate kMaxDurationHiddenLimit with exact-size buffers: in-range passes, +1 fails.
    {
        const std::vector<char> max_ok(
            static_cast<std::size_t>(2 * kMaxDurationHiddenLimit + 1) * sizeof(float), 0);
        const auto parsed_max = parse_unit_head(max_ok, kMaxDurationHiddenLimit);
        if (static_cast<std::int64_t>(parsed_max.norm_weight.size()) != kMaxDurationHiddenLimit) {
            std::cerr << "Expected adjacent in-range unit head to parse\n";
            return 1;
        }
        const std::int64_t over_limit = kMaxDurationHiddenLimit + 1;
        const std::vector<char> exact_over(
            static_cast<std::size_t>(2 * over_limit + 1) * sizeof(float), 0);
        bool over_rejected = false;
        try {
            (void)parse_unit_head(exact_over, over_limit);
        } catch (const std::runtime_error&) {
            over_rejected = true;
        }
        if (!over_rejected) {
            std::cerr << "Expected rejection of duration_hidden_dim == kMaxDurationHiddenLimit+1\n";
            return 1;
        }
    }

    // Derived aggregate KV bytes (> 1 GiB) must be rejected even when a single KV tensor is < 2
    // GiB.
    {
        auto huge_kv = nlohmann::json::parse(valid_json());
        huge_kv["num_layers"] = 24;
        huge_kv["max_cfg_batch"] = 5;
        huge_kv["num_heads"] = 20;
        huge_kv["head_dim"] = 64;
        huge_kv["model_dim"] = 1280;
        huge_kv["max_text_len"] = 256;
        huge_kv["max_voice_len"] = 256;
        huge_kv["max_style_len"] = 256;
        huge_kv["max_caption_len"] = 256;
        huge_kv["max_ctx_len"] = 1024;
        if (!expect_reject(huge_kv.dump(), "aggregate live KV bytes > 1 GiB"))
            return 1;
    }

    // Duplicate JSON keys must be rejected even when both values fit every other constraint.
    {
        std::string raw = valid_json();
        const std::size_t brace = raw.find('{');
        raw.insert(brace + 1, "\"max_text_len\": 128, ");
        if (!expect_reject(raw, "duplicate runtime.json key"))
            return 1;
    }
    return 0;
}

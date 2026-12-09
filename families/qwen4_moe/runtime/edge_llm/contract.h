/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/bundle.h"
#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <istream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <tensorrt_edgellm/sampler/sampling.h>
#include <vector>

namespace trtmc::qwen4_moe::edge_llm {

inline constexpr const char* kRelease = "0.12.1";
inline constexpr const char* kRevision = "23aa9e4da4a549f15cf0357e0ab1b1d26071132e";

inline int decode_reserve(const nlohmann::json& m) {
    if (m.at("execution_variant") == "dflash")
        return std::max(8, m.value("verify_nodes", 8));
    return m.at("execution_variant") == "mtp" ? m.at("mtp_seq_len").get<int>() : 1;
}

// Older local bundles only recorded the engine limit. Keep their usable
// prefix range without accepting a prompt that leaves zero output tokens.
inline int usable_prompt_limit(const nlohmann::json& m) {
    return std::min(m.at("max_input_length").get<int>(),
                    m.at("max_sequence_length").get<int>() - decode_reserve(m) - 1);
}

inline std::string os_version(std::istream& release, std::string kernel_release) {
    std::string line;
    while (std::getline(release, line)) {
        if (line.compare(0, 11, "VERSION_ID=") != 0)
            continue;
        kernel_release = line.substr(11);
        if (kernel_release.size() >= 2 &&
            (kernel_release.front() == '"' || kernel_release.front() == '\'') &&
            kernel_release.back() == kernel_release.front())
            kernel_release = kernel_release.substr(1, kernel_release.size() - 2);
    }
    return kernel_release;
}

inline void validate_marker(const nlohmann::json& m, const BundleInfo& info) {
    const auto& task = info.task;
    const int input = m.at("max_input_length").get<int>();
    const int engine_input = m.value("engine_max_input_length", input);
    if (info.family != "qwen4_moe" || info.backend != "trt" ||
        (task != "text_continuation" && task != "images_text_to_text" &&
         task != "video_text_to_text") ||
        m.at("version") != 1 || m.at("task") != task || m.at("edge_release") != kRelease ||
        (!m.at("edge_revision").is_null() && m.at("edge_revision") != kRevision) ||
        (m.value("builder_route", "checkpoint") != "checkpoint" &&
         m.value("builder_route", "checkpoint") != "onnx") ||
        (m.at("weight_format") != "fp16" && m.at("weight_format") != "nvfp4") ||
        (m.at("execution_variant") != "autoregressive" && m.at("execution_variant") != "mtp" &&
         m.at("execution_variant") != "dflash") ||
        (m.at("execution_variant") == "mtp" &&
         (!m.at("mtp_seq_len").is_number_integer() || m.at("mtp_seq_len") < 2 ||
          m.at("mtp_seq_len") > 16 || m.at("mtp_seq_len") > engine_input)) ||
        m.at("max_batch_size") != 1 || !m.at("artifacts").is_array() ||
        m.at("vocab_size").get<int>() < 1 || m.at("max_input_length").get<int>() < 1 ||
        engine_input < input || m.at("max_sequence_length").get<int>() <= engine_input)
        throw std::runtime_error("Invalid Qwen4-MoE Edge bundle contract");
    if (m.at("execution_variant") == "dflash") {
        if ((m.contains("draft_top_k") && !m.at("draft_top_k").is_number_integer()) ||
            (m.contains("verify_nodes") && !m.at("verify_nodes").is_number_integer()))
            throw std::runtime_error("Invalid Qwen4-MoE Edge DFlash2 profile types");
        int k = m.value("draft_top_k", 1), n = m.value("verify_nodes", 8);
        if (k < 1 || k > 16 || n <= k || n > 64 || n > engine_input || (k == 1 && n != 8) ||
            (k > 1 && m.at("weight_format") != "nvfp4"))
            throw std::runtime_error("Invalid Qwen4-MoE Edge DFlash2 profile limits");
    }
    const int usable = usable_prompt_limit(m);
    if (usable < 1 || (m.contains("engine_max_input_length") && input != usable))
        throw std::runtime_error("Qwen4-MoE Edge prompt limit leaves no generation capacity");
}

/// Return whether an artifact is a normalized file below one of the two Edge roots.
inline bool safe_artifact_path(const std::string& name) {
    if (name.find('\\') != std::string::npos || name.find('\0') != std::string::npos)
        return false;
    const std::filesystem::path path(name);
    if (path.is_absolute() || path.filename().empty())
        return false;
    for (const auto& part : path)
        if (part == "." || part == "..")
            return false;
    return path.generic_string() == name &&
           (name.rfind("edge_llm/engine/", 0) == 0 || name.rfind("edge_llm/checkpoint/", 0) == 0);
}

} // namespace trtmc::qwen4_moe::edge_llm

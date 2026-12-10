/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/magpie_tts/runtime/cuda_common.h"
#include "families/magpie_tts/runtime/magpie_config.h"
#include "plugin_helpers.h"

#include <nlohmann/json_fwd.hpp>

namespace trtmc {

std::int32_t magpie_runtime_integer(const nlohmann::json&, const char* name);
MagpieTTSConfig build_magpie_config(const std::string& json);

void allocate_cross_kv_buffers(int32_t num_layers, std::size_t buf_size,
                               std::vector<MagpieCudaBuffer>& cross_k,
                               std::vector<MagpieCudaBuffer>& cross_v);

std::shared_ptr<ITokenizer> make_ipa_tok(const BundleReader& bundle);

} // namespace trtmc

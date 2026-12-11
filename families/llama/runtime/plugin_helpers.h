/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/llama/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::llama {

inline std::int32_t checked_bundle_int32(const nlohmann::json& value, const char* field) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned()
             ? value.get<std::uint64_t>() > INT32_MAX
             : (value.get<std::int64_t>() < INT32_MIN || value.get<std::int64_t>() > INT32_MAX)))
        throw std::runtime_error(std::string("llama runtime.json requires int32 for ") + field);
    return value.get<std::int32_t>();
}
std::vector<char> require_section(const BundleReader& bundle, std::string_view name);
std::string require_text_section(const BundleReader& bundle, std::string_view name);
std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const std::vector<char>& plan,
                                        const char* label);
std::shared_ptr<ITokenizer> create_tokenizer(const BundleReader& bundle);

} // namespace trtmc::llama

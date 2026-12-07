/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/bundle.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace trtmc::minimax_m3 {
class Weights {
  public:
    explicit Weights(BundleReader reader);
    std::vector<float> values(const std::string& name);
    std::vector<float> projection(const std::string& prefix, int n, int k);

  private:
    struct Bytes {
        std::shared_ptr<std::vector<char>> owner;
        const unsigned char* data;
        std::size_t size;
    };
    Bytes bytes(const std::string& name);
    void shape(const std::string& name, const std::vector<int64_t>& expected) const;
    BundleReader reader_;
    nlohmann::json metadata_;
};
} // namespace trtmc::minimax_m3

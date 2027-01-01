/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/bundle.h"
#include "trtmc/runtime/tensor.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::minimax_m2 {
class Weights {
  public:
    explicit Weights(BundleReader reader);
    std::vector<float> values(const std::string& name);
    std::vector<float> projection(const std::string& prefix, int n, int k);
    // A checkpoint tensor as stored, for engines that expand it themselves.
    struct Raw {
        std::shared_ptr<std::vector<char>> owner;
        Tensor tensor;
    };
    Raw raw(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape);
    // Validated E4M3 payload and its FP32 128x128 block scales, neither expanded on the host.
    std::pair<Raw, Raw> packed_projection(const std::string& prefix, int n, int k);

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
} // namespace trtmc::minimax_m2

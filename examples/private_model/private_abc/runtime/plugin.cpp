/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

class PrivateEmbedding final : public trtmc::IEmbedding {
  public:
    explicit PrivateEmbedding(std::unique_ptr<trtmc::ITrtModule> projection)
        : projection_(std::move(projection)) {}

    trtmc::EmbeddingResult embed(const std::string& text) override {
        std::array<float, 3> counts{};
        for (std::size_t i = 0; i < counts.size(); ++i)
            counts[i] = static_cast<float>(std::count(text.begin(), text.end(), "abc"[i]));

        trtmc::Tensor input{counts.data(), {1, 3}, trtmc::DType::kFloat32};
        const auto outputs = projection_->forward({{"counts", input}});
        const auto& values = outputs.at("values");
        if (!values.data || values.dtype != trtmc::DType::kFloat32 ||
            values.shape != std::vector<std::int64_t>{1, 2})
            throw std::runtime_error("projection.plan must return FP32 values[1,2]");
        const auto* data = static_cast<const float*>(values.data);
        return {{data[0], data[1]}, 2};
    }

  private:
    std::unique_ptr<trtmc::ITrtModule> projection_;
};

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto& info = context.reader.info();
    if (info.task != trtmc::IEmbedding::kTask || info.backend != "trt" ||
        context.kv_cache_size_bytes)
        throw std::invalid_argument("private_abc requires trt embedding without a KV cache");

    const auto plan = context.reader.read_section("projection.plan");
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error("Cannot load projection.plan");
    const auto inputs = module->input_info();
    if (inputs.size() != 1 || inputs[0].name != "counts" ||
        inputs[0].dtype != trtmc::DType::kFloat32 ||
        inputs[0].shape != std::vector<std::int64_t>{1, 3})
        throw std::runtime_error("projection.plan must accept FP32 counts[1,3]");
    return new PrivateEmbedding(std::move(module));
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/granitemoehybrid/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trtmc::granitemoehybrid {

struct LayerConfig {
    bool attention;
};

struct PipelineConfig {
    std::int32_t vocab;
    std::int32_t capacity;
    std::int32_t kv_width;
    std::int32_t conv_width;
    std::int32_t conv_taps;
    std::vector<std::int64_t> ssm_shape;
    std::vector<LayerConfig> layers;
    std::vector<std::int32_t> stop_ids;
    DType dtype;
};

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> module, std::unique_ptr<Tokenizer> tokenizer,
             PipelineConfig config);
    const char* task() const noexcept override { return internal::ITextContinuation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView config) override;

  private:
    struct StateBinding {
        DeviceTensor previous;
        DeviceTensor present;
        bool append;
    };

    void add_state(const std::string& input, const std::string& output,
                   const std::vector<std::int64_t>& input_shape,
                   const std::vector<std::int64_t>& output_shape, DType dtype, bool append);
    void reset();
    void advance(std::int32_t id, std::vector<float>* logits);

    std::unique_ptr<ITrtModule> module_;
    std::unique_ptr<Tokenizer> tokenizer_;
    PipelineConfig config_;
    std::vector<StateBinding> state_;
    std::vector<std::int32_t> mask_;
    std::int32_t position_{0};
    std::atomic<bool> active_{false};
};

} // namespace trtmc::granitemoehybrid

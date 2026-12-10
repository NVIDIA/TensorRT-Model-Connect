/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/xlstm/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <memory>
#include <mutex>

namespace trtmc::xlstm {

struct Config {
    std::int32_t layers;
    std::int32_t heads;
    std::int32_t query_head;
    std::int32_t value_head;
    std::int32_t vocab;
    std::int32_t bos;
    std::int32_t eos;
    std::int32_t max_sequence_length;
    bool prepend_bos;
};

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, Tokenizer tokenizer, Config config);
    const char* task() const noexcept override { return ITextContinuation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;

  private:
    struct StateBinding {
        std::string input;
        std::string output;
        std::array<DeviceTensor, 2> banks;
    };
    std::vector<std::int32_t> prefix_ids(const internal::TextSource&) const;
    const float* step(std::int32_t token, std::size_t bank);

    std::mutex mutex_;
    Tokenizer tokenizer_;
    Config config_;
    std::unique_ptr<ITrtModule> engine_;
    std::vector<StateBinding> states_;
};

} // namespace trtmc::xlstm

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/sam3_lite_text/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::sam3_lite_text {
class Pipeline final : public ITextPromptedSegmentation {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>,
             Tokenizer);
    PromptedSegmentationResult segment_prompted_text(const float*, std::int32_t, std::int32_t,
                                                     const std::string&) override;

  private:
    std::unique_ptr<ITrtModule> vision_, text_, core_;
    Tokenizer tokenizer_;
};
} // namespace trtmc::sam3_lite_text

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/edgetam/runtime/image_ops.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trtmc::edgetam {

struct RuntimeMetadata {
    PreprocessConfig preprocess;
    std::int32_t low_res_mask_size{0};
    std::int32_t num_multimask_outputs{0};
    std::int32_t max_prompt_points{0};
    std::int32_t point_pad_value{0};
};

// Strictly parses runtime.json: one JSON object without duplicate keys; exact supported dimensions
// and finite float32 normalization parameters. Throws std::runtime_error otherwise.
RuntimeMetadata parse_runtime_json(const std::vector<char>& data);

class EdgeTamPipeline final : public internal::IModel,
                              public internal::IImagePointsToMasks,
                              public internal::IImageBoxToMasks {
  public:
    EdgeTamPipeline(std::unique_ptr<ITrtModule> vision_encoder,
                    std::unique_ptr<ITrtModule> mask_decoder, RuntimeMetadata metadata,
                    std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagePointsToMasks>(*this),
                internal::bind<internal::IImageBoxToMasks>(*this)};
    }

    internal::MasksResult run(const internal::ImagePointsToMasksRequest& request,
                              internal::ConfigView config) override;
    internal::MasksResult run(const internal::ImageBoxToMasksRequest& request,
                              internal::ConfigView config) override;

  private:
    internal::MasksResult run_prompts(const internal::ImageView& image,
                                      const std::vector<float>& point_coords,
                                      const std::vector<std::int32_t>& point_labels);

    std::unique_ptr<ITrtModule> vision_encoder_;
    std::unique_ptr<ITrtModule> mask_decoder_;
    RuntimeMetadata metadata_;
    std::string primary_task_;
};

} // namespace trtmc::edgetam

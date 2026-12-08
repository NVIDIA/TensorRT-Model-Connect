/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::cosmos2_5 {

struct Geometry {
    std::int32_t frames;
    std::int32_t height;
    std::int32_t width;
    std::array<float, 16> mean;
    std::array<float, 16> stddev;
    std::int32_t model_height{0};
    std::int32_t model_width{0};
    bool fp32_compute{false};

    std::int32_t inference_height() const noexcept { return model_height ? model_height : height; }
    std::int32_t inference_width() const noexcept { return model_width ? model_width : width; }
};

class Guardrails {
  public:
    virtual ~Guardrails() = default;
    virtual void check_prompt(std::string_view text) = 0;
    virtual void check_video(ImageResult& frames) = 0;
};

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const char* section)>;
using Tokenize = std::function<std::vector<std::int32_t>(std::string_view prompt)>;
using EdgeVideo = std::function<std::vector<float>(internal::VideoView, const Geometry&)>;

class Pipeline final : public internal::IModel, public internal::IVideoTextToVideoEdit {
  public:
    Pipeline(Geometry geometry, ModuleLoader load, Tokenize tokens, EdgeVideo edges,
             std::unique_ptr<Guardrails> guardrails, std::string default_negative_prompt = {});

    const char* task() const noexcept override {
        return internal::IVideoTextToVideoEdit::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::VideoTextToVideoEditRequest& request,
                              internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> load(const char* section);

    Geometry geometry_;
    ModuleLoader load_;
    Tokenize tokens_;
    EdgeVideo edges_;
    std::unique_ptr<Guardrails> guardrails_;
    std::string default_negative_prompt_;
    std::array<internal::ConfigField, 4> fields_;
    std::mutex mutex_;
};

} // namespace trtmc::cosmos2_5

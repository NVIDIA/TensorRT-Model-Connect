/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/kandinsky_imagesr/runtime/config.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <vector>

namespace trtmc::kandinsky_imagesr {

class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(RuntimeConfig config, std::unique_ptr<ITrtModule> vae_encoder,
             std::vector<std::unique_ptr<ITrtModule>> dit_chunks,
             std::unique_ptr<ITrtModule> vae_decoder);
    ~Pipeline() override;

    const char* task() const noexcept override {
        return internal::IImagesTextToImageEdit::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override;

    ImageResult run(const internal::ImagesTextToImageEditRequest& request,
                    internal::ConfigView config) override;

  private:
    void validate_engines() const;
    void bind_buffers();
    void run_tile(const std::vector<float>& tile_in, std::int32_t timestep_index, float timestep,
                  std::vector<float>& tile_out);

    RuntimeConfig config_;
    std::vector<internal::ConfigField> config_fields_;
    DeviceTensor d_pixels_;
    DeviceTensor d_timestep_index_;
    DeviceTensor d_timestep_;
    DeviceTensor d_latent_;
    DeviceTensor d_hidden_a_;
    DeviceTensor d_hidden_b_;
    DeviceTensor d_decoder_latent_;
    DeviceTensor d_out_pixels_;
    std::unique_ptr<ITrtModule> vae_encoder_;
    std::vector<std::unique_ptr<ITrtModule>> dit_chunks_;
    std::unique_ptr<ITrtModule> vae_decoder_;
    bool poisoned_{false};
};

} // namespace trtmc::kandinsky_imagesr

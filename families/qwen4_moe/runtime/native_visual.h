/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc::qwen4_moe {

struct NativeVisionConfig {
    std::int32_t hidden{0};
    std::int32_t patch{16};
    std::int32_t temporal{2};
    std::int32_t merge{2};
    std::int32_t positions{2304};
    std::int32_t head_dim{72};
    float theta{10000.0F};
    std::int32_t max_tokens{1024};
    std::int64_t image_min_pixels{65536};
    std::int64_t image_max_pixels{16777216};
    std::int64_t video_min_pixels{4096};
    std::int64_t video_max_pixels{25165824};
    std::array<float, 3> mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> stddev{0.5F, 0.5F, 0.5F};

    DType dtype{DType::kBFloat16};

    void validate() const;
};

struct NativeVisualInputs {
    std::int32_t height{0};
    std::int32_t width{0};
    std::int32_t patch_width{0};
    std::int32_t rotary_width{0};
    std::vector<std::uint16_t> patches; // Model-precision bits
    std::vector<float> rotary_angles;
    std::vector<std::int32_t> position_indices;
    std::vector<float> position_weights;

    DType dtype{DType::kBFloat16};

    TensorMap tensors();
};

struct NativeVisualGroup {
    std::int32_t height{0};
    std::int32_t width{0};
    bool video{false};
    double timestamp{0.0};
    std::vector<std::uint16_t> features; // Model-precision bits [height * width * hidden]
};

std::array<std::int32_t, 2> native_visual_size(const NativeVisionConfig& config,
                                               std::int32_t num_frames, bool video,
                                               std::int32_t height, std::int32_t width);

NativeVisualInputs native_visual_inputs(const NativeVisionConfig& config,
                                        Span<const internal::ImageView> frames, std::int32_t height,
                                        std::int32_t width);

class NativeVisualEncoder {
  public:
    NativeVisualEncoder(std::unique_ptr<ITrtModule> module, NativeVisionConfig config);

    std::vector<NativeVisualGroup> encode(const internal::ImageView& image,
                                          std::int32_t remaining_tokens);
    std::vector<NativeVisualGroup> encode(const internal::VideoView& video,
                                          std::int32_t remaining_tokens);
    const NativeVisionConfig& config() const noexcept { return config_; }

  private:
    std::vector<NativeVisualGroup> encode_frames(Span<const internal::ImageView> frames,
                                                 Span<const double> timestamps, bool video,
                                                 std::int32_t remaining_tokens);

    std::unique_ptr<ITrtModule> module_;
    NativeVisionConfig config_;
};

} // namespace trtmc::qwen4_moe

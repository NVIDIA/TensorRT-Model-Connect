/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::kandinsky6 {

struct RgbImageU8 {
    std::uint32_t height{0};
    std::uint32_t width{0};
    std::vector<std::uint8_t> pixels; // HWC RGB uint8
};

// Preprocess an `ImageView` into NCHW3D `[1, 3, 1, dst_h, dst_w]` float32 in `[-1, 1]`
// matching `Kandinsky6TI2VAPipeline.encode_image`:
// - `ImageFormat::UInt8`: Pillow LANCZOS aspect-preserving center crop + `2*(u8/255)-1`
// - `ImageFormat::Float32`: PyTorch `F.interpolate(mode="nearest")` + `2*v - 1`
std::vector<float> preprocess_reference_image(const internal::ImageView& image,
                                              std::int32_t dst_height, std::int32_t dst_width);

// Streaming temporal tile assembler matching `AutoencoderKLHunyuanVideo._temporal_tiled_decode`
// (retaining only the 4-frame overlap from the previous tile instead of all decoded tiles).
class VaeTemporalTileAssembler {
  public:
    VaeTemporalTileAssembler(std::int32_t num_frames, std::int32_t height, std::int32_t width,
                             bool multi_tile);

    void add_tile(const float* tile_ncthw, std::size_t elem_count, std::int32_t raw_tile_frames);
    std::vector<float> finish();

  private:
    std::int32_t num_frames_{0};
    std::size_t hw_{0};
    bool multi_tile_{false};
    std::size_t tile_idx_{0};
    std::int32_t emitted_{0};
    std::int32_t prev_eff_frames_{0};
    std::vector<float> prev_tail_;
    std::vector<float> thwc_;
};

// Blend overlapping decoded temporal VAE tiles `[1, 3, T_tile, H, W]` into contiguous
// THWC float32 `[num_frames, H, W, 3]` clamped to `[0, 1]`, matching
// `AutoencoderKLHunyuanVideo._temporal_tiled_decode` + `VideoProcessor.postprocess_video`.
std::vector<float> assemble_decoded_video_tiles(const std::vector<std::vector<float>>& tiles_ncthw,
                                                const std::vector<std::int32_t>& tile_out_frames,
                                                std::int32_t num_frames, std::int32_t height,
                                                std::int32_t width);

#ifdef TRTMC_KANDINSKY6_ENABLE_PNG_IO
// Decode a PNG (8-bit RGB or RGBA, dropping alpha to RGB) from memory or a regular file.
RgbImageU8 decode_rgb_png_bytes(const std::vector<std::uint8_t>& bytes);
RgbImageU8 read_rgb_image_file(const std::string& path);

// Encode an HWC float32 `[0, 1]` RGB frame into an in-memory 8-bit RGB PNG buffer.
std::vector<std::uint8_t> encode_rgb_png_bytes(const float* rgb_f32, std::uint32_t height,
                                               std::uint32_t width);
#endif

} // namespace trtmc::kandinsky6

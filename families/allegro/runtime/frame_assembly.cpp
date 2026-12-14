/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/allegro/runtime/frame_assembly.h"

#include "families/allegro/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::allegro {

ImageResult assemble_frames(const Geometry& geometry, const std::vector<float>& latents,
                            const TileDecoder& decode_tile) {
    validate_geometry(geometry);
    const auto& [frames, height, width] = geometry;
    const auto latent_frames = frames / kTemporalScale;
    const auto latent_height = height / kSpatialScale;
    const auto latent_width = width / kSpatialScale;
    const auto latent_count =
        static_cast<std::size_t>(kLatentChannels) * latent_frames * latent_height * latent_width;
    if (latents.size() != latent_count)
        throw std::invalid_argument("Allegro frame assembly has an unexpected latent size");
    const int count_t = 1 + (frames - kTileFrames) / kStrideFrames;
    const int count_h = 1 + (height - kTileSide) / kStrideHeight;
    const int count_w = 1 + (width - kTileSide) / kStrideWidth;
    const int tile_t = kTileFrames / kTemporalScale, tile_s = kTileSide / kSpatialScale;
    ImageResult result;
    result.num_frames = frames;
    result.height = height;
    result.width = width;
    result.channels = 3;
    result.pixels.assign(static_cast<std::size_t>(frames) * height * width * 3, 0.0F);
    std::vector<float> tile(kLatentChannels * tile_t * tile_s * tile_s);
    for (int t = 0; t < count_t; ++t) {
        for (int h = 0; h < count_h; ++h) {
            for (int w = 0; w < count_w; ++w) {
                const int frame_start = t * kStrideFrames;
                const int row_start = h * kStrideHeight;
                const int column_start = w * kStrideWidth;
                auto next = tile.begin();
                for (int c = 0; c < kLatentChannels; ++c) {
                    for (int f = 0; f < tile_t; ++f) {
                        for (int y = 0; y < tile_s; ++y) {
                            const auto source =
                                (((c * latent_frames + frame_start / kTemporalScale + f) *
                                      latent_height +
                                  row_start / kSpatialScale + y) *
                                 latent_width) +
                                column_start / kSpatialScale;
                            next = std::transform(latents.begin() + source,
                                                  latents.begin() + source + tile_s, next,
                                                  [](float value) { return value / kVaeScale; });
                        }
                    }
                }
                const auto decoded = decode_tile(tile.data());
                if (decoded.size() != 3 * kTileFrames * kTileSide * kTileSide)
                    throw std::runtime_error("Allegro decoded tile has an unexpected size");
                for (int f = 0; f < kTileFrames; ++f) {
                    const float wt =
                        blend_weight(f, t, count_t, kTileFrames, kTileFrames - kStrideFrames);
                    for (int y = 0; y < kTileSide; ++y) {
                        const float wh =
                            blend_weight(y, h, count_h, kTileSide, kTileSide - kStrideHeight);
                        for (int x = 0; x < kTileSide; ++x) {
                            const float ww =
                                blend_weight(x, w, count_w, kTileSide, kTileSide - kStrideWidth);
                            const auto pixel =
                                (((f + frame_start) * height + y + row_start) * width + x +
                                 column_start) *
                                3;
                            for (int c = 0; c < 3; ++c) {
                                const auto index =
                                    ((c * kTileFrames + f) * kTileSide + y) * kTileSide + x;
                                result.pixels[pixel + c] += decoded[index] * wt * wh * ww;
                            }
                        }
                    }
                }
            }
        }
    }
    for (auto& value : result.pixels) {
        if (!std::isfinite(value))
            throw std::runtime_error("Allegro tile blending produced non-finite video");
        value = std::clamp(0.5F * value + 0.5F, 0.0F, 1.0F);
    }
    return result;
}

} // namespace trtmc::allegro

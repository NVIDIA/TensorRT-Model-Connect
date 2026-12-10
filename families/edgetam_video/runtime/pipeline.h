/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/edgetam_video/runtime/image_ops.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/tracking.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::edgetam_video {

struct RuntimeMetadata {
    std::string primary_task;
    std::string precision;
    PreprocessConfig preprocess;
    std::int32_t low_res_mask_size{256};
    std::int32_t feature_height{64};
    std::int32_t feature_width{64};
    std::int32_t hidden_dim{256};
    std::int32_t mem_dim{64};
    std::int32_t num_mask_tokens{4};
    std::int32_t num_maskmem{7};
    std::int32_t spatial_memory_tokens_per_frame{512};
    std::int32_t max_points_per_prompt{64};
    std::int32_t max_spatial_memory_frames{32};
    std::int32_t max_object_pointer_tokens{64};
    std::int32_t max_object_pointers_in_encoder{16};
    std::int32_t max_cond_frame_num{-1};
    bool multimask_output_in_sam{true};
    std::int32_t multimask_min_pt_num{0};
    std::int32_t multimask_max_pt_num{1};
    bool multimask_output_for_tracking{true};
    bool dynamic_multimask_via_stability{true};
    float dynamic_multimask_stability_delta{0.05F};
    float dynamic_multimask_stability_thresh{0.98F};
    bool enable_temporal_pos_encoding_for_object_pointers{false};
};

struct RuntimeConstants {
    std::vector<float> no_memory_embedding;     // [hidden_dim]
    std::vector<float> no_object_pointer;       // [hidden_dim]
    std::vector<float> memory_temporal_pos_enc; // [num_maskmem * mem_dim]
    std::vector<float> maskmem_pos_enc;         // [spatial_tokens * mem_dim]
    std::array<float, 16> mask_downsample_weight{};
    float mask_downsample_bias{0.0F};
    std::vector<float> temporal_pe_proj_weight; // [mem_dim * hidden_dim] when enabled
    std::vector<float> temporal_pe_proj_bias;   // [mem_dim] when enabled
};

struct ParsedBundleMetadata {
    RuntimeMetadata metadata;
    RuntimeConstants constants;
};

ParsedBundleMetadata parse_bundle_metadata(const std::vector<char>& runtime_json,
                                           const std::vector<char>& constants_bin);

struct EngineSuite {
    std::unique_ptr<ITrtModule> vision_encoder;
    std::unique_ptr<ITrtModule> memory_attention;
    std::unique_ptr<ITrtModule> mask_decoder;
    std::unique_ptr<ITrtModule> memory_encoder;
};

struct VisionFrameFeatures {
    std::vector<float> feat_s0;      // [1, hidden_dim/8, low_res, low_res]
    std::vector<float> feat_s1;      // [1, hidden_dim/4, low_res/2, low_res/2]
    std::vector<float> vision_feats; // [1, hidden_dim, feat_h, feat_w]
};

struct MaskDecoderOutput {
    std::vector<float> all_masks;        // [num_mask_tokens, low_res, low_res]
    std::vector<float> all_iou_scores;   // [num_mask_tokens]
    std::vector<float> all_obj_pointers; // [num_mask_tokens, hidden_dim]
    float object_score_logit{0.0F};
};

class EdgeTamVideoRuntime final : public internal::IModel,
                                  public internal::IFramesPointsToMaskTracks,
                                  public internal::IFramesBoxToMaskTracks,
                                  public internal::IFramesMaskToMaskTracks {
  public:
    EdgeTamVideoRuntime(EngineSuite engines, RuntimeMetadata metadata, RuntimeConstants constants);

    const char* task() const noexcept override { return metadata_.primary_task.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {
            internal::bind<internal::IFramesPointsToMaskTracks>(*this),
            internal::bind<internal::IFramesBoxToMaskTracks>(*this),
            internal::bind<internal::IFramesMaskToMaskTracks>(*this),
        };
    }

    internal::MaskTrackSessionStart create_points_tracks(internal::VideoView clip,
                                                         const internal::FrameObjectPoints& prompt,
                                                         internal::ConfigView config) override;

    internal::MaskTrackSessionStart create_box_tracks(internal::VideoView clip,
                                                      const internal::FrameObjectBox& prompt,
                                                      internal::ConfigView config) override;

    internal::MaskTrackSessionStart
    create_mask_tracks(internal::VideoView clip, const internal::FrameObjectBinaryMask& prompt,
                       internal::ConfigView config) override;

    const RuntimeMetadata& metadata() const noexcept { return metadata_; }
    const RuntimeConstants& constants() const noexcept { return constants_; }
    std::size_t max_session_bytes() const noexcept { return max_session_bytes_; }
    void set_max_session_bytes(std::size_t bytes) noexcept { max_session_bytes_ = bytes; }

    VisionFrameFeatures run_vision_encoder(const std::vector<float>& pixel_values);

    std::vector<float> run_memory_attention(const std::vector<float>& vision_feats,
                                            const std::vector<float>& spatial_mem,
                                            const std::vector<float>& spatial_mem_pos,
                                            std::int32_t num_mem_frames,
                                            const std::vector<float>& obj_ptr,
                                            const std::vector<float>& obj_ptr_pos,
                                            std::int32_t num_ptr_tokens, bool has_valid_ptrs);

    MaskDecoderOutput
    run_mask_decoder(const std::vector<float>& image_embeddings, const std::vector<float>& feat_s0,
                     const std::vector<float>& feat_s1, const std::vector<float>& point_coords,
                     const std::vector<std::int32_t>& point_labels, std::int32_t num_points,
                     const std::vector<float>& mask_input, float has_mask_input);

    std::vector<float> run_memory_encoder(const std::vector<float>& vision_feats,
                                          const std::vector<float>& pred_masks_high_res,
                                          float is_mask_from_pts, float is_obj_appearing);

  private:
    void validate_engines() const;

    mutable std::mutex engine_mutex_;
    EngineSuite engines_;
    RuntimeMetadata metadata_;
    RuntimeConstants constants_;
    std::size_t max_session_bytes_{512ULL << 20};
};

} // namespace trtmc::edgetam_video

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/internal/tracking.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>
#include <optional>

namespace trtmc {
class FoundationPosePipeline final : public IPoseHypothesisRefinement,
                                     public internal::IModel,
                                     public internal::IPoseHypothesesCropsToRefinedPoses,
                                     public internal::ICropPoseTracking {
  public:
    FoundationPosePipeline(std::unique_ptr<ITrtModule> refiner, std::unique_ptr<ITrtModule> scorer,
                           std::int32_t crop_height, std::int32_t crop_width, std::int32_t channels,
                           std::int32_t max_refiner_batch, std::int32_t max_hypotheses,
                           std::int32_t max_refinement_iterations,
                           std::string primary = IPoseHypothesisRefinement::kTask);
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    PoseEstimationResult run(const internal::PoseHypothesesCropsToRefinedPosesRequest&,
                             internal::ConfigView) override;
    std::unique_ptr<internal::ICropPoseSession>
        create_crop_pose_session(internal::ConfigView) override;
    PoseEstimationResult estimate_pose_hypotheses(const PoseEstimationRequest& request) override;
    void reset_pose_tracking() override;

  private:
    class Session;
    struct Settings {
        std::int32_t iterations{1};
        bool score{true}, update{true};
        std::optional<float> diameter;
    };
    struct Run {
        std::int32_t num_hypotheses;
        float mesh_diameter;
        std::int32_t refinement_iterations;
        bool score_hypotheses;
        std::function<internal::PoseCropBatch(const std::vector<float>&, internal::CropStage,
                                              std::int32_t)>
            crop_provider;
    };
    Settings settings(internal::ConfigView, Settings defaults, bool tracking_update = false) const;
    PoseEstimationResult semantic(const internal::PoseHypothesesCropsToRefinedPosesRequest&,
                                  const Settings&);
    PoseEstimationResult execute(const Run&, Span<const float>);
    internal::PoseCropBatch request_crops(const Run&, const std::vector<float>&,
                                          internal::CropStage, std::int32_t) const;
    const std::vector<float>& initial_poses(const PoseEstimationRequest&) const;
    void validate_request(const Run&, Span<const float>) const;
    double refine_poses(const Run&, std::vector<float>&);
    void score_poses(const Run&, const std::vector<float>&, PoseEstimationResult&);
    void validate_result(const PoseEstimationResult&) const;

    std::unique_ptr<ITrtModule> refiner_, scorer_;
    std::int32_t crop_height_, crop_width_, channels_, max_refiner_batch_, max_hypotheses_,
        max_refinement_iterations_;
    std::string primary_;
    std::recursive_mutex execution_;
    std::vector<float> tracked_pose_;
};
} // namespace trtmc

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/video.h"

#include <memory>

namespace trtmc::internal {

struct TrajectoryToControlPredictionsRequest {
    FloatMatrixView states;             // [time,state component], in family-defined input units.
    FloatMatrixView actions;            // [time,action component].
    FloatMatrixView returns_to_go;      // [time,1].
    Span<const int64_t> timesteps;      // One episode timestep per row.
    Span<const uint8_t> attention_mask; // Empty means all valid; otherwise binary [time].
};
struct TrajectoryControlPredictionsResult {
    FloatMatrix states;
    FloatMatrix actions;
    FloatMatrix returns_to_go;
};
class ITrajectoryToControlPredictions {
  public:
    using TaskInterface = ITrajectoryToControlPredictions;
    static constexpr std::string_view kTask = "trajectory_to_control_predictions";
    virtual ~ITrajectoryToControlPredictions() = default;
    // Stateless. All three heads retain the input row order and component widths.
    // The family owns normalization, context padding, masks and prediction semantics.
    virtual TrajectoryControlPredictionsResult run(const TrajectoryToControlPredictionsRequest&,
                                                   ConfigView) = 0;
};

struct ImageStateObservation {
    ImageView image;
    Span<const float> state; // One ordered state vector, interpreted by the family.
};
struct ImageStateToActionChunkRequest {
    ImageStateObservation observation;
};
struct ImageStateActionChunkResult {
    ActionSequenceResult actions; // [step,component], in actual unnormalized model output units.
    bool within_training_bounds{false}; // Range metadata, not a physical safety guarantee.
    double inference_ms{0};
};
struct ActionStepResult {
    ActionSequenceResult action; // Exactly one [1,component] row; same action schema.
    bool within_training_bounds{false};
    bool started_new_chunk{false};
    double inference_ms{0}; // Actual family work on this call; zero is meaningful.
};
class IImageStateToActionChunk {
  public:
    using TaskInterface = IImageStateToActionChunk;
    static constexpr std::string_view kTask = "image_state_to_action_chunk";
    virtual ~IImageStateToActionChunk() = default;
    // Does not create, consume or mutate the family's action queue. Shared
    // execution permits serial calls alongside a live action queue, but no
    // overlapping/reentrant queue/chunk execution or unrelated live session.
    virtual ImageStateActionChunkResult run(const ImageStateToActionChunkRequest&, ConfigView) = 0;
};
struct NamedImage {
    std::string_view name; // Family-defined camera key, validated non-empty and unique by the Core.
    ImageView image;
};
struct ImagesStateTextObservation {
    Span<const NamedImage> images;
    Span<const float> state; // May be empty; interpreted and validated by the family.
    std::string_view text;   // UTF-8 instruction; may be empty; validated by the family.
};
struct ImagesStateTextToActionChunkRequest {
    ImagesStateTextObservation observation;
};
struct ImagesStateTextActionChunkResult {
    ActionSequenceResult actions; // [step,component], in actual unnormalized model output units.
    bool within_training_bounds{false}; // Range metadata, not a physical safety guarantee.
    double inference_ms{0};
};
class IImagesStateTextToActionChunk {
  public:
    using TaskInterface = IImagesStateTextToActionChunk;
    static constexpr std::string_view kTask = "images_state_text_to_action_chunk";
    virtual ~IImagesStateTextToActionChunk() = default;
    // Input and config storage is borrowed only through return. Stateless: no
    // queue, no history. The family validates cameras, shapes and text.
    virtual ImagesStateTextActionChunkResult run(const ImagesStateTextToActionChunkRequest&,
                                                 ConfigView) = 0;
};
class IImageStateActionSession {
  public:
    virtual ~IImageStateActionSession() = default;
    // The family validates each observation and owns refill/consumption policy.
    // Input and config storage is borrowed only through return.
    virtual ActionStepResult act(const ImageStateObservation&, ConfigView) = 0;
    virtual void reset() = 0; // Discard queued actions and reset family execution state.
};
class IImageStateActionQueue {
  public:
    using TaskInterface = IImageStateActionQueue;
    static constexpr std::string_view kTask = "image_state_action_queue";
    virtual ~IImageStateActionQueue() = default;
    // Copy or parse retained config before returning. No shared queue algorithm.
    // The reservation permits only independent action chunks between queue calls.
    virtual std::unique_ptr<IImageStateActionSession> create_action_session(ConfigView) = 0;
};
} // namespace trtmc::internal

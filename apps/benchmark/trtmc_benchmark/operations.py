# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark semantics for public Task API operations.

This module deliberately knows nothing about model families or E2E manifests.  It
describes what one public pipeline call produces and how those observations are
reduced.  ``task_adapters`` owns the separate manifest-task-to-operation seam.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .types import BenchmarkError


@dataclass(frozen=True)
class RateMetric:
    """Sum an observation field and divide it by total measured seconds."""

    observation_field: str
    result_name: str
    inverse_result_name: str | None = None


@dataclass(frozen=True)
class PerItemLatencyMetric:
    """Normalize each request latency by the number of produced items."""

    count_field: str
    result_name: str


MetricFactory = Callable[
    [Mapping[str, Any]],
    tuple[tuple[RateMetric, ...], PerItemLatencyMetric | None],
]


@dataclass(frozen=True)
class OperationSpec:
    """Performance semantics for one native worker Task API operation."""

    name: str
    rate_metrics: tuple[RateMetric, ...] = ()
    stage_timings: tuple[str, ...] = ()
    per_item_latency: PerItemLatencyMetric | None = None
    metric_factory: MetricFactory | None = None

    def metrics_for_request(
        self, request: Mapping[str, Any]
    ) -> tuple[tuple[RateMetric, ...], PerItemLatencyMetric | None]:
        if self.metric_factory is not None:
            return self.metric_factory(request)
        return self.rate_metrics, self.per_item_latency


def _generated_media_metrics(
    request: Mapping[str, Any],
) -> tuple[tuple[RateMetric, ...], PerItemLatencyMetric]:
    media_type = str(request.get("media_type", "image") or "image")
    if media_type == "image":
        return (
            (RateMetric("generated_images", "images_per_s"),),
            PerItemLatencyMetric("generated_images", "seconds_per_image_p50"),
        )
    if media_type == "video":
        return (
            (
                RateMetric("generated_images", "videos_per_s"),
                RateMetric("generated_frames", "frames_per_s"),
            ),
            PerItemLatencyMetric("generated_images", "seconds_per_video_p50"),
        )
    raise BenchmarkError(f"unsupported generated media type {media_type!r}")


_OPERATIONS = (
    OperationSpec(name="classify_audio", rate_metrics=(RateMetric("classified_clips", "clips_per_s"),)),
    OperationSpec(
        name="extract_audio_features",
        rate_metrics=(
            RateMetric("input_audio_seconds", "audio_seconds_per_s", inverse_result_name="realtime_factor"),
            RateMetric("feature_frames", "feature_frames_per_s"),
        ),
    ),
    OperationSpec(
        name="embed_audio_video",
        rate_metrics=(
            RateMetric("embedding_vectors", "embedding_vectors_per_s"),
            RateMetric("embedding_elements", "embedding_elements_per_s"),
        ),
    ),
    OperationSpec(
        name="embed_multi_vector",
        rate_metrics=(
            RateMetric("embedding_vectors", "embedding_vectors_per_s"),
            RateMetric("embedding_elements", "embedding_elements_per_s"),
        ),
    ),
    OperationSpec(name="diarize", rate_metrics=(RateMetric("diarized_clips", "clips_per_s"),)),
    OperationSpec(name="matte", rate_metrics=(RateMetric("matted_images", "images_per_s"),)),
    OperationSpec(
        name="vocode",
        rate_metrics=(
            RateMetric("output_audio_seconds", "audio_seconds_per_s", inverse_result_name="realtime_factor"),
            RateMetric("output_samples", "audio_samples_per_s"),
        ),
    ),
    OperationSpec(
        name="decode_audio_codes",
        rate_metrics=(
            RateMetric("output_audio_seconds", "audio_seconds_per_s", inverse_result_name="realtime_factor"),
            RateMetric("output_samples", "audio_samples_per_s"),
        ),
    ),
    OperationSpec(name="encode_spectrogram", rate_metrics=(RateMetric("encoded_spectrograms", "spectrograms_per_s"),)),
    OperationSpec(name="encode_document", rate_metrics=(RateMetric("encoded_documents", "documents_per_s"),)),
    OperationSpec(name="encode_document_tokens", rate_metrics=(RateMetric("encoded_documents", "documents_per_s"),)),
    OperationSpec(name="relevance", rate_metrics=(RateMetric("scored_pairs", "pairs_per_s"),)),
    OperationSpec(
        name="transform_audio",
        rate_metrics=(
            RateMetric("input_audio_seconds", "input_audio_seconds_per_s",
                       inverse_result_name="input_realtime_factor"),
            RateMetric("output_audio_seconds", "output_audio_seconds_per_s"),
        ),
    ),
    OperationSpec(
        name="encode_audio_frames",
        rate_metrics=(
            RateMetric("input_audio_seconds", "input_audio_seconds_per_s",
                       inverse_result_name="input_realtime_factor"),
            RateMetric("feature_frames", "feature_frames_per_s"),
        ),
    ),
    OperationSpec(
        name="embed_speaker",
        rate_metrics=(
            RateMetric("embedding_vectors", "embedding_vectors_per_s"),
            RateMetric("input_audio_seconds", "input_audio_seconds_per_s",
                       inverse_result_name="input_realtime_factor"),
        ),
    ),
    OperationSpec(
        name="answer_context",
        rate_metrics=(RateMetric("output_tokens", "output_tokens_per_s"),),
        stage_timings=("prefill_ms", "decode_ms"),
    ),
    OperationSpec(
        name="generate_protein_text",
        rate_metrics=(RateMetric("output_tokens", "output_tokens_per_s"),),
        stage_timings=("prefill_ms", "decode_ms"),
    ),
    OperationSpec(
        name="encode_decode_states",
        rate_metrics=(
            RateMetric("encoded_pairs", "pairs_per_s"),
            RateMetric("state_tokens", "state_tokens_per_s"),
        ),
    ),
    OperationSpec(name="video_relevance", rate_metrics=(RateMetric("scored_pairs", "pairs_per_s"),)),
    OperationSpec(name="encode_video", rate_metrics=(RateMetric("encoded_videos", "videos_per_s"),)),
    OperationSpec(name="masked_positions", rate_metrics=(RateMetric("scored_sequences", "sequences_per_s"),)),
    OperationSpec(name="token_scores", rate_metrics=(RateMetric("scored_sequences", "sequences_per_s"),)),
    OperationSpec(name="control_chunk", rate_metrics=(RateMetric("action_values", "action_values_per_s"),)),
    OperationSpec(name="segment_points", rate_metrics=(RateMetric("segmented_points", "points_per_s"),)),
    OperationSpec(name="embed_points", rate_metrics=(RateMetric("embedded_clouds", "clouds_per_s"),)),
    OperationSpec(name="spatial_scores", rate_metrics=(RateMetric("scored_maps", "maps_per_s"),)),
    OperationSpec(name="rank_structured", rate_metrics=(RateMetric("ranked_batches", "batches_per_s"),)),
    OperationSpec(
        name="embed_image",
        rate_metrics=(
            RateMetric("embedding_vectors", "embedding_vectors_per_s"),
            RateMetric("embedding_elements", "embedding_elements_per_s"),
        ),
    ),
    OperationSpec(
        name="match_keypoints",
        rate_metrics=(RateMetric("image_pairs", "image_pairs_per_s"),
                      RateMetric("keypoint_matches", "keypoint_matches_per_s")),
    ),
    OperationSpec(
        name="segment_exemplar",
        rate_metrics=(RateMetric("segmented_images", "images_per_s"),
                      RateMetric("mask_pixels", "mask_pixels_per_s")),
    ),
    OperationSpec(
        name="region_pretraining_scores",
        rate_metrics=(RateMetric("scored_sequences", "sequences_per_s"),),
    ),
    OperationSpec(
        name="track_points",
        rate_metrics=(RateMetric("tracked_frames", "frames_per_s"),
                      RateMetric("mask_elements", "mask_elements_per_s")),
    ),
    OperationSpec(
        name="predict_trajectory",
        rate_metrics=(RateMetric("trajectory_rows", "trajectory_rows_per_s"),),
    ),
    OperationSpec(name="depth", rate_metrics=(RateMetric("depth_images", "images_per_s"),
                                               RateMetric("depth_pixels", "depth_pixels_per_s"))),
    OperationSpec(
        name="decide",
        rate_metrics=(RateMetric("questions", "questions_per_s"), RateMetric("options", "options_per_s")),
    ),
    OperationSpec(
        name="generate",
        rate_metrics=(RateMetric("output_tokens", "output_tokens_per_s"),),
        stage_timings=("prefill_ms", "decode_ms"),
    ),
    OperationSpec(
        name="translate",
        rate_metrics=(RateMetric("output_tokens", "output_tokens_per_s"),),
        stage_timings=("prefill_ms", "decode_ms"),
    ),
    OperationSpec(
        name="denoise",
        rate_metrics=(RateMetric("latent_elements", "latent_elements_per_s"),),
    ),
    OperationSpec(
        name="decode_logits",
        rate_metrics=(RateMetric("logit_elements", "logit_elements_per_s"),),
    ),
    OperationSpec(
        name="generate_image",
        rate_metrics=(RateMetric("generated_images", "images_per_s"),),
        per_item_latency=PerItemLatencyMetric("generated_images", "seconds_per_image_p50"),
        metric_factory=_generated_media_metrics,
    ),
    OperationSpec(
        name="generate_audio",
        rate_metrics=(
            RateMetric(
                "output_audio_seconds",
                "audio_seconds_per_s",
                inverse_result_name="realtime_factor",
            ),
            RateMetric("output_samples", "audio_samples_per_s"),
        ),
    ),
    OperationSpec(
        name="speak",
        rate_metrics=(
            RateMetric(
                "input_audio_seconds",
                "input_audio_seconds_per_s",
                inverse_result_name="input_realtime_factor",
            ),
            RateMetric("output_audio_seconds", "output_audio_seconds_per_s"),
        ),
    ),
    OperationSpec(
        name="speech_session",
        rate_metrics=(
            RateMetric(
                "input_audio_seconds",
                "input_audio_seconds_per_s",
                inverse_result_name="input_realtime_factor",
            ),
            RateMetric("output_audio_seconds", "output_audio_seconds_per_s"),
        ),
    ),
    OperationSpec(
        name="codec_audio",
        rate_metrics=(
            RateMetric(
                "input_audio_seconds",
                "input_audio_seconds_per_s",
                inverse_result_name="input_realtime_factor",
            ),
            RateMetric("output_audio_seconds", "output_audio_seconds_per_s"),
        ),
    ),
    OperationSpec(
        name="classify_video",
        rate_metrics=(RateMetric("classified_videos", "videos_per_s"),),
    ),
    OperationSpec(
        name="segment_video",
        rate_metrics=(RateMetric("segmented_frames", "frames_per_s"),),
    ),
    OperationSpec(
        name="segment",
        rate_metrics=(
            RateMetric("segmented_images", "images_per_s"),
            RateMetric("mask_pixels", "mask_pixels_per_s"),
        ),
    ),
    OperationSpec(
        name="segment_prompted",
        rate_metrics=(
            RateMetric("segmented_images", "images_per_s"),
            RateMetric("generated_masks", "masks_per_s"),
            RateMetric("mask_pixels", "mask_pixels_per_s"),
        ),
    ),
    OperationSpec(
        name="classify",
        rate_metrics=(RateMetric("classified_images", "images_per_s"),),
    ),
    OperationSpec(
        name="detect",
        rate_metrics=(RateMetric("detected_images", "images_per_s"),
                      RateMetric("detections", "detections_per_s")),
    ),
    OperationSpec(
        name="analyze_layout",
        rate_metrics=(RateMetric("detected_images", "images_per_s"),
                      RateMetric("detections", "detections_per_s")),
    ),
    OperationSpec(
        name="detect_prompted",
        rate_metrics=(RateMetric("detected_images", "images_per_s"),
                      RateMetric("detections", "detections_per_s")),
    ),
    OperationSpec(
        name="detect_points",
        rate_metrics=(RateMetric("detected_images", "images_per_s"),
                      RateMetric("keypoints", "keypoints_per_s")),
    ),
    OperationSpec(
        name="relation_scores",
        rate_metrics=(RateMetric("scored_relations", "relations_per_s"),),
    ),
    OperationSpec(
        name="predict_structure",
        rate_metrics=(RateMetric("structures", "structures_per_s"),),
    ),
    OperationSpec(
        name="generate_mesh",
        rate_metrics=(RateMetric("generated_meshes", "meshes_per_s"),
                      RateMetric("triangles", "triangles_per_s")),
    ),
    OperationSpec(
        name="ground_video",
        rate_metrics=(RateMetric("grounded_queries", "queries_per_s"),),
    ),
    OperationSpec(
        name="extract_features",
        rate_metrics=(RateMetric("processed_images", "images_per_s"),),
    ),
    OperationSpec(
        name="disparity",
        rate_metrics=(
            RateMetric("stereo_pairs", "stereo_pairs_per_s"),
            RateMetric("disparity_pixels", "disparity_pixels_per_s"),
        ),
    ),
    OperationSpec(
        name="geometry",
        rate_metrics=(
            RateMetric("geometry_images", "images_per_s"),
            RateMetric("geometry_pixels", "geometry_pixels_per_s"),
        ),
    ),
    OperationSpec(
        name="regress",
        rate_metrics=(
            RateMetric("regression_targets", "targets_per_s"),
            RateMetric("parameter_elements", "parameter_elements_per_s"),
        ),
    ),
    OperationSpec(
        name="rerank",
        rate_metrics=(RateMetric("documents", "documents_per_s"),),
    ),
    OperationSpec(
        name="encode",
        rate_metrics=(
            RateMetric("embedding_vectors", "embedding_vectors_per_s"),
            RateMetric("embedding_elements", "embedding_elements_per_s"),
        ),
    ),
    OperationSpec(
        name="head_scores",
        rate_metrics=(
            RateMetric("head_score_tensors", "head_score_tensors_per_s"),
            RateMetric("head_score_values", "head_score_values_per_s"),
        ),
    ),
    OperationSpec(
        name="embed",
        rate_metrics=(
            RateMetric("embedding_vectors", "embedding_vectors_per_s"),
            RateMetric("embedding_elements", "embedding_elements_per_s"),
        ),
    ),
    OperationSpec(
        name="solve",
        rate_metrics=(
            RateMetric("windows", "windows_per_s"),
            RateMetric("forecast_elements", "forecast_elements_per_s"),
        ),
    ),
    OperationSpec(
        name="control",
        rate_metrics=(RateMetric("action_steps", "action_steps_per_s"),),
    ),
    OperationSpec(
        name="control_queue",
        rate_metrics=(RateMetric("action_steps", "action_steps_per_s"),),
    ),
    OperationSpec(
        name="speech_dialogue",
        rate_metrics=(
            RateMetric("input_audio_seconds", "input_audio_seconds_per_s"),
            RateMetric("output_audio_seconds", "audio_seconds_per_s"),
        ),
    ),
    OperationSpec(
        name="track_masks",
        rate_metrics=(RateMetric("tracked_frames", "frames_per_s"),
                      RateMetric("mask_elements", "mask_elements_per_s")),
    ),
    OperationSpec(
        name="refine_pose",
        rate_metrics=(RateMetric("refined_hypotheses", "hypotheses_per_s"),),
        stage_timings=("refinement_ms", "scoring_ms"),
    ),
    OperationSpec(
        name="track_pose",
        rate_metrics=(RateMetric("pose_updates", "pose_updates_per_s"),),
    ),
    OperationSpec(
        name="transcribe",
        rate_metrics=(
            RateMetric(
                "input_audio_seconds",
                "audio_seconds_per_s",
                inverse_result_name="realtime_factor",
            ),
            RateMetric("output_tokens", "output_tokens_per_s"),
        ),
        stage_timings=("first_partial_ms",),
    ),
)


def _index_operations() -> dict[str, OperationSpec]:
    indexed: dict[str, OperationSpec] = {}
    for operation in _OPERATIONS:
        if operation.name in indexed:
            raise RuntimeError(f"duplicate benchmark operation {operation.name!r}")
        indexed[operation.name] = operation
    return indexed


_BY_NAME = _index_operations()


def operation_for_name(name: str) -> OperationSpec:
    try:
        return _BY_NAME[name]
    except KeyError as exc:
        available = ", ".join(sorted(_BY_NAME))
        raise BenchmarkError(
            f"benchmark operation {name!r} is not registered; available: {available}"
        ) from exc

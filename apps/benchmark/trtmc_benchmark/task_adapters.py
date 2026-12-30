# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map family-owned manifest tasks to public Task API benchmark calls."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from .types import BenchmarkError, MeasurementSpec


_MANIFEST = "family manifest"
_DEFAULT = "task default"
_BATCH_FORECAST = frozenset(
    {
        "batch_series_to_point_forecast",
        "batch_series_to_quantile_forecast",
        "batch_series_to_point_and_quantile_forecast",
    }
)
_BATCH_SPEECH = frozenset(
    {
        "batch_speech_transcription",
        "batch_speech_translation",
        "mixed_batch_speech_to_text",
    }
)
_LATENT_TEXT = frozenset({"latent_conditioned_text_generation", "latent_replay_to_text"})
_LATENT_STEPS = frozenset({"latent_denoising_step", "latent_to_token_logits"})
_SPEECH_DIALOGUE = frozenset(
    {"duplex_speech_dialogue", "offline_speech_dialogue", "tool_speech_dialogue"}
)
_TRACKING = frozenset(
    {
        "frames_to_detected_mask_tracks",
        "frames_text_to_mask_tracks",
        "prompt_frame_text_to_mask_tracks",
    }
)
_POSE = frozenset({"crop_pose_tracking", "pose_hypotheses_crops_to_refined_poses"})


@dataclass(frozen=True)
class CaseResolution:
    operation: str
    request: Mapping[str, Any]
    sources: Mapping[str, str]
    measurement: MeasurementSpec
    task: str


_DEFAULTS: dict[str, tuple[str, int, int]] = {
    "text_to_image": ("generate_image", 1, 5),
    "images_text_to_image_edit": ("generate_image", 1, 5),
    "batch_text_to_image": ("generate_image", 1, 5),
    "text_to_video": ("generate_image", 1, 5),
    "text_to_audio_video": ("generate_image", 1, 5),
    "video_text_to_video_edit": ("generate_image", 1, 5),
    "masked_video_text_to_video": ("generate_image", 1, 10),
    "image_text_action_to_video": ("generate_image", 1, 5),
    "image_to_class_scores": ("classify", 50, 500),
    "image_to_boxes": ("detect", 50, 500),
    "image_text_to_boxes": ("detect_prompted", 50, 500),
    "image_text_to_points": ("detect_points", 50, 500),
    "text_entity_pair_to_relation_scores": ("relation_scores", 50, 500),
    "molecular_document_to_structure": ("predict_structure", 1, 5),
    "image_to_token_and_pooled_features": ("extract_features", 50, 500),
    "image_to_token_features": ("extract_features", 50, 500),
    "image_to_pooled_features": ("extract_features", 50, 500),
    "image_to_spatial_features": ("extract_features", 50, 500),
    "image_to_semantic_segmentation": ("segment", 50, 500),
    "image_points_to_masks": ("segment", 50, 500),
    "image_text_to_instance_masks": ("segment_prompted", 10, 100),
    "stereo_images_to_disparity": ("disparity", 3, 100),
    "image_to_metric_geometry": ("geometry", 3, 100),
    "monocular_geometry": ("geometry", 3, 100),
    "text_to_pooled_features": ("encode", 50, 500),
    "text_to_head_scores": ("head_scores", 50, 500),
    "document_words_to_token_features": ("encode_document", 10, 100),
    "text_to_token_features": ("encode", 50, 500),
    "text_to_embedding": ("embed", 50, 500),
    "text_query_documents_to_relevance": ("rerank", 10, 100),
    "image_state_to_action_chunk": ("control", 2, 10),
    "image_state_action_queue": ("control_queue", 2, 10),
    "duplex_speech_dialogue": ("speech_dialogue", 1, 5),
    "offline_speech_dialogue": ("speech_dialogue", 1, 5),
    "tool_speech_dialogue": ("speech_dialogue", 1, 5),
    "frames_to_detected_mask_tracks": ("track_masks", 1, 5),
    "frames_text_to_mask_tracks": ("track_masks", 1, 5),
    "prompt_frame_text_to_mask_tracks": ("track_masks", 1, 5),
    "crop_pose_tracking": ("track_pose", 1, 5),
    "pose_hypotheses_crops_to_refined_poses": ("refine_pose", 1, 5),
    "text_continuation": ("generate", 5, 50),
    "conditional_text_generation": ("generate", 5, 50),
    "corrupted_text_reconstruction": ("generate", 5, 50),
    "text_summarization": ("generate", 5, 50),
    "unconditional_text_generation": ("generate", 5, 50),
    "latent_conditioned_text_generation": ("generate", 5, 50),
    "latent_replay_to_text": ("generate", 5, 50),
    "latent_denoising_step": ("denoise", 5, 50),
    "latent_to_token_logits": ("decode_logits", 5, 50),
    "text_translation": ("translate", 5, 50),
    "images_text_to_text": ("generate", 1, 10),
    "audio_text_to_text": ("generate", 1, 10),
    "video_text_to_text": ("generate", 1, 10),
    "document_layout": ("analyze_layout", 10, 100),
    "document_encoding": ("encode_document_tokens", 10, 100),
    "document_tokens_to_token_and_pooled_features": ("encode_document_tokens", 10, 100),
    "audio_video_text_to_text": ("generate", 1, 10),
    "speech_session": ("speech_session", 1, 5),
    "audio_codec": ("codec_audio", 10, 100),
    "video_segmentation": ("segment_video", 1, 10),
    "video_classification": ("classify_video", 10, 100),
    "image_video_text_to_text": ("generate", 1, 10),
    "series_to_point_forecast": ("solve", 50, 500),
    "series_to_quantile_forecast": ("solve", 50, 500),
    "series_to_point_and_quantile_forecast": ("solve", 50, 500),
    "series_to_regression_distribution": ("regress", 50, 500),
    "series_to_regression_values": ("regress", 50, 500),
    "batch_series_to_point_forecast": ("solve", 50, 500),
    "batch_series_to_quantile_forecast": ("solve", 50, 500),
    "batch_series_to_point_and_quantile_forecast": ("solve", 50, 500),
    "text_to_audio": ("generate_audio", 1, 10),
    "text_to_speech": ("generate_audio", 1, 10),
    "streaming_text_to_speech": ("generate_audio", 1, 10),
    "speech_to_speech_response": ("speak", 1, 10),
    "speech_transcription": ("transcribe", 1, 10),
    "speech_translation": ("transcribe", 1, 10),
    "streaming_speech_transcription": ("transcribe", 1, 10),
    "batch_speech_transcription": ("transcribe", 1, 10),
    "batch_speech_translation": ("transcribe", 1, 10),
    "mixed_batch_speech_to_text": ("transcribe", 1, 10),
    "text_generation": ("generate", 5, 50),
    "vision_language_generation": ("generate", 1, 10),
    "image_generation": ("generate_image", 1, 5),
    "image_edit": ("generate_image", 1, 5),
    "image_generation_batch": ("generate_image", 1, 5),
    "world_model_generation": ("generate_image", 1, 5),
    "audio_generation": ("generate_audio", 1, 10),
    "speech_to_speech": ("speak", 1, 10),
    "transcription": ("transcribe", 1, 10),
    "transcription_streaming": ("transcribe", 1, 10),
    "embedding": ("embed", 50, 500),
    "encoding": ("encode", 50, 500),
    "reranking": ("rerank", 10, 100),
    "structured_decision": ("decide", 5, 30),
    "segmentation": ("segment", 50, 500),
    "prompted_segmentation": ("segment_prompted", 10, 100),
    "text_prompted_segmentation": ("segment_prompted", 10, 100),
    "classification": ("classify", 50, 500),
    "object_detection": ("detect", 50, 500),
    "image_features": ("extract_features", 50, 500),
    "stereo_disparity": ("disparity", 3, 100),
    "time_series_forecast": ("solve", 50, 500),
    "robot_control": ("control", 2, 10),
    "audio_to_class_scores": ("classify_audio", 50, 500),
    "audio_to_timed_labels": ("diarize", 1, 10),
    "image_trimap_to_alpha": ("matte", 10, 100),
    "spectrogram_to_audio": ("vocode", 10, 100),
    "audio_codebook_tokens_to_audio": ("decode_audio_codes", 10, 100),
    "spectrogram_to_frame_features": ("encode_spectrogram", 10, 100),
    "text_image_to_relevance": ("relevance", 50, 500),
    "text_video_to_relevance": ("video_relevance", 10, 100),
    "video_to_token_features": ("encode_video", 10, 100),
    "text_prediction_positions_to_token_scores": ("masked_positions", 10, 100),
    "masked_text_to_token_scores": ("token_scores", 50, 500),
    "image_to_relative_depth": ("depth", 50, 500),
    "monocular_depth": ("depth", 50, 500),
    "points_to_semantic_segmentation": ("segment_points", 50, 500),
    "points_to_embedding": ("embed_points", 10, 100),
    "spatial_features_to_class_scores": ("spatial_scores", 10, 100),
    "structured_ranking": ("rank_structured", 10, 100),
    "images_state_text_to_action_chunk": ("control_chunk", 2, 10),
    "initial_image_text_to_video": ("generate_image", 1, 5),
    "structure_prediction": ("predict_structure", 1, 5),
    "pose_hypothesis_refinement": ("refine_pose", 1, 5),
}

_ALLOWED_OPERATIONS: dict[str, frozenset[str]] = {
    task: frozenset({operation}) for task, (operation, _, _) in _DEFAULTS.items()
}
_ALLOWED_OPERATIONS["embedding"] = frozenset({"embed", "encode"})
_ALLOWED_OPERATIONS["text_to_embedding"] = frozenset({"embed", "encode"})
_ALLOWED_OPERATIONS["image_points_to_masks"] = frozenset({"segment", "segment_prompted"})

_SEMANTIC_REMAINING = frozenset(
    {
        "text_to_image",
        "images_text_to_image_edit",
        "batch_text_to_image",
        "text_to_video",
        "text_to_audio_video",
        "video_text_to_video_edit",
        "masked_video_text_to_video",
        "image_text_action_to_video",
        "image_to_class_scores",
        "image_to_token_and_pooled_features",
        "image_to_token_features",
        "image_to_pooled_features",
        "image_to_spatial_features",
        "image_to_semantic_segmentation",
        "image_points_to_masks",
        "image_text_to_instance_masks",
        "image_text_to_boxes",
        "image_text_to_points",
        "text_entity_pair_to_relation_scores",
        "image_text_to_boxes",
        "image_trimap_to_alpha",
        "stereo_images_to_disparity",
        "text_to_pooled_features",
        "text_to_token_features",
        "text_to_embedding",
        "text_query_documents_to_relevance",
        "image_state_to_action_chunk",
        "text_to_head_scores",
        "document_words_to_token_features",
        "text_to_head_scores",
        "video_to_token_features",
        "text_video_to_relevance",
        "text_prediction_positions_to_token_scores",
        "text_to_head_scores",
        "points_to_embedding",
        "spatial_features_to_class_scores",
        "structured_ranking",
    }
)


def supported_tasks() -> tuple[str, ...]:
    return tuple(sorted(_DEFAULTS))


def default_operation(task: str) -> str:
    try:
        return _DEFAULTS[task][0]
    except KeyError as error:
        raise BenchmarkError(f"task {task!r} has no benchmark implementation") from error


def resolve_task_case(
    task: str,
    testcase: Mapping[str, Any],
    model_root: Path,
    *,
    operation: str | None = None,
) -> CaseResolution:
    try:
        default_operation, warmup, iterations = _DEFAULTS[task]
    except KeyError as error:
        raise BenchmarkError(f"task {task!r} has no benchmark implementation") from error
    selected_operation = operation or default_operation
    if selected_operation not in _ALLOWED_OPERATIONS[task]:
        allowed = ", ".join(sorted(_ALLOWED_OPERATIONS[task]))
        raise BenchmarkError(
            f"task {task!r} cannot run operation {selected_operation!r}; expected {allowed}"
        )
    request_task = (
        "text_to_pooled_features"
        if (task == "text_to_embedding" and selected_operation == "encode")
        else task
    )
    request = _request(request_task, testcase, model_root)
    text_source = _operand_source(testcase, None, *_PROMPT_SOURCES, "token_ids")
    if (
        _explicit(text_source, "token_ids") is not _MISSING
        and "token_ids" not in request
        and not (text_source is testcase and testcase.get("input") == "text")
    ):
        raise BenchmarkError(f"token_ids is not accepted by {request_task}")
    if (
        task == "image_points_to_masks"
        and selected_operation == "segment"
        and any(name in request for name in ("point_x", "point_y", "is_foreground"))
    ):
        raise BenchmarkError(
            "segment uses the center helper; explicit point controls require segment_prompted"
        )
    if "config" in testcase:
        if task in _BATCH_SPEECH:
            raise BenchmarkError("batch speech Config belongs to each inputs.items entry")
        if task in _BATCH_FORECAST:
            raise BenchmarkError("batch forecast Config belongs to each inputs.items entry")
        if (
            task
            not in _SEMANTIC_REMAINING
            | _LATENT_TEXT
            | _LATENT_STEPS
            | _SPEECH_DIALOGUE
            | _TRACKING
            | _POSE
            and task
            not in {
                "text_continuation",
                "conditional_text_generation",
                "corrupted_text_reconstruction",
                "unconditional_text_generation",
                "text_summarization",
                "text_translation",
                "images_text_to_text",
                "series_to_point_forecast",
                "series_to_quantile_forecast",
                "series_to_point_and_quantile_forecast",
                "series_to_regression_distribution",
                "series_to_regression_values",
                "image_to_metric_geometry",
                "image_to_relative_depth",
                "image_to_boxes",
                "molecular_document_to_structure",
                "image_state_action_queue",
                "text_to_audio",
                "text_to_speech",
                "streaming_text_to_speech",
                "speech_to_speech_response",
                "speech_transcription",
                "speech_translation",
                "streaming_speech_transcription",
                "document_tokens_to_token_and_pooled_features",
            }
        ):
            raise BenchmarkError("family Config requires a semantic Task benchmark")
        if not isinstance(testcase["config"], Mapping):
            raise BenchmarkError("testcase config must be an object")
        request["config"] = dict(testcase["config"])
    if task in _SEMANTIC_REMAINING:
        _check_semantic_duplicates(request)
    sources = {name: _MANIFEST for name in request}
    if task == "molecular_document_to_structure":
        if _explicit(testcase, "input_encoding", "encoding") is _MISSING:
            sources["input_encoding"] = _DEFAULT
        if _explicit(testcase, "source_path") is _MISSING:
            sources["source_path"] = _DEFAULT
    if (
        task in _SEMANTIC_REMAINING
        and "media_type" in request
        and _explicit(testcase, "media_type") is _MISSING
    ):
        sources["media_type"] = _DEFAULT
    return CaseResolution(
        selected_operation,
        request,
        sources,
        MeasurementSpec(warmup=warmup, iterations=iterations),
        request_task,
    )


def _frame_count(value: Any) -> int:
    if type(value) is not int or not 0 < value < 2**31:
        raise BenchmarkError("num_frames must be a positive 32-bit integer")
    return value


def _video_inputs(
    task: str,
    case: Mapping[str, Any],
    root: Path,
    default_frames: int | None,
) -> dict[str, Any]:
    image_keys = ("image_path", "test_image", "image")
    if task == "masked_video_text_to_video":
        image_keys += ("clip_image",)
    editing = task in {"masked_video_text_to_video", "video_text_to_video_edit"}
    frame_keys = ("frame_paths", "image_paths") if editing else ("frame_paths",)
    source = _operand_source(case, ("image_path", "frame_paths"), *image_keys, *frame_keys)
    frames = _explicit(source, *frame_keys)
    result: dict[str, Any] = {}
    if frames is not _MISSING:
        if source is not case and _explicit(source, *image_keys) is not _MISSING:
            raise BenchmarkError("provide frame_paths or a single image")
        if (
            not isinstance(frames, list)
            or not frames
            or not all(isinstance(p, str) and p for p in frames)
        ):
            raise BenchmarkError("frame_paths must be a nonempty list of paths")
        result["frame_paths"] = [str(_asset(p, root)) for p in frames]
    elif _explicit(source, *image_keys) is not _MISSING or task in {
        "masked_video_text_to_video",
        "video_to_token_features",
        "text_video_to_relevance",
    }:
        result["image_path"] = _semantic_asset(source, root, *image_keys)
    # An ordered record clip replaces the template's repeated still image and its length.
    aliases = ("frames",) if task == "video_classification" else ()
    count_source = _operand_source(case, "num_frames", "num_frames", *aliases)
    if count_source is case and frames is not _MISSING:
        count_source = source
    count = _explicit(count_source, "num_frames", *aliases)
    if count is not _MISSING:
        result["num_frames"] = _frame_count(count)
        if frames is not _MISSING and count_source is not case and count != len(frames):
            raise BenchmarkError("num_frames must match the ordered frame list")
    elif editing and frames is not _MISSING and source is not case and len(frames) == 1:
        # Editing workers otherwise repeat a lone image to their default clip length.
        result["num_frames"] = 1
    elif frames is _MISSING and default_frames is not None:
        result["num_frames"] = default_frames
    return result


def _request(task: str, case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    if task == "structured_decision":
        inputs = _inputs(case)
        document_inputs = _operand_source(case, "document", "document", "document_path")
        if document_inputs is case:
            document_inputs = inputs
        document = document_inputs.get("document")
        document_path = document_inputs.get("document_path")
        if document is not None and document_path is not None:
            raise BenchmarkError("provide document or document_path, not both")
        if document_path is not None:
            document = _asset(str(document_path), root).read_text(encoding="utf-8")
        if not isinstance(document, str) or not document:
            raise BenchmarkError(
                "structured_decision requires a JSON document string or document_path"
            )
        result = {"document": document, "max_state_tokens": inputs.get("max_state_tokens", -1)}
        for name in ("image_paths", "video_frame_paths"):
            paths = _record_value(case, name, default=inputs.get(name, []))
            if not isinstance(paths, list):
                raise BenchmarkError(f"{name} must be an array")
            if name == "image_paths":
                if not all(isinstance(p, str) and p for p in paths):
                    raise BenchmarkError("image_paths must contain nonempty paths")
                result[name] = [str(_asset(p, root)) for p in paths]
            else:
                if not all(
                    isinstance(frames, list)
                    and frames
                    and all(isinstance(p, str) and p for p in frames)
                    for frames in paths
                ):
                    raise BenchmarkError(
                        "video_frame_paths must contain nonempty arrays of frame paths"
                    )
                result[name] = [[str(_asset(p, root)) for p in frames] for frames in paths]
        return result
    if task in _TRACKING:
        source = _operand_source(case, "frame_paths", "frame_paths", "frames")
        frames = _explicit(source, "frame_paths", "frames")
        if (
            not isinstance(frames, list)
            or not frames
            or not all(isinstance(path, str) and path for path in frames)
        ):
            raise BenchmarkError("tracking requires nonempty frame_paths in complete clip order")
        directory = source.directory if isinstance(source, DataFileInputs) else root
        request = {"frame_paths": [str(_asset(path, directory)) for path in frames]}
        _copy_explicit(request, case, "timestamps_seconds", "device_masks", "segment_config")
        if task == "frames_to_detected_mask_tracks":
            if any(
                _explicit(case, name) is not _MISSING
                for name in ("prompt", "source_text", "prompt_file", "prompt_repeat")
            ):
                raise BenchmarkError("detector tracking has no text prompt input")
        else:
            request["prompt"] = _semantic_prompt(case, root)
            if "device_masks" in request:
                raise BenchmarkError("device_masks requires frames_to_detected_mask_tracks")
        if task == "prompt_frame_text_to_mask_tracks" and "segment_config" in request:
            raise BenchmarkError("prompt-frame Task accepts Config at session creation only")
        return request
    if task == "pose_hypotheses_crops_to_refined_poses":
        return _pose_input(case, root)
    if task == "crop_pose_tracking":
        initial = _explicit(case, "initialization")
        updates = _explicit(case, "updates")
        if not isinstance(initial, Mapping) or not isinstance(updates, list) or not updates:
            raise BenchmarkError(
                "pose tracking requires initialization and a nonempty updates array"
            )
        prepared = []
        for update in updates:
            if not isinstance(update, Mapping):
                raise BenchmarkError("pose tracking updates must be objects")
            value = deepcopy(dict(update))
            value["crop_batches"] = _crop_batches(_explicit(update, "crop_batches"), root)
            prepared.append(value)
        initialization = _pose_input(initial, root)
        if isinstance(case, ExternalRecordCase) and "initialization" in case.record:
            # Keep flat family controls alongside the normalized crop paths, as for each update.
            initialization = {**initial, **initialization}
        return {"initialization": initialization, "updates": prepared}
    if task == "image_state_action_queue":
        items = _explicit(case, "observations")
        if (
            not isinstance(items, list)
            or not items
            or not all(isinstance(item, Mapping) for item in items)
        ):
            raise BenchmarkError("action queue requires a nonempty observations array")
        observations = []
        for item in items:
            value = deepcopy(dict(item))
            value["image_path"] = _semantic_asset(item, root, "image_path", "image")
            value["state_path"] = _semantic_asset(item, root, "state_path", "state")
            value.pop("image", None)
            value.pop("state", None)
            observations.append(value)
        return {"observations": observations}
    if task in _SPEECH_DIALOGUE:
        request = {"audio_path": _semantic_asset(case, root, "audio_path", "audio", "input")}
        _copy_explicit(request, case, "system_prompt", "chunk_frames", "timeout_ms")
        tool_fields = ("tools", "tool_replies", "acknowledgements", "default_acknowledgements")
        if task == "tool_speech_dialogue":
            tools = _explicit(case, "tools")
            replies = _explicit(case, "tool_replies")
            if not isinstance(tools, list) or not tools or not isinstance(replies, list):
                raise BenchmarkError(
                    "tool dialogue requires nonempty tools and an explicit tool_replies array"
                )
            for name in tool_fields:
                value = _explicit(case, name)
                if value is not _MISSING:
                    request[name] = deepcopy(value)
        elif any(_explicit(case, name) is not _MISSING for name in tool_fields):
            raise BenchmarkError("tool definitions and preset replies require tool_speech_dialogue")
        return request
    if task in {"audio_to_class_scores", "audio_to_timed_labels"}:
        return {
            "audio_path": _semantic_asset(case, root, "audio_path", "audio", "test_input_audio")
        }
    if task == "spectrogram_to_audio":
        return {
            "spectrogram_path": _semantic_asset(case, root, "spectrogram_path", "spectrogram"),
            "frames": int(case.get("frames", 64)),
            "mel_bins": int(case.get("mel_bins", 80)),
        }
    if task == "audio_codebook_tokens_to_audio":
        return {
            "codes_path": _semantic_asset(case, root, "codes_path", "codes"),
            "codebooks": int(case.get("codebooks", 32)),
            "frames": int(case.get("frames", 25)),
        }
    if task == "spectrogram_to_frame_features":
        return {
            "spectrogram_path": _semantic_asset(case, root, "spectrogram_path", "spectrogram"),
            "frames": int(case.get("frames", 99)),
            "mel_bins": int(case.get("mel_bins", 160)),
        }
    if task == "text_image_to_relevance":
        # Every query of the case against the one image: a zero-shot choice scores one image against each class.
        source = _operand_source(case, "queries", "queries", "query", "negative_query")
        queries = _explicit(source, "queries")
        if queries is _MISSING:
            queries = [
                value
                for value in (_explicit(source, "query"), _explicit(source, "negative_query"))
                if value is not _MISSING
            ]
        elif any(_explicit(source, name) is not _MISSING for name in ("query", "negative_query")):
            raise BenchmarkError("supply either queries or individual relevance queries")
        if (
            not isinstance(queries, list)
            or not queries
            or not all(isinstance(q, str) and q for q in queries)
        ):
            raise BenchmarkError(
                "relevance requires a query (and optional negative_query) or a queries array"
            )
        return {
            "image_path": _semantic_asset(case, root, "image_path", "image", "test_image"),
            "queries": list(queries),
        }
    if task == "masked_text_to_token_scores":
        if _explicit(case, "token_ids") is not _MISSING:
            # A checkpoint tokenizer's IDs (FlauBERT), for runtimes without a tokenizer.
            return _text_source_request(case, root)
        prompt = _explicit(case, "prompt", "text")  # ESM-2 cases name a prompt, MobileBERT's a text
        if not isinstance(prompt, str) or not prompt:
            raise BenchmarkError("masked token scores require a prompt or text")
        return {"prompt": prompt}
    if task in {"monocular_depth", "image_to_relative_depth"}:
        return {"image_path": _semantic_asset(case, root, "image_path", "image", "test_image")}
    if task == "images_state_text_to_action_chunk":
        return _action_chunk_request(case, root)
    if task == "initial_image_text_to_video":
        return _initial_image_video_request(case, root)
    if task == "text_to_audio_video":
        source = _operand_source(case, "prompt", "prompt", "test_prompt", "source_text", "prompts")
        prompt = _explicit(source, "prompt", "test_prompt", "source_text")
        prompts = _explicit(source, "prompts")
        if prompts is not _MISSING:
            # The catalog can supply alternatives. An external record represents one request.
            if (
                prompt is not _MISSING
                or not isinstance(prompts, list)
                or not prompts
                or (source is not case and len(prompts) != 1)
            ):
                raise BenchmarkError("text_to_audio_video requires a single prompt source")
            prompt = prompts[0]
        if not isinstance(prompt, str) or not prompt:
            raise BenchmarkError("text_to_audio_video requires a prompt")
        request: dict[str, Any] = {"prompt": prompt, "media_type": "video", "batch_size": 1}
        _copy_explicit(
            request, case, "seed", "negative_prompt", "height", "width", "num_frames", "num_steps"
        )
        return request
    if task == "video_text_to_video_edit":
        request = {"prompt": _semantic_prompt(case, root), "media_type": "video", "batch_size": 1}
        request.update(_video_inputs(task, case, root, None))
        _copy_explicit(request, case, "seed", "height", "width", "num_steps", "guidance_scale")
        return request
    if task == "masked_video_text_to_video":
        prompt = _optional_prompt(case, "")
        request = {
            "prompt": prompt,
            "media_type": "video",
            "batch_size": 1,
        }
        request.update(_video_inputs(task, case, root, 16))
        source = _operand_source(case, ("mask", "mask_path"), "mask", "mask_path")
        mask = _explicit(source, "mask")
        mask_path = _explicit(source, "mask_path")
        if mask is not _MISSING:
            if not isinstance(mask, Mapping) or mask_path is not _MISSING:
                raise BenchmarkError("mask must be an object supplied without mask_path")
            request["mask"] = dict(mask)
        elif mask_path is not _MISSING:
            request["mask_path"] = _semantic_asset(source, root, "mask_path")
        return request
    if task == "points_to_semantic_segmentation":
        # Row-major float32 [num_points, input_dim] points (a raw .f32 file).
        sizes = {name: _explicit(case, name) for name in ("num_points", "input_dim")}
        if sizes["input_dim"] is _MISSING:
            sizes["input_dim"] = 9
        if not all(isinstance(value, int) and value > 0 for value in sizes.values()):
            raise BenchmarkError(
                "point-cloud segmentation requires positive integer num_points and input_dim"
            )
        return {
            "points_path": _semantic_asset(case, root, "points_path", "points", "test_points"),
            **sizes,
        }
    if task == "points_to_embedding":
        req: dict[str, Any] = {}
        for key in ("num_points", "input_dim"):
            val = _explicit(case, key)
            if val is not _MISSING:
                if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                    raise BenchmarkError(f"points_to_embedding {key} must be a positive integer")
                req[key] = val
        if _explicit(case, "points_path", "points", "test_points") is not _MISSING:
            req["points_path"] = _semantic_asset(case, root, "points_path", "points", "test_points")
        return req
    if task == "spatial_features_to_class_scores":
        maps = _explicit(case, "feature_maps")
        if not isinstance(maps, list) or not maps:
            raise BenchmarkError("spatial_features_to_class_scores requires nonempty feature_maps")
        resolved = []
        for item in maps:
            entry = dict(item)
            if "values_path" in entry:
                entry["values_path"] = str(_asset(str(entry["values_path"]), root))
            resolved.append(entry)
        return {"feature_maps": resolved}
    if task == "structured_ranking":
        features = _explicit(case, "features")
        if isinstance(features, list) and features:
            resolved_features = []
            for item in features:
                entry = dict(item)
                if "values_path" in entry:
                    entry["values_path"] = str(_asset(str(entry["values_path"]), root))
                resolved_features.append(entry)
            return {"features": resolved_features}
        batch = _explicit(case, "batch", "batch_size")
        return {"batch_size": 1 if batch is _MISSING else int(batch)}
    if task == "image_to_boxes":
        if _explicit(case, "prompt", "test_prompt", "source_text") is not _MISSING:
            raise BenchmarkError("image-only detection has no prompt input")
        return {"image_path": _semantic_asset(case, root, "image_path", "image", "test_image")}
    if task == "pose_hypothesis_refinement":
        # The existing runtime: the hypothesis count, refinement iterations and mesh diameter; the candidate
        # poses and per-stage crops come with the benchmark's inputs (the catalog testcase states none).
        request = {
            "hypothesis_count": int(case.get("num_hypotheses", 1)),
            "refinement_iterations": int(case.get("refinement_iterations", 1)),
            "mesh_diameter_meters": float(case.get("mesh_diameter", 0.0)),
        }
        _copy_explicit(request, case, "candidate_poses_path", "crop_batches")
        return request
    if (
        task == "structure_prediction"
    ):  # the existing runtime: the request document and its sampling controls
        request = {"document_path": _semantic_asset(case, root, "document_path", "request")}
        _copy_explicit(
            request, case, "recycling_steps", "sampling_steps", "diffusion_samples", "seed"
        )
        return request
    if task == "molecular_document_to_structure":
        document = _semantic_asset(case, root, "document_path", "input_path", "input")
        encoding = _explicit(case, "input_encoding", "encoding")
        if encoding is _MISSING:
            encoding = {".yaml": "yaml", ".yml": "yaml", ".json": "json", ".b2rq": "b2rq"}.get(
                Path(document).suffix
            )
            if encoding is None:
                raise BenchmarkError("unknown structure request extension; specify input_encoding")
        source_path = _explicit(case, "source_path")
        request = {
            "document_path": document,
            "input_encoding": encoding,
            "source_path": document if source_path is _MISSING else source_path,
        }
        _copy_explicit(request, case, "seed", "include_confidence", "output_format")
        steps = _explicit(case, "sampling_steps", "num_steps")
        if steps is not _MISSING:
            request["sampling_steps"] = steps
        return request
    if task == "unconditional_text_generation":
        if any(
            _explicit(case, name) is not _MISSING
            for name in (
                "prompt",
                "test_prompt",
                "source_text",
                "prompt_file",
                "prompt_repeat",
                "token_ids",
            )
        ):
            raise BenchmarkError("unconditional text generation has no prompt input")
        return _text_controls(case, include_defaults=False)
    if task in _LATENT_TEXT | _LATENT_STEPS:
        return _latent_request(task, case, root)
    if task in {"image_to_metric_geometry", "monocular_geometry"}:
        request = {"image_path": _semantic_asset(case, root, "image_path", "image", "test_image")}
        _copy_explicit(request, case, "fov_x")
        return request
    if task in {"series_to_regression_distribution", "series_to_regression_values"}:
        values = _explicit(case, "past_values")
        if not isinstance(values, list) or not values:
            raise BenchmarkError("regression testcase requires nonempty past_values")
        request = {"past_values": deepcopy(values)}
        _copy_explicit(request, case, "observed_mask", "shape", "frequency")
        if task == "series_to_regression_distribution":
            _copy_explicit(request, case, "distribution")
        elif _explicit(case, "distribution") is not _MISSING:
            raise BenchmarkError("deterministic target regression has no distribution selector")
        return request
    if task in _BATCH_SPEECH:
        for name in (
            "source_language",
            "target_language",
            "language",
            "max_new_tokens",
            "max_output_tokens",
            "streaming",
        ):
            if name in case:
                raise BenchmarkError(f"batch speech {name} belongs to each inputs.items entry")
        inputs = _inputs(case)
        items = _explicit(case, "items")
        if set(inputs) != {"items"} or not isinstance(items, list) or not items:
            raise BenchmarkError("batch speech requires only a nonempty inputs.items array")
        prepared = []
        for item in items:
            if not isinstance(item, Mapping):
                raise BenchmarkError("batch speech items must be objects")
            entry = deepcopy(dict(item))
            path = _semantic_asset(item, root, "audio_path", "audio")
            entry.pop("audio", None)
            entry["audio_path"] = path
            prepared.append(entry)
        return {"items": prepared}
    if task == "text_translation":
        request = {
            "source_text": _semantic_prompt(case, root, "source_text"),
            **_text_controls(case, include_defaults=False),
        }
        _copy_explicit(request, case, "source_language", "target_language")
        # An E2E batch of {text, source, target} pairs: the first pair's languages
        # go with its text, which _semantic_prompt timed.
        items = case.get("inputs")
        if isinstance(items, list) and items and isinstance(items[0], Mapping):
            first = items[0]
            if first.get("text") == request["source_text"]:
                for name, target in (("source", "source_language"), ("target", "target_language")):
                    if isinstance(first.get(name), str) and first[name]:
                        request.setdefault(target, first[name])
        return request
    if task in _BATCH_FORECAST:
        inputs = _inputs(case)
        items = _explicit(case, "items")
        if set(inputs) != {"items"} or not isinstance(items, list) or not items:
            raise BenchmarkError("batch forecast requires only a nonempty inputs.items array")
        if any(not isinstance(item, Mapping) for item in items):
            raise BenchmarkError("batch forecast items must be objects")
        # Preserve masks, nulls, axes and per-item Config. The native Task owns validation.
        return {"items": deepcopy(items)}
    if task in _SEMANTIC_REMAINING:
        return _semantic_remaining_request(task, case, root)
    if task in {
        "text_to_audio",
        "text_to_speech",
        "streaming_text_to_speech",
        "speech_to_speech_response",
        "speech_transcription",
        "speech_translation",
        "streaming_speech_transcription",
    }:
        return _semantic_audio_request(task, case, root)
    if task in {"text_continuation", "conditional_text_generation"}:
        return {**_text_source_request(case, root), **_text_controls(case, include_defaults=False)}
    if task in {
        "corrupted_text_reconstruction",
        "text_summarization",
        "images_text_to_text",
        "audio_text_to_text",
        "video_text_to_text",
        "audio_video_text_to_text",
    }:
        if _explicit(case, "token_ids") is not _MISSING:
            raise BenchmarkError(f"token_ids is not accepted by {task}")
        if task == "audio_video_text_to_text":
            prompt = _optional_prompt(case, "Describe the audio and video.")
            request = {
                "prompt": prompt,
                **_text_controls(case, include_defaults=False),
            }
            request.setdefault("max_new_tokens", 64)
            request.update(_video_inputs(task, case, root, 4))
            if (
                _explicit(
                    case, "audio_path", "test_input_audio", "audio", "speech_source_relative_path"
                )
                is not _MISSING
            ):
                request["audio_path"] = _audio_path(case, root)
            return request
        request = _text_request(case, root, include_defaults=False)
        if task == "images_text_to_text":
            request["image_path"] = _image_path(case, root)
        elif task == "audio_text_to_text":
            request["audio_path"] = _audio_path(case, root)
        elif task == "video_text_to_text":
            request.update(_video_inputs(task, case, root, 4))
        return request
    # No video: the worker runs the same bundle's image-text Task (or text continuation without an image).
    if task == "image_video_text_to_text":
        if _explicit(case, "token_ids") is not _MISSING:
            raise BenchmarkError(f"token_ids is not accepted by {task}")
        request = _text_request(case, root, include_defaults=False)
        if _explicit(case, "image_path", "test_image", "image") is not _MISSING:
            request["image_path"] = _image_path(case, root)
        return request
    if task == "text_generation":
        if _explicit(case, "token_ids") is not _MISSING:
            raise BenchmarkError("token_ids requires a semantic TextSource Task")
        return _text_request(case, root)
    if task == "vision_language_generation":
        if _explicit(case, "token_ids") is not _MISSING:
            raise BenchmarkError("token_ids is not a vision-language text input")
        return {**_text_request(case, root), "image_path": _image_path(case, root)}
    if task in {"image_generation", "image_edit", "image_generation_batch"}:
        return _image_generation_request(task, case, root)
    if task == "world_model_generation":
        return _world_request(case, root)
    if task == "audio_generation":
        return _audio_generation_request(case, root)
    if task == "speech_to_speech":
        return {
            "audio_path": _audio_path(case, root),
            "max_new_tokens": int(
                _record_value(
                    case,
                    "max_new_tokens",
                    "speech_test_max_frames",
                    default=case.get("speech_test_max_frames", case.get("max_new_tokens", 50)),
                )
            ),
            "seed": int(case.get("seed", -1)),
            "tail_frames": int(_inputs(case).get("tail_frames", 0)),
        }
    if task == "speech_session":
        return {
            "audio_path": _audio_path(case, root),
            "seed": int(case.get("seed", 0)),
            "tail_frames": int(_inputs(case).get("tail_frames", -1)),
        }
    if task == "audio_codec":
        req: dict[str, Any] = {}
        if (
            _explicit(
                case, "audio_path", "test_input_audio", "audio", "speech_source_relative_path"
            )
            is not _MISSING
        ):
            req["audio_path"] = _audio_path(case, root)
        codebooks = _explicit(case, "num_codebooks", "codebooks")
        if codebooks is not _MISSING:
            req["num_codebooks"] = int(codebooks)
        return req
    if task in {"document_encoding", "document_tokens_to_token_and_pooled_features"}:
        token_ids = _explicit(case, "token_ids")
        boxes = _explicit(case, "boxes")
        if task == "document_encoding" and token_ids is _MISSING and boxes is _MISSING:
            return {
                "token_ids": [101, 7592, 102],
                "boxes": [[0.0, 0.0, 0.0, 0.0], [0.1, 0.1, 0.3, 0.2], [0.0, 0.0, 0.0, 0.0]],
            }
        if not isinstance(token_ids, list) or not token_ids:
            raise BenchmarkError("document_encoding requires nonempty token_ids")
        if not isinstance(boxes, list) or len(boxes) != len(token_ids):
            raise BenchmarkError("document_encoding boxes must match token_ids length")
        semantic = task == "document_tokens_to_token_and_pooled_features"
        if semantic and (
            not all(type(v) is int and -(2**31) <= v < 2**31 for v in token_ids)
            or not all(isinstance(box, list) and len(box) == 4 for box in boxes)
        ):
            raise BenchmarkError(
                "document layout requires int32 token IDs and four coordinates per box"
            )
        req = {"token_ids": [int(v) for v in token_ids], "boxes": [list(b) for b in boxes]}
        for key in ("attention_mask", "token_type_ids"):
            val = _explicit(case, key)
            if val is not _MISSING:
                if not isinstance(val, list) or (
                    len(val) != len(token_ids) and not (semantic and not val)
                ):
                    raise BenchmarkError(f"document_encoding {key} must match token_ids length")
                if semantic and not all(type(v) is int and -(2**31) <= v < 2**31 for v in val):
                    raise BenchmarkError(f"document layout {key} requires int32 values")
                req[key] = [int(v) for v in val]
        return req
    if task == "video_classification":
        return _video_inputs(task, case, root, 32)
    if task == "video_segmentation":
        return {"prompt": _optional_prompt(case, ""), **_video_inputs(task, case, root, 2)}
    if task in {"transcription", "transcription_streaming"}:
        return _transcription_request(case, root, streaming=task.endswith("_streaming"))
    if task in {"embedding", "encoding"}:
        return {"prompt": _prompt(case, root), "batch_size": 1}
    if task == "reranking":
        record = _operand_source(case, "query", "query", "prompt")
        if record is case:
            inputs = _inputs(case)
            query = inputs.get("query", inputs.get("prompt", case.get("query", case.get("prompt"))))
        else:
            query = _explicit(record, "query", "prompt")
        documents = _input_value(case, "documents", case.get("documents"))
        if not isinstance(query, str) or not query:
            raise BenchmarkError("reranking testcase requires inputs.prompt or inputs.query")
        if not isinstance(documents, list) or not documents:
            raise BenchmarkError("reranking testcase requires non-empty inputs.documents")
        return {"query": query, "documents": [str(value) for value in documents]}
    if task in {
        "segmentation",
        "prompted_segmentation",
        "text_prompted_segmentation",
        "classification",
        "object_detection",
        "document_layout",
        "image_features",
    }:
        request: dict[str, Any] = {
            "image_path": _semantic_asset(case, root, "image_path", "test_image", "image")
            if task == "document_layout"
            else _image_path(case, root),
            "batch_size": 1,
        }
        if task == "prompted_segmentation":
            request.update(
                point_x=float(case.get("point_x", 0.5)),
                point_y=float(case.get("point_y", 0.5)),
                is_foreground=bool(case.get("is_foreground", True)),
            )
        if task == "text_prompted_segmentation":
            request["prompt"] = _prompt(case, root)
        return request
    if task == "stereo_disparity":
        return {
            "left_image_path": _input_asset(
                case, root, "left_image_path", "left_image", "left image"
            ),
            "right_image_path": _input_asset(
                case, root, "right_image_path", "right_image", "right image"
            ),
        }
    if task in {
        "time_series_forecast",
        "series_to_point_forecast",
        "series_to_quantile_forecast",
        "series_to_point_and_quantile_forecast",
    }:
        values = _input_value(case, "past_values")
        if not isinstance(values, list) or not values:
            raise BenchmarkError("forecast testcase requires inputs.past_values")
        frequency = _input_value(
            case, "frequency", 0 if task == "time_series_forecast" else _MISSING
        )
        request = _forecast_inputs(case, values, semantic=task != "time_series_forecast")
        if frequency is not _MISSING:
            if isinstance(frequency, bool) or not isinstance(frequency, int):
                raise BenchmarkError("forecast frequency must be an integer")
            request["frequency"] = frequency
        if task != "time_series_forecast":
            # Other inputs are per-series Task Config, such as Autoformer's series_id,
            # last_month and series_age; the native Task rejects undeclared fields.
            for name, value in _inputs(case).items():
                if name not in {"past_values", "observed_mask", "frequency"}:
                    request.setdefault(name, deepcopy(value))
        return request
    if task == "robot_control":
        return {
            "image_path": _input_asset(case, root, "image_path", "image", "observation image"),
            "state_path": _input_asset(case, root, "state_path", "state", "observation state"),
        }
    raise BenchmarkError(f"task {task!r} has no request resolver")


_MISSING = object()


class DataFileInputs(dict):
    """Remember the origin of fields that the Task later interprets as file paths."""

    def __init__(self, directory: Path):
        super().__init__()
        self.directory = directory


class ExternalRecordCase(dict):
    """Resolve each logical operand from the data record before its template."""

    def __init__(self, template: Mapping[str, Any], record: Mapping[str, Any]):
        if "inputs" in record:
            raise BenchmarkError(
                "place public request fields directly in the record, outside inputs"
            )
        super().__init__(template)
        nested = _inputs(template)
        self["inputs"] = dict(nested)
        self.record = record
        self.consumed: set[str] = set()
        self.targets: set[str] = set()
        for key, value in record.items():
            if key == "config" or (key in template and key not in nested):
                self[key] = value
            else:
                self["inputs"][key] = value

    def worker_overrides(self, resolved: Mapping[str, Any]) -> dict[str, Any]:
        # A manifest alias such as prompt_file becomes its resolved worker field.
        # Other explicit keys retain their precedence over family and CLI defaults.
        values = {key: resolved[key] for key in self.targets if key in resolved}
        for key, value in self.record.items():
            if key not in self.consumed:
                values[key] = value
            elif key in resolved:
                values[key] = resolved[key]
        return values


def _operand_source(
    case: Mapping[str, Any], target: str | tuple[str, ...] | None, *names: str
) -> Mapping[str, Any]:
    if isinstance(case, ExternalRecordCase):
        present = case.record.keys() & set(names)
        if present:
            if target is not None:
                case.consumed.update(present)
                case.targets.update((target,) if isinstance(target, str) else target)
            return case.record
    return case


def _input_value(
    case: Mapping[str, Any],
    name: str,
    default: Any = None,
    *,
    target: str | tuple[str, ...] | None = None,
) -> Any:
    source = _operand_source(case, target or name, name)
    return (_inputs(case) if source is case else source).get(name, default)


def _record_value(case: Mapping[str, Any], target: str, *aliases: str, default: Any) -> Any:
    """Use one explicit record spelling ahead of the existing manifest default."""
    names = (target, *aliases)
    source = _operand_source(case, target, *names)
    return default if source is case else _explicit(source, *names)


_PROMPT_SOURCES = ("prompt", "test_prompt", "source_text", "prompt_file", "prompt_repeat")
_MEDIA_STEP_SOURCES = ("num_steps", "num_inference_steps", "num_sampling_steps")


def _explicit(case: Mapping[str, Any], *names: str) -> Any:
    case = _operand_source(case, names[0], *names)
    values = [
        (name, source[name]) for source in (case, _inputs(case)) for name in names if name in source
    ]
    if len(values) > 1:
        raise BenchmarkError(
            f"duplicate input/control for {names[0]}: {', '.join(name for name, _ in values)}"
        )
    return values[0][1] if values else _MISSING


def _optional_prompt(case: Mapping[str, Any], default: str) -> str:
    prompt = _explicit(case, "prompt", "test_prompt", "source_text")
    if prompt is _MISSING:
        return default
    if not isinstance(prompt, str):
        raise BenchmarkError("prompt must be a string")
    return prompt


def _forecast_number(value: Any) -> float:
    if isinstance(value, bool):
        raise BenchmarkError("forecast inputs must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise BenchmarkError("forecast inputs must be numeric") from error
    if not math.isfinite(number):
        raise BenchmarkError("forecast inputs must be finite")
    return number


def _forecast_inputs(
    case: Mapping[str, Any], values: list[Any], *, semantic: bool
) -> dict[str, Any]:
    mask = _input_value(case, "observed_mask", _MISSING)
    request: dict[str, Any] = {}
    if mask is not _MISSING:
        if not isinstance(mask, list) or (len(mask) != len(values) and (semantic or mask)):
            raise BenchmarkError("observed_mask must be an array matching past_values")
        mask = [_forecast_number(value) for value in mask]
        if semantic and any(value not in (0, 1) for value in mask):
            raise BenchmarkError("observed_mask must contain zero or one")
        request["observed_mask"] = mask
    # The semantic worker represents an unobserved value with a JSON null.
    request["past_values"] = [
        None
        if value is None and semantic and mask is not _MISSING and mask[i] == 0
        else _forecast_number(value)
        for i, value in enumerate(values)
    ]
    return request


def _semantic_asset(case: Mapping[str, Any], root: Path, *names: str) -> str:
    source = _operand_source(case, names[0], *names)
    value = _explicit(source, *names)
    if not isinstance(value, str) or not value or "\0" in value:
        raise BenchmarkError(f"testcase requires {names[0]} path")
    return str(_asset(value, source.directory if isinstance(source, DataFileInputs) else root))


def _semantic_prompt(case: Mapping[str, Any], root: Path, target: str = "prompt") -> str:
    source = _operand_source(case, target, *_PROMPT_SOURCES)
    from_record = source is not case
    prompt = _explicit(source, "prompt", "test_prompt", "source_text")
    repeated = _explicit(source, "prompt_repeat")
    file = _explicit(source, "prompt_file")
    if sum(value is not _MISSING for value in (prompt, repeated, file)) > 1:
        raise BenchmarkError("duplicate prompt sources")
    if prompt is not _MISSING:
        if not isinstance(prompt, str):
            raise BenchmarkError("prompt must be a string")
        return prompt
    if repeated is not _MISSING:
        if not isinstance(repeated, Mapping):
            raise BenchmarkError("prompt_repeat must be an object")
        count = repeated.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise BenchmarkError("prompt_repeat.count must be a positive integer")
        parts = [repeated.get(key, "") for key in ("text", "separator", "suffix")]
        if not all(isinstance(value, str) for value in parts):
            raise BenchmarkError("prompt_repeat text/separator/suffix must be strings")
        text, separator, suffix = parts
        if from_record:
            size = count * len(text.encode("utf-8")) + (count - 1) * len(separator.encode("utf-8"))
            if size + len(suffix.encode("utf-8")) > 16 * 1024 * 1024:
                raise BenchmarkError("expanded record prompt exceeds 16 MiB")
        if not text and not separator:
            return suffix
        return (text + separator) * (count - 1) + text + suffix
    if file is not _MISSING:
        if not isinstance(file, str) or not file:
            raise BenchmarkError("prompt_file must be a path string")
        value = _prompt_file_text(file, root)
        if not isinstance(value, str):
            raise BenchmarkError("prompt file must contain a string prompt")
        return value
    value = _e2e_manifest_text(case, root)
    if value is not None:
        return value
    raise BenchmarkError("testcase requires a prompt")


def _prompt_file_text(file: str, root: Path) -> Any:
    path = _asset(file, root)
    value = path.read_text(encoding="utf-8").strip()
    if path.suffix == ".json":
        parsed = json.loads(value)
        value = parsed.get("prompt") if isinstance(parsed, Mapping) else None
    return value


# E2E manifests also name their test text in these fields (a list holds the E2E
# batch; the benchmark times its first entry).
_E2E_TEXT_FIELDS = ("prompts", "texts", "queries", "query", "questions", "question", "requests")
_E2E_TEXT_FILES = ("input_fixture", "input_text_file")


def _first_text(value: Any) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, Mapping):
        value = value.get("prompt", value.get("text"))
    return value if isinstance(value, str) and value else None


def _e2e_manifest_text(case: Mapping[str, Any], root: Path) -> str | None:
    """The first test text of an E2E manifest testcase that has no ``prompt`` field."""
    for name in _E2E_TEXT_FIELDS:
        value = _first_text(case.get(name))
        if value is not None:
            return value
    inputs = case.get("inputs")
    value = _first_text(inputs if isinstance(inputs, list) else (inputs or {}).get("text"))
    if value is not None:
        return value
    for name in _E2E_TEXT_FILES:
        file = case.get(name)
        if isinstance(file, str) and file:
            value = _prompt_file_text(file, root)
            if isinstance(value, str) and value:
                return value
    return None


def _text_source_request(case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    source = _operand_source(case, "prompt", "token_ids", *_PROMPT_SOURCES)
    token_ids = _explicit(source, "token_ids")
    # An E2E testcase may keep its text next to the token IDs it sends, and state
    # which one it sends in "input" (CTRL, GPT-BigCode; runtimes without a tokenizer).
    selected = case.get("input") if source is case else None
    if token_ids is _MISSING or selected == "text":
        return {"prompt": _semantic_prompt(case, root)}
    if selected != "token_ids" and any(
        _explicit(source, name) is not _MISSING
        for name in (
            "prompt",
            "test_prompt",
            "source_text",
            "prompt_repeat",
            "prompt_file",
        )
    ):
        raise BenchmarkError("text source requires exactly one text or token_ids input")
    if not isinstance(token_ids, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or not -(1 << 31) <= value < (1 << 31)
        for value in token_ids
    ):
        raise BenchmarkError("token_ids must be an int32 array")
    return {"token_ids": list(token_ids)}


def _copy_explicit(request: dict[str, Any], case: Mapping[str, Any], *names: str) -> None:
    for name in names:
        value = _explicit(case, name)
        if value is not _MISSING:
            request[name] = value


def _latent_request(task: str, case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    if task in _LATENT_TEXT:
        request = _text_controls(case, include_defaults=False)
        operands = (
            ("condition_latents_path", "condition_latents_raw"),
            ("condition_mask_path", "condition_mask_raw"),
            ("initial_latents_path", "initial_latents_raw"),
            ("sde_noises_path", "sde_noise_path", "sde_noise_raw"),
            ("sampling_steps_path", "sampling_steps_raw"),
        )
        for names in operands:
            if _explicit(case, *names) is not _MISSING:
                request[names[0]] = _semantic_asset(case, root, *names)
        conditioned = task == "latent_conditioned_text_generation"
        if conditioned:
            if not {"condition_latents_path", "condition_mask_path"} <= request.keys():
                raise BenchmarkError("conditioned generation requires condition latents and mask")
        elif "condition_latents_path" in request or "condition_mask_path" in request:
            raise BenchmarkError("raw condition inputs require the conditioned latent Task")
        elif not {"initial_latents_path", "sde_noises_path"} & request.keys():
            raise BenchmarkError("latent replay requires initial latents or SDE noise")
        if any(
            _explicit(case, name) is not _MISSING
            for name in (
                "prompt",
                "test_prompt",
                "source_text",
                "prompt_file",
                "prompt_repeat",
            )
        ):
            request["prompt"] = _semantic_prompt(case, root)
        _copy_explicit(request, case, "sampling_steps")
        return request
    request: dict[str, Any] = {}
    packed = any(
        _explicit(case, *names) is not _MISSING
        for names in (
            ("branch_path", "branch"),
            ("trunk_path", "trunk"),
        )
    )
    if packed:
        for names in (("branch_path", "branch"), ("trunk_path", "trunk")):
            request[names[0]] = _semantic_asset(case, root, *names)
        if any(
            _explicit(case, name) is not _MISSING
            for name in (
                "latents_path",
                "shape",
                "timestep",
                "self_condition_path",
            )
        ):
            raise BenchmarkError(
                "native-packed branch/trunk cannot be combined with logical latent inputs"
            )
    else:
        request["latents_path"] = _semantic_asset(case, root, "latents_path")
        for name in ("shape", "timestep"):
            value = _explicit(case, name)
            if value is _MISSING:
                raise BenchmarkError(f"logical latent input requires {name}")
            request[name] = deepcopy(value)
        if _explicit(case, "self_condition_path") is not _MISSING:
            request["self_condition_path"] = _semantic_asset(case, root, "self_condition_path")
    _copy_explicit(request, case, "self_cond_cfg_scale")
    return request


def _crop_batches(items: Any, root: Path) -> list[dict[str, Any]]:
    if not isinstance(items, list) or not items:
        raise BenchmarkError("pose provider requires nonempty preprocessed crop_batches")
    prepared = []
    for item in items:
        if not isinstance(item, Mapping):
            raise BenchmarkError("crop_batches entries must be objects")
        result = {}
        for name in ("stage", "iteration", "shape"):
            value = _explicit(item, name)
            if value is _MISSING:
                raise BenchmarkError(f"preprocessed crop batch requires {name}")
            result[name] = deepcopy(value)
        independent = _explicit(item, "pose_independent")
        if independent is not _MISSING and type(independent) is not bool:
            raise BenchmarkError("pose_independent must be a boolean")
        if independent is True:
            if _explicit(item, "query_poses_path") is not _MISSING:
                raise BenchmarkError("a pose-independent crop cannot also specify query_poses_path")
            result["pose_independent"] = True
        else:
            result["query_poses_path"] = _semantic_asset(item, root, "query_poses_path")
        for name in ("rendered_path", "observed_path"):
            result[name] = _semantic_asset(item, root, name)
        prepared.append(result)
    return prepared


def _pose_input(case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    result = {"candidate_poses_path": _semantic_asset(case, root, "candidate_poses_path")}
    for name in ("hypothesis_count", "mesh_diameter_meters"):
        value = _explicit(case, name)
        if value is _MISSING:
            raise BenchmarkError(f"pose input requires {name}")
        result[name] = value
    result["crop_batches"] = _crop_batches(_explicit(case, "crop_batches"), root)
    if "config" in case:
        result["config"] = deepcopy(case["config"])
    return result


def _request_count(case: Mapping[str, Any], count: int, request: dict[str, Any]) -> None:
    supplied = _explicit(case, "batch_size")
    if supplied is _MISSING:
        return
    if isinstance(supplied, bool) or not isinstance(supplied, int) or supplied != count:
        raise BenchmarkError(f"batch_size must equal actual request count {count}")
    request["batch_size"] = supplied


def _check_semantic_duplicates(request: Mapping[str, Any]) -> None:
    shared = set(request) - {"config", "item_configs", "seeds"}
    nested = request.get("config", {})
    if shared & nested.keys():
        raise BenchmarkError("duplicate flat/nested family Config")
    shared |= nested.keys()
    if "seeds" in request:
        if "seed" in shared:
            raise BenchmarkError("duplicate global seed and item seeds")
        shared.add("seed")
    for config in request.get("item_configs", []):
        if shared & config.keys():
            raise BenchmarkError("duplicate shared/item family Config")


def _semantic_remaining_request(task: str, case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    inputs = _inputs(case)
    if "config" in inputs:
        raise BenchmarkError("family Config belongs in testcase.config, not inputs.config")
    generation = task in {
        "text_to_image",
        "images_text_to_image_edit",
        "batch_text_to_image",
        "text_to_video",
        "image_text_action_to_video",
    }
    if generation:
        return _semantic_media_request(task, case, root)
    request: dict[str, Any] = {}
    if task == "text_to_head_scores":
        if _explicit(case, "role") is not _MISSING:
            raise BenchmarkError("head scores do not accept an embedding role")
        return _text_source_request(case, root)
    if task == "text_entity_pair_to_relation_scores":
        fields = ("text", "prompt", "subject", "object", "subject_span", "object_span")
        source = _operand_source(
            case, ("prompt", "subject_span", "object_span"), "examples", *fields
        )
        if source is not case and "examples" in source and any(key in source for key in fields):
            raise BenchmarkError("provide relation examples or flat operands, not both")
        examples = source.get("examples")
        if isinstance(examples, list) and examples and isinstance(examples[0], Mapping):
            item = examples[0]
        elif source is not case and "examples" in source:
            raise BenchmarkError(
                "record examples must be a nonempty array starting with an example object"
            )
        else:
            item = source
        if source is not case and "text" in item and "prompt" in item:
            raise BenchmarkError("provide one relation text or prompt")
        text = item.get("text") or item.get("prompt")
        if not isinstance(text, str) or not text:
            raise BenchmarkError("text_entity_pair_to_relation_scores requires text")
        raw = text.encode("utf-8")
        if "subject_span" in item or "object_span" in item:
            if source is not case and ("subject" in item or "object" in item):
                raise BenchmarkError("provide relation spans or entity strings, not both")
            subj_span, obj_span = item.get("subject_span"), item.get("object_span")
            for span in (subj_span, obj_span):
                if (
                    not isinstance(span, list)
                    or len(span) != 2
                    or not all(type(x) is int for x in span)
                    or not 0 <= span[0] < span[1] <= len(raw)
                ):
                    raise BenchmarkError(
                        "relation spans must be nonempty byte ranges within the text"
                    )
        else:
            subject, obj = item.get("subject"), item.get("object")
            if not isinstance(subject, str) or not subject or not isinstance(obj, str) or not obj:
                raise BenchmarkError(
                    "text_entity_pair_to_relation_scores requires subject/object spans or strings"
                )
            s_idx = raw.find(subject.encode("utf-8"))
            o_idx = raw.find(obj.encode("utf-8"))
            if s_idx < 0 or o_idx < 0:
                raise BenchmarkError("subject/object string not found in text")
            subj_span = [s_idx, s_idx + len(subject.encode("utf-8"))]
            obj_span = [o_idx, o_idx + len(obj.encode("utf-8"))]
        return {"prompt": text, "subject_span": subj_span, "object_span": obj_span}
    if task == "text_prediction_positions_to_token_scores":
        req: dict[str, Any] = {}
        for key in (
            "token_ids",
            "attention_mask",
            "segment_ids",
            "prediction_positions",
            "blocked_attention",
        ):
            value = _explicit(case, key)
            if key == "blocked_attention" and value is _MISSING:
                continue
            if value is _MISSING:
                raise BenchmarkError(f"text_prediction_positions_to_token_scores requires {key}")
            if not isinstance(value, list) or any(type(item) is not int for item in value):
                raise BenchmarkError(f"{key} must be an array of integers")
            req[key] = value
        return req
    if task in {"video_to_token_features", "text_video_to_relevance"}:
        default = 32 if task == "text_video_to_relevance" else 64
        req = _video_inputs(task, case, root, default)
        if task == "text_video_to_relevance":
            candidates = _explicit(case, "queries", "candidates")
            if (
                not isinstance(candidates, list)
                or not candidates
                or not all(isinstance(q, str) for q in candidates)
            ):
                raise BenchmarkError(
                    "text_video_to_relevance requires queries or candidates as strings"
                )
            req["queries"] = list(candidates)
        return req
    if task in {"text_to_pooled_features", "text_to_token_features", "text_to_embedding"}:
        if task == "text_to_embedding":
            if _explicit(case, "token_ids") is not _MISSING:
                raise BenchmarkError("text_to_embedding requires UTF-8 text, not token_ids")
            request["prompt"] = _semantic_prompt(case, root)
        else:
            request.update(_text_source_request(case, root))
        role = _explicit(case, "role")
        if role is not _MISSING:
            if task != "text_to_embedding" or role not in ("default", "query", "document"):
                raise BenchmarkError(
                    "embedding role must be default, query, or document on text_to_embedding"
                )
            request["role"] = role
    elif task == "text_query_documents_to_relevance":
        query = _explicit(case, "query", "prompt")
        documents = _explicit(case, "documents")
        if not isinstance(query, str):
            raise BenchmarkError("rerank query must be a string")
        if not isinstance(documents, list) or not all(isinstance(item, str) for item in documents):
            raise BenchmarkError("rerank documents must be a list of strings")
        request.update(query=query, documents=list(documents))
    elif task == "document_words_to_token_features":
        request["image_path"] = _semantic_asset(case, root, "image_path", "image", "test_image")
        words = _explicit(case, "words")
        if words is not _MISSING:
            if not isinstance(words, list) or not words:
                raise BenchmarkError("document words must be a nonempty list")
            request["words"] = words
            _copy_explicit(request, case, "normalized_boxes")
        else:
            request["words"] = [
                {"text": "Invoice", "box": [0.1, 0.2, 0.35, 0.3]},
                {"text": "Total", "box": [0.4, 0.2, 0.65, 0.3]},
                {"text": "42.00", "box": [0.7, 0.2, 0.9, 0.3]},
            ]
            request["normalized_boxes"] = True
    elif task == "stereo_images_to_disparity":
        request["left_image_path"] = _semantic_asset(case, root, "left_image_path", "left_image")
        request["right_image_path"] = _semantic_asset(case, root, "right_image_path", "right_image")
    else:
        request["image_path"] = _semantic_asset(case, root, "image_path", "image", "test_image")
        if task == "image_trimap_to_alpha":
            if _explicit(case, "trimap_path", "trimap") is not _MISSING:
                request["trimap_path"] = _semantic_asset(case, root, "trimap_path", "trimap")
        elif task == "image_state_to_action_chunk":
            request["state_path"] = _semantic_asset(case, root, "state_path", "state")
        elif task == "image_text_to_points":
            prompt = _explicit(case, "prompt", "test_prompt", "query")
            if prompt is not _MISSING and not isinstance(prompt, str):
                raise BenchmarkError("point detection requires a string prompt")
            request["prompt"] = "" if prompt is _MISSING else prompt
        elif task in {
            "image_points_to_masks",
            "image_text_to_instance_masks",
            "image_text_to_boxes",
        }:
            prompt = _explicit(
                case, "prompt", "test_prompt", "source_text", "prompt_file", "prompt_repeat"
            )
            if task == "image_points_to_masks":
                if prompt is not _MISSING:
                    raise BenchmarkError("point and text prompts are mutually exclusive")
                for name in ("point_x", "point_y", "is_foreground"):
                    value = _explicit(case, name)
                    if value is _MISSING:
                        continue
                    if name == "is_foreground":
                        if not isinstance(value, bool):
                            raise BenchmarkError("is_foreground must be a boolean")
                    elif (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                    ):
                        raise BenchmarkError(f"{name} must be a finite numeric fraction")
                    request[name] = value
            else:
                if any(
                    _explicit(case, name) is not _MISSING
                    for name in ("point_x", "point_y", "is_foreground")
                ):
                    raise BenchmarkError("point and text prompts are mutually exclusive")
                request["prompt"] = _semantic_prompt(case, root)
    _request_count(case, 1, request)
    for name in ("seeds", "batch_seeds", "item_configs", "batch_prompts"):
        if _explicit(case, name) is not _MISSING:
            raise BenchmarkError(f"{name} is not a scalar Task input")
    return request


def _semantic_media_request(task: str, case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    batch = task == "batch_text_to_image"
    if batch:
        if any(
            _explicit(case, name) is not _MISSING
            for name in ("test_prompt", "source_text", "prompt_file", "prompt_repeat")
        ):
            raise BenchmarkError("batch prompts cannot also supply scalar prompt sources")
        prompts = _explicit(case, "prompt", "batch_prompts")
        if (
            not isinstance(prompts, list)
            or not prompts
            or not all(isinstance(value, str) for value in prompts)
        ):
            raise BenchmarkError("batch prompts must be a non-empty list of strings")
        request: dict[str, Any] = {"prompt": list(prompts)}
        count = len(prompts)
    else:
        if _explicit(case, "batch_prompts") is not _MISSING:
            raise BenchmarkError("batch_prompts require a batch Task")
        request = {"prompt": _semantic_prompt(case, root)}
        count = 1
    _request_count(case, count, request)
    media = "video" if task in {"text_to_video", "image_text_action_to_video"} else "image"
    supplied_media = _explicit(case, "media_type")
    if supplied_media is not _MISSING and supplied_media != media:
        raise BenchmarkError(f"{task} requires media_type={media}")
    request["media_type"] = media
    _copy_explicit(
        request,
        case,
        "seed",
        "negative_prompt",
        "height",
        "width",
        "guidance_scale",
        "cfg_scale",
        "num_frames",
    )
    steps = _explicit(case, *_MEDIA_STEP_SOURCES)
    if steps is not _MISSING:
        request["num_steps"] = steps
    source = _operand_source(
        case,
        ("image_path", "image_paths"),
        "image_path",
        "image",
        "test_image",
        "image_paths",
        "images",
    )
    single_image = _explicit(source, "image_path", "image", "test_image")
    images = _explicit(source, "image_paths", "images")
    if single_image is not _MISSING and images is not _MISSING:
        raise BenchmarkError("duplicate image_path and image_paths inputs")
    if task == "images_text_to_image_edit":
        if images is not _MISSING:
            if (
                not isinstance(images, list)
                or not images
                or not all(isinstance(value, str) and value for value in images)
            ):
                raise BenchmarkError("image_paths must be a non-empty ordered list of paths")
            request["image_paths"] = [str(_asset(value, root)) for value in images]
        else:
            request["image_path"] = _semantic_asset(
                source, root, "image_path", "image", "test_image"
            )
    elif task == "image_text_action_to_video":
        if images is not _MISSING:
            raise BenchmarkError("SANA input requires one image_path, not image_paths")
        request["image_path"] = _semantic_asset(case, root, "image_path", "image", "test_image")
        action = _explicit(case, "action")
        camera = _explicit(case, "camera_intrinsics")
        if not isinstance(action, str):
            raise BenchmarkError("SANA action must be a string")
        if not isinstance(camera, list) or not all(
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and (not isinstance(value, float) or math.isfinite(value))
            for value in camera
        ):
            raise BenchmarkError("camera_intrinsics must be a numeric array")
        request.update(action=action, camera_intrinsics=list(camera))
        # Top-level testcase values are reference metadata, not native per-call Config.
        # Explicit inputs remain requests and must reach the loaded Task's validation.
        _copy_explicit(
            request,
            {"inputs": _inputs(case)},
            "translation_speed",
            "rotation_speed_deg",
            "fps",
            "flow_shift",
            "no_action_overlay",
        )
    elif single_image is not _MISSING or images is not _MISSING:
        raise BenchmarkError("image conditioning requires an image-input Task")
    if task != "image_text_action_to_video" and any(
        _explicit(case, name) is not _MISSING for name in ("action", "camera_intrinsics")
    ):
        raise BenchmarkError("action/camera inputs require image_text_action_to_video")
    replay = _explicit(case, "initial_latents_path")
    if replay is not _MISSING:
        if batch:
            raise BenchmarkError("batch replay requires an explicit per-item input protocol")
        request["initial_latents_path"] = _semantic_asset(case, root, "initial_latents_path")
    seeds = _explicit(case, "seeds", "batch_seeds")
    configs = _explicit(case, "item_configs")
    if not batch and (seeds is not _MISSING or configs is not _MISSING):
        raise BenchmarkError("seeds/item_configs require a batch Task")
    if seeds is not _MISSING:
        if (
            not isinstance(seeds, list)
            or len(seeds) != count
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not -(2**63) <= value < 2**63
                for value in seeds
            )
        ):
            raise BenchmarkError("seeds must contain one signed 64-bit integer per prompt")
        request["seeds"] = list(seeds)
    if configs is not _MISSING:
        if (
            not isinstance(configs, list)
            or len(configs) != count
            or not all(isinstance(value, Mapping) for value in configs)
        ):
            raise BenchmarkError("item_configs must contain one object per prompt")
        request["item_configs"] = [dict(value) for value in configs]
    return request


def _text_request(
    case: Mapping[str, Any], root: Path, *, include_defaults: bool = True
) -> dict[str, Any]:
    return {
        "prompt": _prompt(case, root),
        **_text_controls(case, include_defaults=include_defaults),
    }


def _text_controls(case: Mapping[str, Any], *, include_defaults: bool) -> dict[str, Any]:
    inputs = _inputs(case)
    request: dict[str, Any] = {}
    controls = (
        ("max_new_tokens", 128, int),
        ("temperature", 1.0, float),
        ("top_k", 1, int),
        ("top_p", 1.0, float),
        ("min_p", 0.0, float),
        ("seed", -1, int),
        ("repetition_penalty", 1.0, float),
        ("use_chat_template", False, bool),
        ("enable_thinking", True, bool),
    )
    for name, default, convert in controls:
        # Existing paths keep their workload defaults and coercions. Semantic
        # paths preserve explicit types and use family defaults for absent keys.
        if include_defaults:
            source = case if name in case else inputs if name == "temperature" else {}
            raw = source[name] if name in source else default
            if isinstance(raw, list):
                raw = raw[0] if raw else default
            request[name] = convert(raw)
        else:
            value = _explicit(case, name)
            if value is not _MISSING:
                request[name] = value
    for name, legacy_name, convert in (
        ("generation_mode", "text_generation_mode", str),
        ("block_length", "block_length", int),
        ("threshold", "confidence_threshold", float),
    ):
        target = legacy_name if include_defaults else name
        aliases = (name,) if target != name else ()
        value = _record_value(case, target, *aliases, default=inputs.get(name, _MISSING))
        if value is not _MISSING:
            request[target] = convert(value) if include_defaults else value
    for source, target in (
        ("guidance_scale", "guidance_scale"),
        ("cfg_scale", "cfg_scale"),
        ("num_inference_steps", "num_steps"),
    ):
        aliases = (source,) if source != target else ()
        value = _record_value(
            case, target, *aliases, default=case.get(source, inputs.get(source, _MISSING))
        )
        if value is not _MISSING:
            request[target] = value
    return request


def _image_control(
    case: Mapping[str, Any], name: str, default: int | float, *aliases: str
) -> int | float:
    fallback = (
        _inputs(case).get(name, default) if name in {"guidance_scale", "cfg_scale"} else default
    )
    value = _record_value(case, name, *aliases, default=case.get(name, fallback))
    if isinstance(default, int):
        if type(value) in (str, int):
            try:
                return int(value)
            except ValueError:
                pass
        raise BenchmarkError(f"{name} must be an integer")
    if type(value) in (str, int, float):
        try:
            number = float(value)
            if math.isfinite(number):
                return number
        except (ValueError, OverflowError):
            pass
    raise BenchmarkError(f"{name} must be a finite number")


def _image_generation_request(
    task: str, case: Mapping[str, Any], root: Path, *, image_only: bool = False
) -> dict[str, Any]:
    inputs = _inputs(case)
    prompts = inputs.get("batch_prompts")
    if task == "image_generation_batch":
        source = _operand_source(case, "prompt", "prompt", "batch_prompts")
        if source is not case:
            prompts = _explicit(source, "prompt", "batch_prompts")
            if not isinstance(prompts, list) or any(not isinstance(p, str) for p in prompts):
                raise BenchmarkError("batch image record prompt must be an array of strings")
        if not isinstance(prompts, list) or not prompts:
            raise BenchmarkError("batch image testcase requires inputs.batch_prompts")
        prompt_value: str | list[str] = [str(value) for value in prompts]
    else:
        prompt_value = "" if image_only else _prompt(case, root)
    step_source = _operand_source(case, "num_steps", *_MEDIA_STEP_SOURCES)
    if step_source is case:
        steps = int(case.get("num_inference_steps", inputs.get("num_sampling_steps", -1)))
    else:
        steps = _image_control(case, "num_steps", -1, "num_sampling_steps", "num_inference_steps")
    request: dict[str, Any] = {
        "prompt": prompt_value,
        "negative_prompt": str(case.get("negative_prompt", "")),
        "seed": _image_control(case, "seed", -1),
        "num_steps": steps,
        "guidance_scale": _image_control(case, "guidance_scale", -1.0),
        "cfg_scale": _image_control(case, "cfg_scale", -1.0),
        "height": _image_control(case, "height", 0),
        "width": _image_control(case, "width", 0),
        "batch_size": len(prompt_value) if isinstance(prompt_value, list) else 1,
    }
    if task != "initial_image_text_to_video":
        # The legacy image worker reads int32 and float controls. Semantic
        # video uses the selected Task's own configuration types instead.
        for name in ("seed", "height", "width", "num_steps"):
            if not -(1 << 31) <= request[name] < (1 << 31):
                raise BenchmarkError(f"{name} must fit a signed 32-bit integer")
        for name in ("guidance_scale", "cfg_scale"):
            if abs(request[name]) > float.fromhex("0x1.fffffep+127"):
                raise BenchmarkError(f"{name} exceeds the float32 range")
    if task == "image_edit":
        request["image_path"] = _image_path(case, root)
    seeds = _record_value(case, "seeds", "batch_seeds", default=inputs.get("batch_seeds", _MISSING))
    if seeds is not _MISSING:
        if not isinstance(seeds, list) or any(type(value) not in (int, str) for value in seeds):
            raise BenchmarkError("seeds must be an array of integers")
        try:
            request["seeds"] = [int(value) for value in seeds]
        except ValueError as error:
            raise BenchmarkError("seeds must be an array of integers") from error
        if any(not 0 <= value < 2**32 for value in request["seeds"]):
            raise BenchmarkError("seeds must be unsigned 32-bit integers")
    return request


def _initial_image_video_request(case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """The Task's inputs (prompt, initial image) and only the generation controls the testcase states; the
    image is optional here because a testcase may only flag ``initial_image`` and leave the picture to the
    benchmark (an AIPerf suite supplies one of the bundle's size). An image-only model (Stable Video Diffusion)
    states no prompt: its request carries the empty prompt its Task requires."""
    stated = (
        _operand_source(case, None, *_PROMPT_SOURCES) is not case
        or any(case.get(key) for key in ("prompt", "test_prompt", "prompt_file", "prompt_repeat"))
        or any(_inputs(case).get(key) for key in ("prompt", "source_text"))
    )
    if _explicit(case, "seeds", "batch_seeds") is not _MISSING:
        raise BenchmarkError(
            "initial_image_text_to_video accepts a single seed, not a batch of seeds"
        )
    base = _image_generation_request(
        "initial_image_text_to_video", case, root, image_only=not stated
    )
    request: dict[str, Any] = {"prompt": base["prompt"]}
    if base["negative_prompt"]:
        request["negative_prompt"] = base["negative_prompt"]
    source = _operand_source(case, "num_steps", *_MEDIA_STEP_SOURCES)
    if source is not case:
        # The family decides whether explicit step counts, including sentinels, are valid.
        request["num_steps"] = base["num_steps"]
    else:
        steps = _explicit(case, "num_steps", "num_inference_steps")
        if steps is not _MISSING and int(steps) > 0:
            request["num_steps"] = int(steps)
        elif base["num_steps"] > 0:  # inputs.num_sampling_steps
            request["num_steps"] = base["num_steps"]
    for name in ("seed", "height", "width"):
        if base[name] > 0 or (name == "seed" and base[name] == 0):
            request[name] = base[name]
    if base["guidance_scale"] >= 0:
        request["guidance_scale"] = base["guidance_scale"]
    if isinstance(case, ExternalRecordCase):
        # Keep explicit sentinels and unsupported controls for native Task validation.
        for name in case.record.keys() & {"seed", "height", "width", "guidance_scale", "cfg_scale"}:
            request[name] = base[name]
    if _explicit(case, "image_path", "test_image", "image") is not _MISSING:
        request["image_path"] = _image_path(case, root)
    return request


def _world_request(case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    request = _image_generation_request("image_generation", case, root)
    request.update(
        image_path=_image_path(case, root),
        action=str(case.get("action", "")),
        camera_intrinsics=[float(value) for value in case.get("camera_intrinsics", [])],
        media_type="video",
    )
    for name, convert in (
        ("translation_speed", float),
        ("rotation_speed_deg", float),
        ("fps", int),
        ("flow_shift", float),
        ("no_action_overlay", bool),
    ):
        if name in case:
            request[name] = convert(case[name])
    return request


def _semantic_audio_request(task: str, case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    inputs = _inputs(case)
    request = (
        {"prompt": _prompt(case, root)}
        if task in {"text_to_audio", "text_to_speech", "streaming_text_to_speech"}
        else {"audio_path": _audio_path(case, root)}
    )
    # Explicit controls retain their type; absent controls remain family-owned.
    # Preserve irrelevant explicit inputs too, so native validation rejects them.
    for name in (
        "max_new_tokens",
        "talker_max_new_tokens",
        "seed",
        "speaker",
        "tail_frames",
        "language",
        "target_language",
        "streaming",
        "chunk_ms",
    ):
        source = case if name in case else inputs
        if name in source:
            request[name] = source[name]
    if task == "speech_to_speech_response":
        limit = _record_value(case, "max_new_tokens", "speech_test_max_frames", default=_MISSING)
        if limit is not _MISSING:
            request["max_new_tokens"] = limit
        elif "speech_test_max_frames" in case:
            if "max_new_tokens" in request:
                raise BenchmarkError(
                    "speech_test_max_frames and max_new_tokens are duplicate limits"
                )
            request["max_new_tokens"] = case["speech_test_max_frames"]
    return request


def _audio_generation_request(case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    request = {
        "prompt": _prompt(case, root),
        "max_new_tokens": int(case.get("max_new_tokens", 128)),
        "seed": int(case.get("seed", -1)),
    }
    if "talker_max_new_tokens" in case:
        request["talker_max_new_tokens"] = int(case["talker_max_new_tokens"])
    if "speaker" in case:
        request["speaker"] = str(case["speaker"])
    return request


def _transcription_request(
    case: Mapping[str, Any], root: Path, *, streaming: bool
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "audio_path": _audio_path(case, root),
        "max_new_tokens": int(case.get("max_new_tokens", 224)),
        "language": str(case.get("language", "")),
        "streaming": streaming,
    }
    if streaming:
        request["chunk_ms"] = int(case.get("chunk_ms", 160))
    return request


def _inputs(case: Mapping[str, Any]) -> Mapping[str, Any]:
    value = case.get("inputs", {})
    if isinstance(value, list):
        # An E2E batch of texts, read by _e2e_manifest_text; no named inputs.
        return {}
    if not isinstance(value, Mapping):
        raise BenchmarkError("testcase inputs must be an object")
    return value


def _prompt(case: Mapping[str, Any], root: Path) -> str:
    record = _operand_source(case, "prompt", *_PROMPT_SOURCES)
    if record is not case:
        return _semantic_prompt(case, root)
    for key in ("prompt", "test_prompt"):
        value = case.get(key)
        if isinstance(value, str) and value:
            return value
    inputs = _inputs(case)
    for key in ("prompt", "source_text", "text"):
        value = inputs.get(key)
        if isinstance(value, str) and value:
            return value
    repeated = case.get("prompt_repeat")
    if isinstance(repeated, Mapping):
        count = int(repeated.get("count", 0))
        if count < 1:
            raise BenchmarkError("prompt_repeat.count must be positive")
        return str(repeated.get("separator", "")).join(
            [str(repeated.get("text", ""))] * count
        ) + str(repeated.get("suffix", ""))
    prompt_file = case.get("prompt_file")
    if isinstance(prompt_file, str) and prompt_file:
        value = _prompt_file_text(prompt_file, root)
        value = "" if value is None else str(value)
        if value:
            return value
    value = _e2e_manifest_text(case, root)
    if value:
        return value
    raise BenchmarkError("testcase requires a non-empty prompt")


def _image_path(case: Mapping[str, Any], root: Path) -> str:
    keys = ("image_path", "test_image", "image")
    record = _operand_source(case, "image_path", *keys)
    if record is not case:
        return _semantic_asset(record, root, *keys)
    # Keep the existing outer spelling and precedence for older manifests.
    source = case if any(isinstance(case.get(k), str) and case[k] for k in keys) else _inputs(case)
    images = case.get("test_images")
    if (
        source is not case
        and not any(isinstance(source.get(k), str) and source[k] for k in keys)
        and isinstance(images, list)
        and images
        and isinstance(images[0], str)
        and images[0]
    ):
        # An E2E batch of images; the benchmark times the first.
        return str(_asset(images[0], root))
    return _required_asset(source, keys, root, "image")


def _audio_path(case: Mapping[str, Any], root: Path) -> str:
    keys = ("audio_path", "test_input_audio", "audio", "speech_source_relative_path")
    record = _operand_source(case, "audio_path", *keys)
    if record is not case:
        return _semantic_asset(record, root, *keys)
    inputs = _inputs(case)
    for mapping, keys in (
        (case, ("test_input_audio", "audio_path", "audio")),
        (inputs, ("audio", "speech_source_relative_path", "audio_path", "test_input_audio")),
    ):
        try:
            return _required_asset(mapping, keys, root, "audio")
        except BenchmarkError:
            pass
    raise BenchmarkError("testcase requires an audio input")


def _input_asset(case: Mapping[str, Any], root: Path, target: str, alias: str, label: str) -> str:
    source = _operand_source(case, target, target, alias)
    if source is not case:
        return _semantic_asset(source, root, target, alias)
    return _required_asset(_inputs(case), (alias,), root, label)


def _required_asset(
    values: Mapping[str, Any], keys: tuple[str, ...], root: Path, label: str
) -> str:
    for key in keys:
        value = values.get(key)
        if isinstance(value, str) and value:
            return str(_asset(value, root))
    raise BenchmarkError(f"testcase requires {label}")


def _asset(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    resolved = path if path.is_absolute() else (root / path).resolve()
    if not resolved.is_file() and not path.is_absolute():
        # Most family E2E tests read manifest assets from tests/data.
        in_data = (root / "data" / path).resolve()
        if in_data.is_file():
            return in_data
    if not resolved.is_file():
        raise BenchmarkError(f"benchmark asset does not exist: {resolved}")
    return resolved


def _recorded_frame_request(case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """A LeRobot recorded observation (``inputs.frame``: one ``<camera>.png`` per camera, sent as
    ``observation.images.<camera>`` unless ``inputs.cameras`` names them, and observation.json's ``state`` and
    ``task``)."""
    directory = _input_value(case, "frame", target=("images", "state", "prompt"))
    if not isinstance(directory, str) or not directory:
        raise BenchmarkError("testcase requires inputs.frame (a recorded observation directory)")
    frame = Path(directory).expanduser()
    frame = frame if frame.is_absolute() else (root / frame).resolve()
    if not (frame / "observation.json").is_file():
        raise BenchmarkError(f"recorded frame {frame} has no observation.json")
    observation = json.loads((frame / "observation.json").read_text(encoding="utf-8"))
    named = _input_value(case, "cameras", target="images")
    listed = case.get("cameras")
    if named is None and isinstance(listed, list) and listed:
        # A testcase camera list: each named camera reads <camera>.png of the frame.
        if not all(isinstance(name, str) and name for name in listed):
            raise BenchmarkError("cameras must be a list of camera names")
        named = {name: f"{name}.png" for name in listed}
    if named is None:
        named = {
            f"observation.images.{path.stem}": path.name
            for path in sorted(frame.glob("*.png"))
            if not path.name.endswith(".processed.png")
        }
    if not isinstance(named, Mapping) or not named:
        raise BenchmarkError(f"recorded frame {frame} has no camera image")
    for name in named.values():
        if not (frame / str(name)).is_file():
            raise BenchmarkError(f"recorded frame {frame} has no camera image {name}")
    return {
        "images": [
            {"name": str(name), "image_path": str(frame / str(file))}
            for name, file in named.items()
        ],
        "state": [float(value) for value in observation["state"]],
        "prompt": str(observation.get("task", "")),
    }


def _action_chunk_request(case: Mapping[str, Any], root: Path) -> dict[str, Any]:
    from array import array

    if isinstance(case, ExternalRecordCase) and {"images", "state"} <= case.record.keys():
        if "frame" in case.record or "cameras" in case.record:
            raise BenchmarkError("provide named images and state or a recorded frame")
        images = _explicit(case, "images")
        state = _explicit(case, "state")
        if (
            not isinstance(images, list)
            or not images
            or not all(
                isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"]
                for item in images
            )
        ):
            raise BenchmarkError("control input requires named images")
        if not isinstance(state, list) or any(
            type(value) not in (int, float) or not abs(value) <= float.fromhex("0x1.fffffep+127")
            for value in state
        ):
            raise BenchmarkError("control state must be an array of numbers")
        request = {
            "images": [
                {"name": item["name"], "image_path": _semantic_asset(item, root, "image_path")}
                for item in images
            ],
            "state": state,
            "prompt": _optional_prompt(case, ""),
        }
    else:
        request = _recorded_frame_request(case, root)
    source = _operand_source(case, "noise", "noise")
    noise_inputs = _inputs(case) if source is case else source
    if source is not case and isinstance(source["noise"], list):
        values = source["noise"]
        if any(type(value) not in (int, float) for value in values):
            raise BenchmarkError("record noise must contain numbers")
        request["noise"] = list(values)
    elif "noise" in noise_inputs:
        noise = array("f")
        noise.frombytes(Path(_required_asset(noise_inputs, ("noise",), root, "noise")).read_bytes())
        request["noise"] = [float(value) for value in noise]
    return request

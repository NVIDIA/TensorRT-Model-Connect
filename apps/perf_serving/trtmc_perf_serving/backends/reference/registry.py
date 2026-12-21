# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free capability registry for generic Python reference adapters.

Kept free of PyTorch and serving-runtime imports so external qualification and
orchestrator tools can consume the authoritative registry directly.
"""

from __future__ import annotations

from typing import Any, Mapping

# Tasks whose inputs or outputs the generic adapters cannot serve (for example a world-model context,
# a text prompt for masks, audio/video inputs on text/image-only adapters, joint audio-video outputs,
# latent-conditioned decoding, action conditioning, or an initial video frame): only a family's own
# native adapter serves them.
NO_GENERIC_TASKS: frozenset[str] = frozenset({
    "world_model_generation",
    "image_generation_batch",
    "text_prompted_segmentation",
    "image_text_to_instance_masks",
    "initial_image_text_to_video",
    "image_text_action_to_video",
    "text_to_audio_video",
    "audio_text_to_text",
    "video_text_to_text",
    "image_video_text_to_text",
    "audio_video_text_to_text",
    "video_text_to_video_edit",
    "masked_video_text_to_video",
    "latent_conditioned_text_generation",
    "latent_replay_to_text",
})

# Tasks whose native C++ request schema accepts ``TextSource`` (either UTF-8 text or raw ``token_ids``).
TEXT_SOURCE_TASKS: frozenset[str] = frozenset({
    "text_continuation",
    "conditional_text_generation",
    "text_to_token_features",
    "text_to_pooled_features",
    "text_to_head_scores",
    "masked_text_to_token_scores",
    "text_to_replaced_token_scores",
})

_TEXT_SOURCE_OPERATIONS: frozenset[str] = frozenset({
    "generate",
    "encode",
    "head_scores",
    "token_scores",
})

# Authoritative capability metadata for each generic Python reference adapter.
# Operations whose references need upstream checkouts (PersonaPlex, MoGe, LeRobot,
# Fast-FoundationStereo, Boltz, ...) are served only by the TRTMC backend or family adapters.
ADAPTER_CAPABILITIES: Mapping[str, Mapping[str, Any]] = {
    "generate": {
        "module": "text",
        "adapter": "TextGeneration",
        "text_sources": ("prompt", "token_ids"),
        "optional_inputs": ("image_path", "use_chat_template", "enable_thinking"),
    },
    "translate": {"module": "text", "adapter": "Translation", "text_sources": ("source_text",)},
    "encode": {"module": "text", "adapter": "TextEncoder", "text_sources": ("prompt", "token_ids")},
    "embed": {"module": "text", "adapter": "TextEncoder", "text_sources": ("prompt",)},
    "rerank": {"module": "text", "adapter": "Reranker", "text_sources": ("query", "documents")},
    "classify": {"module": "media", "adapter": "Vision", "media_inputs": ("image_path",)},
    "detect": {"module": "media", "adapter": "Vision", "media_inputs": ("image_path",)},
    "segment": {"module": "media", "adapter": "Vision", "media_inputs": ("image_path",)},
    "segment_prompted": {"module": "media", "adapter": "Vision", "media_inputs": ("image_path",)},
    "extract_features": {"module": "media", "adapter": "Vision", "media_inputs": ("image_path",)},
    "transcribe": {"module": "media", "adapter": "SpeechRecognition", "media_inputs": ("audio_path",)},
    "generate_audio": {"module": "media", "adapter": "SpeechSynthesis", "text_sources": ("prompt",)},
    "generate_image": {"module": "media", "adapter": "Diffusion", "text_sources": ("prompt",)},
    "solve": {"module": "media", "adapter": "TimeSeries", "series_inputs": ("past_values",)},
    "regress": {"module": "media", "adapter": "TimeSeries", "series_inputs": ("past_values",)},
}

ADAPTER_SPECS: Mapping[str, tuple[str, str]] = {
    operation: (str(meta["module"]), str(meta["adapter"]))
    for operation, meta in ADAPTER_CAPABILITIES.items()
}


def supported_operations() -> tuple[str, ...]:
    return tuple(sorted(ADAPTER_CAPABILITIES))


def generic_adapter_registry() -> dict[str, dict[str, Any]]:
    """Return a shallow copy of the authoritative generic reference adapter capability registry."""
    return {op: dict(meta) for op, meta in ADAPTER_CAPABILITIES.items()}


def supports_generic_reference(operation: str, task: str | None = None) -> bool:
    """True when a generic Hugging Face reference adapter supports ``(operation, task)``."""
    return operation in ADAPTER_CAPABILITIES and (task is None or task not in NO_GENERIC_TASKS)


def accepts_token_ids(operation: str, task: str | None = None) -> bool:
    """True when ``(operation, task)`` accepts raw ``token_ids`` as a ``TextSource`` input."""
    if operation == "embed":
        return False
    if task is not None:
        return task in TEXT_SOURCE_TASKS
    return operation in _TEXT_SOURCE_OPERATIONS

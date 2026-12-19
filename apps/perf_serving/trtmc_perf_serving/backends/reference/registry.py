# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free capability registry for generic Python reference adapters.

Kept free of PyTorch and serving-runtime imports so external qualification and
orchestrator tools can consume the authoritative registry directly.
"""

from __future__ import annotations

from typing import Any, Mapping

# Tasks whose inputs the generic adapters would silently ignore (for example a world-model context,
# a text prompt for masks, audio/video inputs on text/image-only adapters, or an initial video frame):
# only a family's own native adapter serves them.
NO_GENERIC_TASKS: frozenset[str] = frozenset({
    "world_model_generation",
    "text_prompted_segmentation",
    "initial_image_text_to_video",
    "audio_text_to_text",
    "video_text_to_text",
    "audio_video_text_to_text",
    "video_text_to_video_edit",
    "masked_video_text_to_video",
})

# Authoritative capability metadata for each generic Python reference adapter.
# Operations whose references need upstream checkouts (PersonaPlex, MoGe, LeRobot,
# Fast-FoundationStereo, Boltz, ...) are served only by the TRTMC backend or family adapters.
ADAPTER_CAPABILITIES: Mapping[str, Mapping[str, Any]] = {
    "generate": {
        "module": "text",
        "adapter": "TextGeneration",
        "text_sources": ("prompt",),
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

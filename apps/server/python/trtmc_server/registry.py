# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own model worker processes without leaking serving concerns into the runtime."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ModelNotFoundError, WorkerProtocolError
from .worker import WorkerGroup, WorkerLoadOptions, WorkerProcess, WorkerSession


_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}$")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    bundle: Path
    replicas: int = 1

    def __post_init__(self) -> None:
        if _MODEL_NAME.fullmatch(self.name) is None:
            raise ValueError(f"invalid model name: {self.name!r}")
        if self.replicas <= 0:
            raise ValueError("model replicas must be positive")
        object.__setattr__(self, "bundle", Path(self.bundle))


# Text-to-video, and video that starts from an initial image (input_reference).
VIDEO_CAPABILITIES = frozenset({"video_generation", "initial_image_video_generation"})

class ModelRegistry:
    def __init__(
        self,
        specs: list[ModelSpec],
        *,
        worker_binary: Path,
        load_options: WorkerLoadOptions,
        startup_timeout: float,
        request_timeout: float,
    ) -> None:
        if not specs:
            raise ValueError("at least one model is required")
        if len({spec.name for spec in specs}) != len(specs):
            raise ValueError("model names must be unique")
        self._specs = {spec.name: spec for spec in specs}
        self._order = [spec.name for spec in specs]
        self._worker_binary = worker_binary
        self._load_options = load_options
        self._startup_timeout = startup_timeout
        self._request_timeout = request_timeout
        self._groups: dict[str, WorkerGroup] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._started_at = 0
        self._accepting = False
        self._lock = threading.RLock()

    @property
    def accepting(self) -> bool:
        with self._lock:
            return self._accepting

    def start(self) -> None:
        started: list[WorkerProcess] = []
        try:
            for name in self._order:
                spec = self._specs[name]
                workers: list[WorkerProcess] = []
                metadata: dict[str, Any] | None = None
                for replica in range(spec.replicas):
                    worker = WorkerProcess(
                        name=f"{name}-{replica + 1}",
                        bundle=spec.bundle,
                        trtmc_binary=self._worker_binary,
                        startup_timeout=self._startup_timeout,
                        request_timeout=self._request_timeout,
                        load_options=self._load_options,
                    )
                    worker.start()
                    started.append(worker)
                    self._validate_ready(worker.ready_payload)
                    if metadata is None:
                        metadata = worker.ready_payload
                    elif metadata != worker.ready_payload:
                        raise WorkerProtocolError(f"model {name!r} replicas disagree on metadata")
                    workers.append(worker)
                self._groups[name] = WorkerGroup(name, workers)
                self._metadata[name] = metadata or {}
            with self._lock:
                self._accepting = True
                self._started_at = int(time.time())
        except BaseException:
            for worker in reversed(started):
                worker.close()
            self._groups.clear()
            self._metadata.clear()
            raise

    def close(self) -> None:
        with self._lock:
            self._accepting = False
        for group in reversed(self._groups.values()):
            group.close()
        self._groups.clear()

    def acquire(self, model: str) -> WorkerSession:
        with self._lock:
            if not self._accepting:
                raise RuntimeError("server is draining")
            group = self._groups.get(model)
            if group is None:
                raise ModelNotFoundError(f"model {model!r} is not registered")
            return group.acquire_session()

    def max_tokens(self, model: str, hard_cap: int) -> int:
        metadata = self._metadata.get(model)
        if metadata is None:
            raise ModelNotFoundError(f"model {model!r} is not registered")
        value = metadata.get("default_max_new_tokens", 128)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            value = 128
        return min(value, hard_cap)

    def transcription_token_default(self, model: str) -> int | None:
        metadata = self._metadata.get(model)
        if metadata is None:
            raise ModelNotFoundError(f"model {model!r} is not registered")
        value = metadata.get("default_max_output_tokens")
        return value if type(value) is int and value > 0 else None

    def supports_streaming(self, model: str) -> bool:
        metadata = self._metadata.get(model)
        if metadata is None:
            raise ModelNotFoundError(f"model {model!r} is not registered")
        return (metadata.get("protocol_version") == 2 and
                "streaming_text_continuation" in metadata.get("capabilities", []))

    def supports(self, model: str, capability: str) -> bool:
        metadata = self._metadata.get(model)
        if metadata is None:
            raise ModelNotFoundError(f"model {model!r} is not registered")
        return capability in metadata.get("capabilities", [])

    def video_geometry(self, model: str) -> dict[str, int]:
        if not any(self.supports(model, capability) for capability in VIDEO_CAPABILITIES):
            raise ValueError("model does not support video generation")
        return self._checked_video_geometry(self._metadata[model])

    @staticmethod
    def _checked_video_geometry(metadata: dict) -> dict[str, int]:
        geometry = metadata.get("video", {})
        if (not isinstance(geometry, dict) or
                any(type(geometry.get(k)) is not int or geometry[k] <= 0
                    for k in ("width", "height", "num_frames")) or geometry["num_frames"] < 2 or
                geometry["width"] * geometry["height"] * geometry["num_frames"] > 512 * 1024 * 1024):
            raise WorkerProtocolError("worker does not declare valid video geometry")
        return dict(geometry)

    def default_model(self, capability: str) -> str:
        matches = [name for name in self._order if self.supports(name, capability)]
        if len(matches) != 1:
            raise ValueError("specify model when there is not exactly one compatible model")
        return matches[0]

    def models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": name,
                "object": "model",
                "created": self._started_at,
                "owned_by": "tensorrt-model-connect",
                "trtmc": {"streaming": ("incremental" if self.supports_streaming(name) else
                                         "buffered" if self.supports(name, "text_generation") else "none"),
                          "capabilities": self._metadata.get(name, {}).get("capabilities", []),
                          "protocol_version": self._metadata.get(name, {}).get("protocol_version"),
                          "video": self._metadata.get(name, {}).get("video")},
            }
            for name in self._order
        ]

    def status(self) -> dict[str, Any]:
        model_status = {name: group.status() for name, group in self._groups.items()}
        ready = self.accepting and len(model_status) == len(self._specs) and all(
            status["ready"] for status in model_status.values()
        )
        return {
            "ready": ready,
            "degraded": self.accepting and any(
                status["degraded"] for status in model_status.values()
            ),
            "models": model_status,
        }

    @staticmethod
    def _validate_ready(metadata: dict[str, Any]) -> None:
        if metadata.get("event") != "ready" or type(metadata.get("protocol_version")) is not int or metadata.get("protocol_version") not in (1, 2):
            raise WorkerProtocolError("worker uses an unsupported ready protocol")
        capabilities = metadata.get("capabilities")
        if (not isinstance(capabilities, list) or not capabilities or
                not all(isinstance(value, str) for value in capabilities) or
                not {"text_generation", "embeddings", "reranking", "audio_transcription", "object_detection", "vision_language_generation", "image_generation", "image_edit", *VIDEO_CAPABILITIES}.intersection(capabilities)):
            raise WorkerProtocolError("worker does not advertise a supported capability")
        if VIDEO_CAPABILITIES.intersection(capabilities):
            ModelRegistry._checked_video_geometry(metadata)

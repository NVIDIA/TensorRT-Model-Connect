# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the Python reference adapters."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch

from ..base import BackendError, BackendUnavailable, Invocation
from .registry import supports_generic_reference

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
MODES = ("eager", "compile")


@dataclass(frozen=True)
class ReferenceSpec:
    """How to load one reference: checkpoint, precision, and execution mode."""

    operation: str
    model: str
    revision: str | None = None
    precision: str = "fp16"
    mode: str = "eager"
    trust_remote_code: bool = False
    device: str = "cuda"
    # Golden generation: disable TF32 and request deterministic kernels (slower; not for perf runs).
    deterministic: bool = False
    # Adapter-specific options, e.g. {"processor_kwargs": {...}} for remote-code processors.
    options: Mapping[str, Any] = field(default_factory=dict)
    # A family's own native pipeline: a Python file defining ``Adapter(spec, host)`` with
    # ``invoke(request, artifact_base)`` (families/<family>/reference/adapter.py); see ``NativeHost``.
    adapter: str | None = None
    # The resolved TRTMC Task name (e.g. ``text_continuation``, ``video_text_to_text``), when known.
    task: str | None = None

    @property
    def dtype(self) -> torch.dtype:
        return DTYPES[self.precision]

    @property
    def device_map(self) -> str:
        """``from_pretrained``'s ``device_map``: Transformers models load straight onto ``device``. Building one in
        host memory first needs a host copy as large as the model, and the aarch64 PyTorch allocator keeps much of
        it after the move (Transformers' loader threads allocated it): on Thor, where the CPU and GPU share memory,
        it may not fit next to the GPU reservation. A bare ``"cuda"`` becomes the current device, where inputs moved
        with ``.to("cuda")`` go (Transformers would read it as ``cuda:$LOCAL_RANK``)."""
        if self.device == "cuda" and torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        return self.device

    def pretrained_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.revision:
            kwargs["revision"] = self.revision
        return kwargs

    def model_kwargs(self) -> dict[str, Any]:
        """``from_pretrained`` arguments of a Transformers model: ``pretrained_kwargs`` and the precision,
        named ``dtype`` from Transformers 4.56 on and ``torch_dtype`` before (a family environment may pin
        an older release for its remote code)."""
        import transformers

        major, minor = (int(part) for part in transformers.__version__.split(".")[:2])
        return {**self.pretrained_kwargs(), ("dtype" if (major, minor) >= (4, 56) else "torch_dtype"): self.dtype}


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(call: Callable[[], Any]) -> tuple[Any, float]:
    """Run ``call`` inside inference mode and return (result, wall ms) with device sync."""
    with torch.inference_mode():
        synchronize()
        started = time.perf_counter()
        result = call()
        synchronize()
    return result, (time.perf_counter() - started) * 1000.0


def maybe_compile(module: torch.nn.Module, spec: ReferenceSpec) -> torch.nn.Module:
    """torch.compile ``module.forward`` for compile references, with PyTorch's defaults: the default mode, and
    static shapes until a dimension changes, which then recompiles once as dynamic."""
    if spec.mode == "compile":
        module.forward = torch.compile(module.forward)
    return module


def strict_recompiles() -> None:
    """A compiled function that would recompile past Dynamo's limit raises instead of running eager from then on
    (Dynamo's default), so a compile reference never answers partly in eager mode."""
    import torch._dynamo

    config = torch._dynamo.config
    for name in ("fail_on_recompile_limit_hit", "fail_on_cache_limit_hit"):  # the older name before PyTorch 2.7
        if hasattr(config, name):
            setattr(config, name, True)
            return


def compile_counts() -> dict[str, int]:
    """What torch.compile did in this process so far: the graphs it compiled (recompilations included) and the
    graph breaks between them."""
    from torch._dynamo.utils import counters

    return {"compiled_graphs": int(counters["stats"]["unique_graphs"]),
            "graph_breaks": int(sum(counters["graph_break"].values()))}


_MIN_INT64 = -(1 << 63)
_MAX_INT64 = (1 << 63) - 1
_MAX_UINT64 = (1 << 64) - 1


def require_generic_support(spec: ReferenceSpec) -> None:
    if not supports_generic_reference(spec.operation, spec.task):
        raise BackendUnavailable(
            f"task {spec.task!r} requires a family reference adapter (--reference-adapter); "
            f"the generic {spec.operation!r} adapter cannot serve it"
        )


def required(request: Mapping[str, Any], name: str) -> Any:
    if name not in request:
        raise BackendError(f"{name} is required")
    return request[name]


def parse_int(
    name: str,
    value: Any,
    *,
    minimum: int | None = _MIN_INT64,
    maximum: int | None = _MAX_INT64,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackendError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise BackendError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise BackendError(f"{name} must be <= {maximum}")
    return value


def parse_seed(name: str, value: Any) -> int:
    return parse_int(name, value, minimum=_MIN_INT64, maximum=_MAX_UINT64)


def parse_float(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    exclusive_min: bool = False,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackendError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise BackendError(f"{name} must be a finite number") from None
    if not math.isfinite(result):
        raise BackendError(f"{name} must be a finite number")
    if minimum is not None and (result <= minimum if exclusive_min else result < minimum):
        op = ">" if exclusive_min else ">="
        raise BackendError(f"{name} must be {op} {minimum}")
    if maximum is not None and result > maximum:
        raise BackendError(f"{name} must be <= {maximum}")
    return result


# Output evidence is written after the timed call (the TRTMC worker also stops timing before it
# writes its artifacts); input files are decoded before it (TRTMC excludes asset loading by default).
_PENDING = "_pending_array"
_FILES = "_pending_files"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg")
_DECODED: dict[tuple[str, str], Any] = {}


def tensor_observation(value: Any, artifact_base: Path, inline: bool = False) -> dict[str, Any]:
    """Summarize a tensor output (copied to host memory, as the Task returns it); ``write_artifacts``
    keeps the full value as ``<artifact_base>.npy`` with its sha256 once the timed call returned.
    ``inline`` also returns the values themselves (row-major), as TRTMC does for small outputs such as
    forecasts."""
    if isinstance(value, torch.Tensor):
        array = value.detach().float().cpu().numpy()
    else:
        array = np.asarray(value)
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            **({"values": array.reshape(-1).astype(float).tolist()} if inline else {}),
            "artifact": str(artifact_base.with_suffix(".npy")), _PENDING: array}


def deferred_files(observation: Mapping[str, Any], files: Mapping[Path, Any]) -> dict[str, Any]:
    """``observation`` with output ``files`` (path -> array) that ``write_artifacts`` writes once the timed
    call returned, as raw little-endian values in the array's dtype (``tofile``)."""
    return {**observation, _FILES: dict(files)}


def deferred_values(observation: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """Encode host arrays as flat JSON values after the timed Task call, like the C++ worker."""
    return {**observation, "_pending_values": dict(values)}


def write_artifacts(observation: Any) -> Any:
    """Write the pending output arrays and files of an observation (any nesting); arrays get their sha256."""
    if isinstance(observation, list):
        return [write_artifacts(item) for item in observation]
    if not isinstance(observation, dict):
        return observation
    result = {key: write_artifacts(value) for key, value in observation.items()
              if key not in (_PENDING, _FILES, "_pending_values")}
    for name, array in (observation.get("_pending_values") or {}).items():
        result[name] = np.asarray(array).reshape(-1).tolist()
    for path, array in (observation.get(_FILES) or {}).items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.asarray(array).tofile(path)
    if _PENDING in observation:
        array, artifact = observation[_PENDING], Path(observation["artifact"])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        np.save(artifact, array)
        result["sha256"] = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
    return result


def _read_image(path: str):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def _read_audio(path: str) -> tuple[np.ndarray, int]:
    import soundfile

    return soundfile.read(path, dtype="float32", always_2d=False)


def _iter_request_paths(node: Any) -> Any:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if isinstance(key, str) and (key.endswith("_path") or key.endswith("_paths")):
                for path in value if isinstance(value, list) else [value]:
                    if isinstance(path, str):
                        yield path
            else:
                yield from _iter_request_paths(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_request_paths(item)


def preload_inputs(request: Mapping[str, Any]) -> None:
    """Read and decode the request's image and audio files, and read its other input files, ahead of the
    timed call."""
    _DECODED.clear()
    for path in _iter_request_paths(request):
        if not Path(path).is_file():
            continue
        suffix = Path(path).suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            _DECODED[("image", path)] = _read_image(path)
        elif suffix in AUDIO_SUFFIXES:
            _DECODED[("audio", path)] = _read_audio(path)
        else:
            _DECODED[("bytes", path)] = Path(path).read_bytes()


def release_inputs() -> None:
    """After a request (outside its timer): drop its decoded input files and release cached device memory."""
    _DECODED.clear()
    release_cached_device_memory()


def release_cached_device_memory() -> None:
    """On a GPU that shares its memory with the CPU (DGX Spark, Jetson Thor), give the system back what PyTorch's
    caching allocator keeps unused once that exceeds a quarter of the memory. The cache keeps every block it ever
    reserved: after hundreds of requests of different sizes, Cosmos3-Edge FP32 held 79.5 GiB reserved on DGX Spark,
    and its largest OCRBench image (50.8 GiB in a fresh process) then took the reservation to 111 GiB and the
    system out of memory. Smaller caches are kept, so requests of similar sizes reuse them as before."""
    if not torch.cuda.is_available():
        return
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not properties.is_integrated:
        return
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > properties.total_memory // 4:
        torch.cuda.empty_cache()


def load_image(path: str):
    cached = _DECODED.get(("image", path))
    return cached if cached is not None else _read_image(path)


def load_bytes(path: str) -> bytes:
    """An input file's contents (read before the timed call when the request names it)."""
    cached = _DECODED.get(("bytes", path))
    return cached if cached is not None else Path(path).read_bytes()


def load_audio(path: str, sample_rate: int) -> np.ndarray:
    cached = _DECODED.get(("audio", path))
    audio, rate = cached if cached is not None else _read_audio(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != sample_rate:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=sample_rate)
    return audio


def invocation(observation: Mapping[str, Any], model_call_ms: float, **extra: Any) -> Invocation:
    return Invocation(observation=dict(observation), model_call_ms=model_call_ms, extra=extra)


class NativeHost:
    """What this backend hands a family's native pipeline: ``Adapter(spec, host)``. The family file imports
    nothing from this package (a family must not depend on an application); it reaches the backend's
    model-agnostic mechanics through ``host``: the request's fields and its input files, decoded before the timed
    call (``required``, ``load_image``, ``load_audio``, ``load_bytes``), torch.compile of its modules in compile
    mode (``maybe_compile``), the timed model call (``timed``), output tensors and files written after it
    (``tensor_observation``, ``deferred_files``), the result (``invocation``), and the rejection of a request
    (``raise host.Error(...)``)."""

    Error = BackendError
    required = staticmethod(required)
    maybe_compile = staticmethod(maybe_compile)
    timed = staticmethod(timed)
    load_image = staticmethod(load_image)
    load_audio = staticmethod(load_audio)
    load_bytes = staticmethod(load_bytes)
    tensor_observation = staticmethod(tensor_observation)
    deferred_files = staticmethod(deferred_files)
    deferred_values = staticmethod(deferred_values)
    invocation = staticmethod(invocation)

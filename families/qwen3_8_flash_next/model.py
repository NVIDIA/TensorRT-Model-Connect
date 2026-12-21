# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepared Flash-Next: FP16 activations, original NVFP4 experts and FP8 lexical rows."""

import json
import os
import re
import stat
from pathlib import Path

from .support import TASKS, is_flash_next


def _notice_bytes(folder: Path, name: str) -> bytes | None:
    # HF snapshots use relative links to immutable objects in this repo's blobs
    # directory. Never package the contents of an arbitrary external link.
    folder = folder.resolve(strict=True)
    path = folder / name
    if path.is_symlink():
        path = path.resolve(strict=True)
        if not path.is_relative_to(folder):
            cache_blobs = folder.parent.parent / "blobs"
            if not (
                folder.parent.name == "snapshots"
                and folder.parent.parent.name.startswith("models--")
                and re.fullmatch(r"[a-f0-9]{40}", folder.name)
                and path.parent == cache_blobs
                and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", path.name)
            ):
                raise ValueError(f"Checkpoint notice points outside its model directory: {name}")
    elif not path.exists():
        return None
    expected = path.lstat()
    if not stat.S_ISREG(expected.st_mode):
        raise ValueError(f"Checkpoint notice must be a regular file: {name}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as source:
        if not os.path.samestat(expected, os.fstat(source.fileno())):
            raise ValueError(f"Checkpoint notice must be a regular file: {name}")
        return source.read()


def build(request, writer):
    if getattr(request, "max_prefill_tokens", None) is not None:
        raise NotImplementedError("qwen3_8_flash_next does not support max_prefill_tokens")
    if (
        request.family != "qwen3_8_flash_next"
        or request.task not in TASKS
        or request.backend != "trt"
    ):
        raise ValueError("Unsupported Flash-Next family, task, or backend")
    if request.precision != "fp16" or getattr(request, "quantization", None) not in (None, "none"):
        raise ValueError(
            "Flash-Next preserves prepared NVFP4 expert weights and FP16 runtime activations"
        )
    if (
        any(
            getattr(request, k, 1) != 1
            for k in ("max_batch_size", "tensor_parallel_size", "context_parallel_size")
        )
        or getattr(request, "dynamic_kv_cache", False)
        or getattr(request, "fp32_layers", ())
        or any(
            getattr(request, k, None) is not None
            for k in (
                "graph_transform",
                "image_height",
                "image_width",
                "video_num_frames",
                "draft",
            )
        )
    ):
        raise ValueError(
            "Flash-Next supports only the single-device prepared target and its documented predictors"
        )
    cfg = json.loads((request.model_dir / "config.json").read_text())
    if not is_flash_next(cfg):
        raise ValueError("Expected the documented Flash-Next NVFP4 VLM target")
    capacity = 8192 if request.max_sequence_length is None else request.max_sequence_length
    if (
        type(capacity) is not int
        or not 4 <= capacity <= cfg["text_config"]["max_position_embeddings"]
        or capacity % 4
    ):
        raise ValueError("Flash-Next KV capacity must be at least four and divisible by four")
    input_limit = min(4096, capacity - 1)
    length = getattr(request, "mtp_seq_len", None)
    if length is not None and (type(length) is not int or not 2 <= length <= min(16, input_limit)):
        raise ValueError(
            "Flash-Next MTP width must fit the native chunk and include at least one proposal"
        )
    if length is not None:
        predictor = cfg["text_config"].get("mtp")
        if not isinstance(predictor, dict) or predictor.get("num_hidden_layers") != 1:
            raise ValueError("Expected the released Flash-Next embedded MTP predictor")
    variant, draft = (
        getattr(request, "execution_variant", None),
        getattr(request, "draft_dir", None),
    )
    if variant is not None or draft is not None:
        if variant != "dflash" or draft is None or length is not None or input_limit < 8:
            raise ValueError("Invalid Flash-Next external draft options")
        from .draft_config import DFlash2Config

        DFlash2Config.from_dict(json.loads((draft / "config.json").read_text()), cfg["text_config"])
        if not (draft / "model.safetensors").is_file():
            raise ValueError("Missing Flash-Next DFlash2 companion weights")
    writer.set_header(family="qwen3_8_flash_next", task=request.task, backend=request.backend)
    writer.add_bytes("notices/flash_next.txt", Path(__file__).with_name("NOTICE").read_bytes())
    for role, root in (("checkpoint", request.model_dir), ("draft", draft)):
        if root is None:
            continue
        for name in ("LICENSE", "NOTICE", "README.md"):
            contents = _notice_bytes(root, name)
            if contents is not None:
                writer.add_bytes(f"notices/{role}/{name}", contents)
    from .edge_llm.dispatch import build as dispatch

    def native(req, out):
        from .native_builder import write_native

        write_native(req, out, cfg, input_limit, capacity)

    dispatch(request, writer, input_limit, capacity, native)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned complete-network offload. Native BF16 is unchanged."""

import logging
from pathlib import Path
import subprocess
import tempfile

from tensorrt_model_connect.build import detect_local_platform

from . import builder, onnx


def try_build(request, writer, config, input_limit, capacity, *, verify_policy=(1, 8)):
    """Return false on preparation failure; never retry a partially written bundle."""
    logfile = request.output_path.with_suffix(request.output_path.suffix + ".edge.log")
    with tempfile.TemporaryDirectory(prefix="qwen4-", dir=request.output_path.parent) as work:
        try:
            target = detect_local_platform()
            route = getattr(request, "edge_builder", "checkpoint")
            draft = getattr(request, "draft_dir", None)
            reserve = max(8, verify_policy[1]) if draft is not None else (request.mtp_seq_len or 1)
            if capacity - reserve < 2:
                raise ValueError("Qwen4 Edge capacity cannot hold a prompt, an output token and decoder headroom")
            if route == "onnx" and draft is not None and not config.mixed_nvfp4:
                raise ValueError(
                    "Edge 0.12.1 does not implement FP16 Qwen4 DFlash2 ONNX lexical embeddings"
                )
            sdk = builder.sdk(
                target,
                getattr(request, "edge_builder_python", None),
                route=route,
                visual=request.task != "text_continuation",
            )
            prepare = onnx.prepare if route == "onnx" else builder.prepare
            with logfile.open("a", encoding="utf-8") as log:
                assets = prepare(
                    Path(request.model_dir),
                    Path(work),
                    sdk,
                    request.task,
                    input_limit,
                    capacity,
                    config.eos_token_ids,
                    log,
                    mtp_length=request.mtp_seq_len,
                    draft=draft,
                    verify_policy=verify_policy,
                    **(
                        {"mixed": config.mixed_nvfp4, "sm": target["sm"]} if route == "onnx" else {}
                    ),
                )
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            logging.getLogger(__name__).warning(
                "Qwen4-MoE Edge preparation failed: %s. See %s. Falling back to native TensorRT.",
                exc,
                logfile,
            )
            return False
        builder.publish(
            writer,
            assets,
            request.task,
            target,
            sdk,
            input_limit,
            capacity,
            config.text.vocab_size,
            "nvfp4" if config.mixed_nvfp4 else "fp16",
            mtp_length=request.mtp_seq_len,
            draft=draft,
            verify_policy=verify_policy,
            route=route,
        )
        return True

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers DiTPipeline adapter using safe verified zip loading and replayed initial latents."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Mapping
from unittest.mock import patch
import zipfile

import numpy as np

from families.dit.checkpoint import (
    MAX_CHECKPOINT_BYTES,
    _inspect_zip_header_only,
    _load_json,
    _stream_storage_slices,
    _validate_zip_eocd_bounds,
    validate_snapshot,
)

LATENT_SHAPE = (1, 4, 32, 32)
_STATE_LOCK = threading.Lock()


def _canonical_key(key: str, *, remap_vae_attn: bool) -> tuple[str, bool]:
    if remap_vae_attn and ".attentions.0." in key:
        for old, new in (
            (".query.", ".to_q."),
            (".key.", ".to_k."),
            (".value.", ".to_v."),
            (".proj_attn.", ".to_out.0."),
        ):
            if old in key:
                return key.replace(old, new), True
    return key, False


def _read_verified_state_dict(
    src_dir: Path,
    rel_path: str,
    expected_shapes: Mapping[str, tuple[int, ...]],
    *,
    remap_vae_attn: bool = False,
) -> dict:
    """Validate canonical keys, shapes, and alias uniqueness from ZIP metadata before reading payloads."""
    import torch

    bin_path = src_dir / rel_path
    tensors: dict[str, torch.Tensor] = {}
    with bin_path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        if not (0 < stat.st_size <= MAX_CHECKPOINT_BYTES):
            raise RuntimeError(f"DiT checkpoint size out of bounds: {bin_path}")
        _validate_zip_eocd_bounds(handle, stat.st_size, bin_path.name)
        with zipfile.ZipFile(handle, mode="r") as archive:
            raw_header, storage_filenames, _ = _inspect_zip_header_only(archive, bin_path.name)
            canonical_entries: dict[str, tuple[tuple[int, ...], object, str, int, int, bool]] = {}
            for raw_key, (shape, dtype, sk, boff, blen) in raw_header.items():
                key, squeeze_1x1 = _canonical_key(raw_key, remap_vae_attn=remap_vae_attn)
                if key in canonical_entries:
                    raise RuntimeError(f"duplicate canonical DiT weight key: {key}")
                if key not in expected_shapes:
                    raise RuntimeError(f"unexpected DiT weight key in {rel_path}: {raw_key}")
                out_shape = shape[:-2] if (squeeze_1x1 and len(shape) == 4 and shape[2:] == (1, 1)) else shape
                if tuple(out_shape) != tuple(expected_shapes[key]):
                    raise RuntimeError(
                        f"DiT weight shape mismatch for {key}: {tuple(out_shape)} != {tuple(expected_shapes[key])}"
                    )
                canonical_entries[key] = (shape, dtype, sk, boff, blen, squeeze_1x1)

            missing = set(expected_shapes) - set(canonical_entries)
            if missing:
                raise RuntimeError(f"missing DiT weights in {rel_path}: {sorted(missing)[:5]}")

            grouped: dict[str, list[tuple[int, int, str, tuple[int, ...], object]]] = {}
            squeeze_keys: set[str] = set()
            for key, (shape, dtype, sk, boff, blen, squeeze_1x1) in canonical_entries.items():
                if squeeze_1x1:
                    squeeze_keys.add(key)
                if blen == 0:
                    tensors[key] = torch.zeros(expected_shapes[key], dtype=torch.float32)
                else:
                    grouped.setdefault(sk, []).append((boff, blen, key, shape, dtype))
            for sk, reqs in grouped.items():
                for key, shape, dtype, raw in _stream_storage_slices(archive, storage_filenames[sk], reqs):
                    tensor = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape).to(torch.float32)
                    if not torch.isfinite(tensor).all():
                        raise RuntimeError(f"non-finite DiT weight tensor: {key}")
                    if key in squeeze_keys and tensor.ndim == 4 and tensor.shape[2:] == (1, 1):
                        tensor = tensor.squeeze(-1).squeeze(-1)
                    tensors[key] = tensor
    return tensors


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, DiTPipeline, DiTTransformer2DModel
        from huggingface_hub import constants, snapshot_download

        self.spec, self.host, self.torch = spec, host, torch
        checkpoint_dir = Path(snapshot_download(
            spec.model, revision=spec.revision, local_files_only=constants.HF_HUB_OFFLINE,
        ))
        validate_snapshot(checkpoint_dir)
        model_index = _load_json(checkpoint_dir / "model_index.json")
        t_cfg = _load_json(checkpoint_dir / "transformer" / "config.json")
        v_cfg = _load_json(checkpoint_dir / "vae" / "config.json")
        s_cfg = _load_json(checkpoint_dir / "scheduler" / "scheduler_config.json")

        transformer = DiTTransformer2DModel.from_config(t_cfg)
        t_expected = {k: tuple(v.shape) for k, v in transformer.state_dict().items()}
        transformer.load_state_dict(
            _read_verified_state_dict(checkpoint_dir, "transformer/diffusion_pytorch_model.bin", t_expected),
            strict=True,
        )
        transformer.eval()

        vae = AutoencoderKL.from_config(v_cfg)
        v_expected = {k: tuple(v.shape) for k, v in vae.state_dict().items()}
        vae.load_state_dict(
            _read_verified_state_dict(
                checkpoint_dir, "vae/diffusion_pytorch_model.bin", v_expected, remap_vae_attn=True,
            ),
            strict=True,
        )
        vae.eval()

        scheduler = DDIMScheduler.from_config(s_cfg)
        id2label = {int(k): str(v) for k, v in model_index["id2label"].items()}
        pipe = DiTPipeline(transformer=transformer, vae=vae, scheduler=scheduler, id2label=id2label)
        pipe.to(device=spec.device, dtype=spec.dtype)
        pipe.set_progress_bar_config(disable=True)
        host.maybe_compile(pipe.transformer, spec)
        self.pipe = pipe

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        height = int(self.host.required(request, "height"))
        width = int(self.host.required(request, "width"))
        if (height, width) != (256, 256):
            raise self.host.Error("DiT-XL-2-256 supports only 256x256 images")
        steps = int(self.host.required(request, "num_steps"))
        guidance = float(self.host.required(request, "guidance_scale"))
        if request.get("class_id") is not None:
            class_ids = [int(request["class_id"])]
        else:
            prompt = str(self.host.required(request, "prompt"))
            class_ids = [int(prompt)] if prompt.isdigit() else self.pipe.get_label_ids([prompt])
        latents_path = str(self.host.required(request, "initial_latents_path"))
        raw = np.frombuffer(self.host.load_bytes(latents_path), dtype="<f4").copy()
        if raw.size != int(np.prod(LATENT_SHAPE)):
            raise self.host.Error(f"DiT latents hold {raw.size} floats; expected {LATENT_SHAPE}")
        noise_cpu = torch.from_numpy(raw.reshape(LATENT_SHAPE))

        def run():
            def fixed_randn(shape, generator=None, device=None, dtype=None, layout=None):
                if tuple(shape) != LATENT_SHAPE:
                    raise RuntimeError(f"unexpected DiT latent shape: {tuple(shape)}")
                return noise_cpu.to(device=device, dtype=dtype)

            with _STATE_LOCK:
                prev_matmul = torch.backends.cuda.matmul.allow_tf32
                prev_cudnn = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    with patch("diffusers.pipelines.dit.pipeline_dit.randn_tensor", fixed_randn):
                        images = self.pipe(
                            class_labels=class_ids,
                            guidance_scale=guidance,
                            num_inference_steps=steps,
                            output_type="np",
                        ).images
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_matmul
                    torch.backends.cudnn.allow_tf32 = prev_cudnn
            pixels = np.asarray(images[0], dtype=np.float32)
            if not np.isfinite(pixels).all():
                raise RuntimeError("DiT native pipeline returned non-finite pixels")
            return np.clip(pixels, 0.0, 1.0)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)

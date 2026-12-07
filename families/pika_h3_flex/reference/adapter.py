# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pika-H3-Flex's Diffusers ModularPipeline reference for ``generate_image``
(``text_to_audio_video``), matching families/pika_h3_flex/tests/reference.py."""

import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import ModularPipeline
        from diffusers.hooks.group_offloading import apply_group_offloading
        from huggingface_hub import snapshot_download

        self.spec, self.host, self.torch = spec, host, torch
        directory = Path(spec.model) if Path(spec.model).is_dir() else Path(
            snapshot_download(repo_id=spec.model, revision=spec.revision)
        )
        self._offload = tempfile.TemporaryDirectory(prefix="pika-h3-offload-")
        offload_dir = Path(self._offload.name)
        pipeline = ModularPipeline.from_pretrained(str(directory), workflow="t2va", local_files_only=True)
        options = {"pretrained_model_name_or_path": str(directory), "local_files_only": True}
        for name in ("transformer", "text_encoder", "vae", "audio_vae"):
            dtype = torch.float32 if name in {"vae", "audio_vae"} else spec.dtype
            pipeline.load_components(names=name, dtype=dtype, **options)
            component = getattr(pipeline, name)
            if name == "transformer":
                pipeline.load_lora_weights(str(directory), weight_name="fl2va/adapter.safetensors", local_files_only=True)
            if name == "text_encoder":
                component.set_attn_implementation("eager")
            if name == "audio_vae":
                component.to(spec.device)
            else:
                apply_group_offloading(
                    component,
                    onload_device=torch.device(spec.device),
                    offload_device=torch.device("cpu"),
                    offload_type="leaf_level",
                    use_stream=False,
                    offload_to_disk_path=str(offload_dir / name),
                )
        pipeline.load_components(
            dtype={"vae": torch.float32, "audio_vae": torch.float32, "default": spec.dtype},
            **options,
        )
        self.pipeline = pipeline
        self.height = int(spec.options.get("height") or 480)
        self.width = int(spec.options.get("width") or 832)
        self.num_frames = int(spec.options.get("num_frames") or 120)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        height = int(request.get("height") or self.height)
        width = int(request.get("width") or self.width)
        num_frames = int(request.get("num_frames") or self.num_frames)
        seed = max(int(request.get("seed", 0)), 0)
        with self.torch.no_grad():
            result, model_ms = self.host.timed(lambda: self.pipeline(
                prompt=prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                generator=self.torch.Generator("cpu").manual_seed(seed),
                output_type="np",
                output=["videos", "audio", "sampling_rate"],
            ))
        frames = np.asarray(result["videos"][0], dtype=np.float32)
        audio = result["audio"][0].detach().float().cpu().numpy().T
        sample_rate = int(result.get("sampling_rate") or 32000)
        return self.host.invocation({
            **self.host.tensor_observation(frames, artifact_base),
            "media_type": "video",
            "num_frames": int(frames.shape[0]),
            "height": int(frames.shape[1]),
            "width": int(frames.shape[2]),
            "audio_sample_rate": sample_rate,
            "audio_channels": int(audio.shape[1]) if audio.ndim > 1 else 1,
            "audio_seconds": float(audio.shape[0]) / sample_rate if sample_rate > 0 else 0.0,
        }, model_ms)

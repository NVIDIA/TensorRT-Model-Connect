# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac GR00T N1.7 LIBERO-10 native pipeline for ``control_chunk``: the pinned upstream
NVIDIA/Isaac-GR00T ``Gr00tN1d7`` model and ``Gr00tN1d7Processor`` with explicit flow noise."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

ACTION_HORIZON = 40
MAX_ACTION_DIM = 132
CHUNK_STEPS = 16
CAMERAS = ("image", "wrist_image")
ACTION_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
EMBODIMENT_TAG = "libero_sim"

REF_ROOT = Path(sys.prefix) / "trtmc-reference"
ISAAC_CODE_DIR = REF_ROOT / "isaac-groot"
QWEN_DIR = REF_ROOT / "qwen3-vl-2b-instruct"


@contextlib.contextmanager
def _served_noise(noise: Any):
    import torch

    real = torch.randn
    calls = []

    def randn(*args, **kwargs):
        size = kwargs.get("size", args[0] if args else None)
        if size is not None and tuple(size) == tuple(noise.shape):
            calls.append(size)
            return noise.to(device=kwargs.get("device"), dtype=kwargs.get("dtype") or noise.dtype)
        return real(*args, **kwargs)

    torch.randn = randn
    try:
        yield calls
    finally:
        torch.randn = real


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import os
        import torch

        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        if str(ISAAC_CODE_DIR) not in sys.path:
            sys.path.insert(0, str(ISAAC_CODE_DIR))
        if not ISAAC_CODE_DIR.is_dir() or not QWEN_DIR.exists():
            raise host.Error("Isaac GR00T reference assets missing; run prepare_isaac.py")

        import gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 as gp
        import gr00t.model.modules.qwen3_backbone as qb
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.types import MessageType, VLAStepData
        from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7, Gr00tN1d7Config
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

        self.spec, self.host, self.torch = spec, host, torch
        self._EmbodimentTag = EmbodimentTag
        self._MessageType = MessageType
        self._VLAStepData = VLAStepData
        torch.set_grad_enabled(False)
        if spec.precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")

        qwen_local = str(QWEN_DIR.resolve())
        orig_build_processor = gp.build_processor
        gp.build_processor = lambda _name, _kw: orig_build_processor(qwen_local, {"local_files_only": True})
        # Redirect Qwen3-VL backbone loading to the staged directory so Hub cache cleanup cannot break reuse.
        orig_qwen_cls = qb.Qwen3VLForConditionalGeneration

        class _LocalQwen3VL:
            @staticmethod
            def from_pretrained(_name, **load_kwargs):
                load_kwargs.pop("revision", None)
                load_kwargs["local_files_only"] = True
                return orig_qwen_cls.from_pretrained(qwen_local, **load_kwargs)

        qb.Qwen3VLForConditionalGeneration = _LocalQwen3VL

        ckpt = Path(spec.model)
        cfg = Gr00tN1d7Config.from_pretrained(str(ckpt))
        cfg.use_flash_attention = False
        cfg.load_bf16 = spec.precision == "bf16"
        cfg.model_name = "Qwen/Qwen3-VL-2B-Instruct"
        cfg.transformers_loading_kwargs = {"local_files_only": True}

        try:
            self.model = Gr00tN1d7.from_pretrained(
                str(ckpt), config=cfg, dtype=spec.dtype, local_files_only=True,
            ).to(spec.device).eval()
        finally:
            qb.Qwen3VLForConditionalGeneration = orig_qwen_cls
            gp.build_processor = orig_build_processor

        proc_cfg = json.loads((ckpt / "processor_config.json").read_text(encoding="utf-8"))
        kwargs = dict(proc_cfg["processor_kwargs"])
        kwargs["model_name"] = qwen_local
        kwargs["transformers_loading_kwargs"] = {"local_files_only": True}
        kwargs["statistics"] = json.loads((ckpt / "statistics.json").read_text(encoding="utf-8"))
        self.processor = Gr00tN1d7Processor(**kwargs)
        self.processor.eval()
        self.tag = EmbodimentTag(EMBODIMENT_TAG)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        cameras = {camera["name"]: camera["image_path"] for camera in self.host.required(request, "images")}
        if set(cameras) != set(CAMERAS):
            raise self.host.Error(f"Isaac GR00T LIBERO-10 requires cameras {CAMERAS}")
        noise = np.asarray(self.host.required(request, "noise"), dtype=np.float32)
        if noise.size != ACTION_HORIZON * MAX_ACTION_DIM:
            raise self.host.Error("Isaac GR00T noise must hold action_horizon x max_action_dim values")
        state = np.asarray(self.host.required(request, "state"), dtype=np.float32)
        if state.size != 8:
            raise self.host.Error("Isaac GR00T LIBERO-10 state must have 8 values")
        task = str(request.get("prompt", ""))

        img = np.asarray(self.host.load_image(cameras["image"]).convert("RGB"), dtype=np.uint8)
        wrist = np.asarray(self.host.load_image(cameras["wrist_image"]).convert("RGB"), dtype=np.uint8)
        served = torch.from_numpy(noise.reshape(1, ACTION_HORIZON, MAX_ACTION_DIM))

        def run():
            step_data = self._VLAStepData(
                images={"image": [img], "wrist_image": [wrist]},
                states={
                    "x": state[0:1][None, :],
                    "y": state[1:2][None, :],
                    "z": state[2:3][None, :],
                    "roll": state[3:4][None, :],
                    "pitch": state[4:5][None, :],
                    "yaw": state[5:6][None, :],
                    "gripper": state[6:8][None, :],
                },
                actions={},
                text=task,
                embodiment=self.tag,
            )
            msg = self.processor([{"type": self._MessageType.EPISODE_STEP.value, "content": step_data}])
            collated = self.processor.collator([msg])
            inputs = {
                k: v.to(self.spec.device) if isinstance(v, torch.Tensor) else v
                for k, v in collated["inputs"].items()
            }
            with _served_noise(served) as calls:
                out = self.model.get_action(inputs)
            if len(calls) != 1:
                raise self.host.Error(f"the action head drew its noise {len(calls)} times, not once")
            decoded = self.processor.decode_action(out["action_pred"].float().cpu().numpy(), self.tag)
            return np.concatenate([decoded[k][0, :CHUNK_STEPS] for k in ACTION_KEYS], axis=-1)

        actions, model_ms = self.host.timed(run)
        return self.host.invocation({
            "action_steps": int(actions.shape[0]),
            "action_dim": int(actions.shape[1]),
            "action_values": int(actions.size),
            "actions": actions.reshape(-1).tolist(),
            "axes": ["step", "action_component"],
        }, model_ms)

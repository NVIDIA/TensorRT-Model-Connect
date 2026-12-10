# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenPI pi0.5 native pipeline for ``control_chunk``: LeRobot's PI05Policy driven with the
pinned OpenPI quantile statistics, Pillow resize_with_pad, prompt format, and action horizon."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
from PIL import Image

from families.lerobot_pi05.openpi import POLICIES

TOKENIZER = Path(sys.prefix) / "trtmc-reference" / "paligemma-tokenizer"
STATS_ROOT = Path(sys.prefix) / "trtmc-reference" / "openpi-stats"
DTYPES = {"fp32": "float32", "bf16": "bfloat16"}
SUPPORTED_POLICIES = ("pi05_libero", "pi05_droid")
MAX_ACTION_DIM = 32


def _resize_with_pad(image: Image.Image, target_w: int = 224, target_h: int = 224) -> Image.Image:
    cur_w, cur_h = image.size
    ratio = max(cur_w / target_w, cur_h / target_h)
    resized_w, resized_h = int(cur_w / ratio), int(cur_h / ratio)
    resized = image.resize((resized_w, resized_h), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
    canvas.paste(resized, ((target_w - resized_w) // 2, (target_h - resized_h) // 2))
    return canvas


def _norm_quantiles(values: np.ndarray, stats: Mapping[str, Any], dim: int) -> np.ndarray:
    lo = np.asarray(stats["q01"][:dim], dtype=np.float32)
    hi = np.asarray(stats["q99"][:dim], dtype=np.float32)
    return (values - lo) / (hi - lo + np.float32(1e-6)) * 2.0 - 1.0


def _unnorm_quantiles(values: np.ndarray, stats: Mapping[str, Any], dim: int) -> np.ndarray:
    lo = np.asarray(stats["q01"][:dim], dtype=np.float32)
    hi = np.asarray(stats["q99"][:dim], dtype=np.float32)
    return (values + 1.0) / 2.0 * (hi - lo + np.float32(1e-6)) + lo


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from huggingface_hub import constants, snapshot_download
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from transformers import AutoTokenizer

        if spec.precision not in DTYPES:
            raise host.Error("the OpenPI pi0.5 reference runs at fp32 or bf16")
        policy_name = str(spec.options.get("openpi_policy") or "")
        if policy_name not in SUPPORTED_POLICIES:
            raise host.Error(
                f"unsupported openpi_policy {policy_name!r}; supported policies are {SUPPORTED_POLICIES}"
            )
        self.spec, self.host, self.torch = spec, host, torch
        self.policy_name = policy_name
        self.policy_spec = POLICIES[policy_name]
        torch.set_grad_enabled(False)
        if spec.precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")

        stats_path = STATS_ROOT / policy_name / "norm_stats.json"
        if not stats_path.is_file():
            raise host.Error(f"staged OpenPI norm_stats missing: {stats_path}")
        self.stats = json.loads(stats_path.read_text(encoding="utf-8"))["norm_stats"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER))

        model = Path(snapshot_download(
            spec.model, revision=spec.revision, local_files_only=constants.HF_HUB_OFFLINE,
        ))
        config = PI05Config.from_pretrained(str(model))
        config.dtype = DTYPES[spec.precision]
        config.device = spec.device
        config.compile_model = False
        config.chunk_size = self.policy_spec.horizon
        config.n_action_steps = self.policy_spec.horizon
        config.empty_cameras = 0
        config.input_features = {k: v for k, v in config.input_features.items() if "empty_camera" not in k}
        self.policy = PI05Policy.from_pretrained(str(model), config=config).to(spec.device).eval()
        self.image_keys = list(self.policy.config.image_features.keys())
        self.max_length = int(config.tokenizer_max_length)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        horizon = self.policy_spec.horizon
        action_dim = self.policy_spec.action_dim
        cameras = {camera["name"]: camera["image_path"] for camera in self.host.required(request, "images")}
        expected = self.policy_spec.cameras
        if set(cameras) != set(expected):
            raise self.host.Error(f"openpi {self.policy_name} requires cameras {expected}")
        noise = np.asarray(self.host.required(request, "noise"), dtype=np.float32)
        if noise.size != horizon * MAX_ACTION_DIM:
            raise self.host.Error(f"openpi {self.policy_name} noise must hold {horizon} x {MAX_ACTION_DIM} values")
        state = np.asarray(self.host.required(request, "state"), dtype=np.float32)
        if state.size != self.policy_spec.state_dim:
            raise self.host.Error(f"openpi {self.policy_name} state must have {self.policy_spec.state_dim} values")
        task = str(request.get("prompt", ""))
        if not task:
            raise self.host.Error("openpi pi0.5 requires a non-empty instruction")

        loaded = [self.host.load_image(cameras[name]).convert("RGB") for name in expected]

        def run():
            served = torch.from_numpy(noise.reshape(1, horizon, MAX_ACTION_DIM)).to(self.spec.device)
            batch = {}
            for key, img in zip(self.image_keys, loaded):
                pixels = np.asarray(_resize_with_pad(img), dtype=np.float32) / 255.0
                batch[key] = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.spec.device)
            cleaned = task.strip().replace("_", " ").replace("\n", " ")
            if self.policy_name == "pi05_libero":
                ids = (self.tokenizer.encode(cleaned, add_special_tokens=True)
                       + self.tokenizer.encode("\n", add_special_tokens=False))
            else:
                norm_s = _norm_quantiles(state, self.stats["state"], self.policy_spec.state_dim)
                bins = np.digitize(norm_s, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
                prompt = f"Task: {cleaned}, State: {' '.join(map(str, bins))};\nAction: "
                ids = self.tokenizer.encode(prompt, add_special_tokens=True)
            ids = ids[: self.max_length]
            mask = [True] * len(ids) + [False] * (self.max_length - len(ids))
            ids = ids + [self.tokenizer.pad_token_id] * (self.max_length - len(ids))
            batch["observation.language.tokens"] = torch.tensor([ids], dtype=torch.long, device=self.spec.device)
            batch["observation.language.attention_mask"] = torch.tensor(
                [mask], dtype=torch.bool, device=self.spec.device,
            )
            chunk = self.policy.predict_action_chunk(batch, noise=served)[0].float().cpu().numpy()
            return _unnorm_quantiles(chunk[:horizon, :action_dim], self.stats["actions"], action_dim)

        actions, model_ms = self.host.timed(run)
        return self.host.invocation({
            "action_steps": int(actions.shape[0]),
            "action_dim": int(actions.shape[1]),
            "action_values": int(actions.size),
            "actions": actions.reshape(-1).tolist(),
            "axes": ["step", "action_component"],
        }, model_ms)

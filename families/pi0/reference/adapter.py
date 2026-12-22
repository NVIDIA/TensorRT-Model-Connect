# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pi0 LeRobot FP32 reference for ``control_chunk`` (``images_state_text_to_action_chunk``)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

TOKENIZER_PATH = Path(sys.prefix) / "trtmc-reference" / "pi0-paligemma-tokenizer" / "tokenizer.model"
CHUNK_SIZE = 50
MAX_ACTION_DIM = 32
STATE_DIM = 6
ACTION_DIM = 6


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import sentencepiece
        import torch
        from huggingface_hub import snapshot_download
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.policies.pi0.configuration_pi0 import PI0Config
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy
        from safetensors.torch import load_file

        self.spec, self.host, self.torch = spec, host, torch
        model_dir = Path(spec.model) if Path(spec.model).is_dir() else Path(
            snapshot_download(spec.model, revision=spec.revision)
        )
        features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
            "observation.images.camera0": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "observation.images.camera1": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        }
        config = PI0Config(
            dtype="float32",
            device=spec.device,
            input_features=features,
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        )
        policy = PI0Policy(config).eval()
        weights = load_file(str(model_dir / "model.safetensors"))
        policy.load_state_dict(policy._fix_pytorch_state_dict_keys(weights, config), strict=True)
        self.policy = policy.to(spec.device).eval()
        tok_file = model_dir / "tokenizer.model"
        if not tok_file.is_file():
            tok_file = TOKENIZER_PATH
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tok_file))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        from torch.nn import functional as F

        noise_arr = np.asarray(self.host.required(request, "noise"), dtype=np.float32)
        if noise_arr.size != CHUNK_SIZE * MAX_ACTION_DIM:
            raise self.host.Error(f"pi0 noise must hold {CHUNK_SIZE * MAX_ACTION_DIM} floats")
        task = str(request.get("prompt", ""))
        prompt = task if task.endswith("\n") else task + "\n"
        ids = self.tokenizer.encode(prompt, add_bos=True)[:48]
        tokens = torch.tensor([ids + [0] * (48 - len(ids))], device=self.spec.device)
        token_mask = (torch.arange(48, device=self.spec.device)[None] < len(ids))

        images = []
        for camera in self.host.required(request, "images"):
            pixels = np.array(self.host.load_image(camera["image_path"]).convert("RGB"), copy=True)
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float().to(self.spec.device) / 255.0
            h, w = tensor.shape[-2:]
            ratio = max(h, w) / 224.0
            resized_shape = (int(h / ratio), int(w / ratio))
            resized = F.interpolate(tensor, size=resized_shape, mode="bilinear", align_corners=False)
            pad = (224 - resized_shape[1], 0, 224 - resized_shape[0], 0)
            images.append(F.pad(resized, pad) * 2.0 - 1.0)
        masks = [torch.ones(1, dtype=torch.bool, device=self.spec.device) for _ in images]
        state_vals = [float(v) for v in self.host.required(request, "state")]
        state = F.pad(torch.tensor([state_vals], dtype=torch.float32, device=self.spec.device), (0, MAX_ACTION_DIM - len(state_vals)))
        noise = torch.from_numpy(noise_arr.reshape(1, CHUNK_SIZE, MAX_ACTION_DIM)).to(self.spec.device)

        def run():
            return self.policy.model.sample_actions(images, masks, tokens, token_mask, state, noise=noise)[0, :, :ACTION_DIM].float().cpu().numpy()

        actions, model_ms = self.host.timed(run)
        return self.host.invocation(
            {
                "action_steps": int(actions.shape[0]),
                "action_dim": int(actions.shape[1]),
                "action_values": int(actions.size),
                "actions": actions.reshape(-1).tolist(),
                "axes": ["step", "action_component"],
            },
            model_ms,
        )

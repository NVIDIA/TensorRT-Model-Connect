# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V-JEPA2's Transformers reference for ``encode_video`` (``video_to_token_features``),
matching families/vjepa2/tests/reference/runner.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoVideoProcessor, VJEPA2Model

        self.spec, self.host = spec, host
        self.processor = AutoVideoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(VJEPA2Model.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        if request.get("frame_paths"):
            frames = [np.asarray(self.host.load_image(str(p)), dtype=np.uint8) for p in request["frame_paths"]]
            video = np.stack(frames, axis=0)
        else:
            image = np.asarray(self.host.load_image(str(self.host.required(request, "image_path"))), dtype=np.uint8)
            count = int(request.get("num_frames", 64))
            video = np.repeat(image[None], count, axis=0)
        inputs = self.processor(
            videos=[video],
            input_data_format="channels_last",
            do_sample_frames=False,
            return_tensors="pt",
        )
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in inputs.items()}
        hidden, model_ms = self.host.timed(
            lambda: self.model(**batch, skip_predictor=True).last_hidden_state[0].float())
        arr_out = hidden.cpu().numpy()
        return self.host.invocation(self.host.deferred_values({
            "encoded_videos": 1,
            "shape": list(arr_out.shape),
        }, {"values": arr_out}), model_ms)

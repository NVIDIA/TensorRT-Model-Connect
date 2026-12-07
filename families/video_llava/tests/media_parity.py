# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native Video-LLaVA image/video preprocessing against Transformers processors."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from families.video_llava.config import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD


def check_media(probe: Path, checkpoint: Path, sample_image: Path) -> None:
    from transformers import VideoLlavaImageProcessor, VideoLlavaVideoProcessor

    assert probe.is_file(), f"Build owning media probe: {probe}"
    img_proc = VideoLlavaImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    vid_proc = VideoLlavaVideoProcessor.from_pretrained(checkpoint, local_files_only=True)

    with Image.open(sample_image) as opened:
        real_rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    rng = np.random.default_rng(7)
    cases = [
        ("landscape_640x382", real_rgb),
        ("portrait_382x640", np.transpose(real_rgb, (1, 0, 2)).copy()),
        ("square_224x224", rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)),
        ("upscale_100x170", rng.integers(0, 256, (100, 170, 3), dtype=np.uint8)),
        ("tall_900x260", rng.integers(0, 256, (900, 260, 3), dtype=np.uint8)),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, arr in cases:
            raw = root / f"{name}.rgb"
            raw.write_bytes(arr.tobytes())
            for mode, atol in (("image", 1e-6), ("video", 1e-5)):
                spec = root / f"{name}_{mode}.json"
                out_bin = root / f"{name}_{mode}.f32"
                spec.write_text(
                    json.dumps(
                        {
                            "mode": mode,
                            "image_size": 224,
                            "image_mean": list(OPENAI_CLIP_MEAN),
                            "image_std": list(OPENAI_CLIP_STD),
                            "raw_path": str(raw),
                            "height": int(arr.shape[0]),
                            "width": int(arr.shape[1]),
                            "channels": 3,
                        }
                    ),
                    encoding="utf-8",
                )
                completed = subprocess.run(
                    [str(probe), str(spec), str(out_bin)],
                    capture_output=True,
                    encoding="utf-8",
                    timeout=60,
                    check=False,
                )
                assert completed.returncode == 0, completed.stderr
                actual = np.frombuffer(out_bin.read_bytes(), dtype=np.float32).reshape(3, 224, 224)
                if mode == "image":
                    ref = img_proc(images=Image.fromarray(arr), return_tensors="np")[
                        "pixel_values_images"
                    ][0]
                else:
                    ref = vid_proc(videos=[arr[None]], return_tensors="pt")["pixel_values_videos"][
                        0, 0
                    ].numpy()
                max_diff = float(np.max(np.abs(actual - ref)))
                assert max_diff <= atol, (name, mode, max_diff)

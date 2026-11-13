# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the unmodified original quantized pipeline in its pinned environment."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import transformers
import sdnq
from safetensors import safe_open
from diffusers import ChronoEditPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if transformers.__version__ != "4.57.1" or sdnq.__version__ != "0.3.0":
        raise RuntimeError("chrono_sdnq reference requires Transformers 4.57.1 and SDNQ 0.3.0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = ChronoEditPipeline.from_pretrained(
        args.checkpoint, local_files_only=True, torch_dtype=torch.float32
    )
    # The original encoder uses shared.weight. Verify the actual loaded table
    # rather than accepting a loader that silently initializes an extra one.
    verified = False
    for shard in (args.checkpoint / "text_encoder").glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as file:
            if "shared.weight" not in file.keys():
                continue
            expected = file.get_tensor("shared.weight")
            actual = pipeline.text_encoder.encoder.embed_tokens.weight
            if tuple(actual.shape) != tuple(expected.shape):
                raise RuntimeError("chrono_sdnq reference has the wrong embedding shape")
            for start in range(0, expected.shape[0], 1024):
                if not torch.equal(
                    actual[start : start + 1024], expected[start : start + 1024].float()
                ):
                    raise RuntimeError("chrono_sdnq reference did not load the published embedding")
            verified = True
    if not verified:
        raise RuntimeError("chrono_sdnq reference has no published shared embedding")
    pipeline.set_progress_bar_config(disable=True)
    pipeline.enable_model_cpu_offload()
    data = json.loads(args.input.read_text())
    noise = np.fromfile(args.noise, dtype=np.float32).reshape(1, 16, 2, 28, 28)
    with torch.inference_mode():
        frames = pipeline(
            image=Image.open(args.image).convert("RGB"),
            prompt=data["prompt"],
            height=224,
            width=224,
            num_frames=5,
            num_inference_steps=data["num_steps"],
            guidance_scale=data["guidance_scale"],
            max_sequence_length=512,
            latents=torch.from_numpy(noise).cuda(),
            output_type="np",
        ).frames
    frames = np.asarray(frames)
    if frames.shape != (1, 5, 224, 224, 3) or not np.isfinite(frames).all():
        raise RuntimeError("chrono_sdnq original pipeline returned invalid frames")
    frames[0, -1].astype(np.float32).tofile(str(args.output) + ".f32")
    args.output.write_text(
        json.dumps(
            {
                "shape": list(frames.shape),
                "published_embedding_verified": True,
                "transformers": transformers.__version__,
                "sdnq": sdnq.__version__,
            }
        )
    )


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the Cosmos Transfer2.5 Edge denoiser.

Runs the Diffusers ``Cosmos2_5_TransferPipeline`` (BF16 transformer and Edge ControlNet) over
fixed public clips with prompts at the default 93 frames and 704x960, 36 steps and guidance 3,
records ``max(abs(input))`` of every linear layer of the transformer and ControlNet blocks over
all denoising steps (both guidance passes), and writes ``amax / 448`` per recipe projection
into ``fp8_activation_scales.json`` with the checkpoint identity. A projection whose input is
above ``OUTLIER_RATIO`` times the median of its kind is written as ``null`` (stays BF16). Users
never run this; only a new checkpoint needs it. The Hugging Face cache must hold the model, the
Edge ControlNet and the guardrail snapshots of the family test manifests.

    python -m families.cosmos2_5.calibrate_fp8_scales CHECKPOINT_DIR
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from families.cosmos2_5.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    IDENTITY_TENSORS,
    OUTLIER_RATIO,
    SCALE_KEY,
    checkpoint_identity,
    kind,
    projections,
)

_ASSETS = (
    "https://raw.githubusercontent.com/abhinavg4/cosmos-transfer2.5/"
    "8a4a4ec87516d0ae3e7c38fa03044270984d56f7/"
)
# Public example clips (not the E2E robot clip) and a prompt for each.
CLIPS = (
    (
        "assets/car_example/car_input.mp4",
        "A car drives down a wide city avenue between glass towers on a clear summer day.",
    ),
    (
        "assets_nim/5sec_video/sample-5s.mp4",
        "The camera moves through a green park with tall trees and a bus passing behind them.",
    ),
    (
        "assets/multiview_example/input_videos/night_front_wide_120fov.mp4",
        "A car drives slowly along a quiet city street at night under orange street lights.",
    ),
    (
        "assets/multiview_example/input_videos/night_rear_left_70fov.mp4",
        "A quiet residential street at night with parked cars and warm street lights.",
    ),
    (
        "assets/multiview_example/input_videos/night_cross_left_120fov.mp4",
        "A dark car is parked under a lit sidewalk shed on a foggy city corner at night.",
    ),
    (
        "assets/robot_example/vis/robot_vis_output.mp4",
        "A robot gripper folds a light blue cloth on a beige sofa in a living room.",
    ),
)
FRAMES, HEIGHT, WIDTH = 93, 704, 960
STEPS = 36
GUIDANCE = 3.0
SEED = 1000


def scales_from_amax(amax: dict[str, float], names: list[str]) -> dict[str, float | None]:
    """``amax / 448`` per projection; outliers of their kind become ``None``."""
    missing = [name for name in names if not amax.get(name, 0) > 0]
    if missing:
        raise RuntimeError(
            f"calibration saw no input for {len(missing)} projections: {missing[:3]}"
        )
    groups: dict[str, list[float]] = {}
    for name in names:
        groups.setdefault(kind(name), []).append(amax[name])
    medians = {key: statistics.median(values) for key, values in groups.items()}
    return {
        name: None
        if amax[name] > OUTLIER_RATIO * medians[kind(name)]
        else amax[name] / FP8_E4M3_MAX
        for name in names
    }


def read_clip(path: Path, frames: int = FRAMES, height: int = HEIGHT, width: int = WIDTH):
    """The first ``frames`` RGB frames, resized like the runtime resizes request frames."""
    import cv2
    import numpy as np

    clip = cv2.VideoCapture(str(path))
    try:
        result = []
        for _ in range(frames):
            ok, frame = clip.read()
            if not ok:
                raise ValueError(f"{path} has fewer than {frames} frames")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result.append(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR_EXACT))
    finally:
        clip.release()
    return np.stack(result)


def edge_controls(frames):
    """Canny edges of RGB frames as RGB images (the runtime's Edge control)."""
    import cv2
    from PIL import Image

    return [
        Image.fromarray(cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 100, 200)).convert("RGB")
        for frame in frames
    ]


def fetch_clip(asset: str, folder: Path, clips_dir: Path | None = None) -> Path:
    """A local copy of a calibration clip: from ``clips_dir`` if given, else downloaded."""
    import time

    name = Path(asset).name
    if clips_dir is not None:
        return clips_dir / name
    path = folder / name
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(_ASSETS + asset, path)  # noqa: S310 (fixed https URL)
            return path
        except OSError:
            if attempt == 4:
                raise
            time.sleep(30 * (attempt + 1))
    return path


def _pipeline(root: Path, patch):
    import torch
    from cosmos_guardrail import cosmos_guardrail as checker_module
    from diffusers import Cosmos2_5_TransferPipeline, CosmosControlNetModel
    from huggingface_hub import snapshot_download

    from families.cosmos2_5.checkpoint import EDGE_CONTROLNET_REVISION, MODEL_ID
    from families.cosmos2_5.guard_checkpoint import (
        GUARDRAIL_REPO,
        GUARDRAIL_REVISION,
        QWEN_GUARD_REPO,
        QWEN_GUARD_REVISION,
    )

    pinned = {GUARDRAIL_REPO: GUARDRAIL_REVISION, QWEN_GUARD_REPO: QWEN_GUARD_REVISION}

    def pinned_load(loader):
        def load(repo_id, *args, **kwargs):
            if repo_id in pinned:
                kwargs.update(revision=pinned[repo_id], local_files_only=True)
            return loader(repo_id, *args, **kwargs)

        return load

    control = snapshot_download(
        repo_id=MODEL_ID, revision=EDGE_CONTROLNET_REVISION, local_files_only=True
    )
    controlnet = CosmosControlNetModel.from_pretrained(control, torch_dtype=torch.bfloat16)
    patched = [
        (checker_module, "snapshot_download"),
        (checker_module.AutoTokenizer, "from_pretrained"),
        (checker_module.AutoModelForCausalLM, "from_pretrained"),
    ]
    for owner, name in patched:
        patch.setattr(owner, name, pinned_load(getattr(owner, name)))
    pipe = Cosmos2_5_TransferPipeline.from_pretrained(
        root, controlnet=controlnet, local_files_only=True, torch_dtype=torch.bfloat16
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


@contextmanager
def _guardrail_words():
    """Serve the guardrail word lists from a private copy of the pinned snapshot (as the E2E
    test does) and keep the patches of ``_pipeline`` scoped."""
    import pytest
    from cosmos_guardrail import cosmos_guardrail as checker_module
    from huggingface_hub import snapshot_download

    from families.cosmos2_5.guard_checkpoint import GUARDRAIL_REPO, GUARDRAIL_REVISION
    from families.cosmos2_5.tests.reference_nltk import guardrail_corpus

    guardrail = Path(
        snapshot_download(
            repo_id=GUARDRAIL_REPO, revision=GUARDRAIL_REVISION, local_files_only=True
        )
    )
    corpus = guardrail / "blocklist" / "nltk_data"
    with pytest.MonkeyPatch.context() as patch, guardrail_corpus(checker_module, corpus, patch):
        yield patch


def calibrate(
    root: Path, clips=CLIPS, steps: int = STEPS, clips_dir: Path | None = None
) -> tuple[dict, dict]:
    """Run the pipeline; return the checkpoint identity and ``max(abs(input))`` per linear."""
    with _guardrail_words() as patch:
        return _calibrate(_pipeline(root, patch), root, clips, steps, clips_dir)


def _calibrate(pipe, root: Path, clips, steps: int, clips_dir: Path | None) -> tuple[dict, dict]:
    import torch
    from safetensors import safe_open

    from families.cosmos2_5.checkpoint import resolve_edge_controlnet

    amax: dict[str, torch.Tensor] = {}

    def hook(name):
        def record(_module, args):
            value = args[0].detach().abs().amax().float()
            amax[name] = torch.maximum(amax[name], value) if name in amax else value

        return record

    handles = [
        module.register_forward_pre_hook(hook(name))
        for model, prefix in (
            (pipe.transformer, "transformer_blocks."),
            (pipe.controlnet, "control_blocks."),
        )
        for name, module in model.named_modules()
        if name.startswith(prefix) and isinstance(module, torch.nn.Linear)
    ]
    try:
        with tempfile.TemporaryDirectory() as folder:
            for index, (asset, prompt) in enumerate(clips):
                frames = read_clip(fetch_clip(asset, Path(folder), clips_dir))
                with torch.inference_mode():
                    pipe(
                        controls=edge_controls(frames),
                        prompt=prompt,
                        num_frames=FRAMES,
                        num_frames_per_chunk=FRAMES,
                        num_ar_conditional_frames=0,
                        num_inference_steps=steps,
                        guidance_scale=GUIDANCE,
                        height=HEIGHT,
                        width=WIDTH,
                        generator=torch.Generator("cuda").manual_seed(SEED + index),
                        output_type="latent",
                    )
                print(f"calibrated {asset}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    identity = {}
    for role, path in (
        ("transformer", root / "transformer" / "diffusion_pytorch_model.safetensors"),
        ("controlnet", resolve_edge_controlnet()),
    ):
        with safe_open(path, framework="pt") as handle:
            tensor = handle.get_tensor(IDENTITY_TENSORS[role])
            bits = tensor.contiguous().view(torch.uint16).numpy()
        identity[role] = checkpoint_identity(bits)
    return identity, {name: float(value) for name, value in amax.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    parser.add_argument(
        "--amax-output", type=Path, help="also write every recorded max(abs(input))"
    )
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--clips-dir", type=Path, help="local copies of the CLIPS files")
    args = parser.parse_args(argv)
    identity, amax = calibrate(args.checkpoint, steps=args.steps, clips_dir=args.clips_dir)
    if args.amax_output:
        args.amax_output.write_text(json.dumps(amax, indent=1, sort_keys=True) + "\n")
    scales = scales_from_amax(amax, projections())
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[SCALE_KEY] = {"identity": identity, "scales": scales}
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(SCALE_KEY, sum(v is None for v in scales.values()), "outliers of", len(scales))


if __name__ == "__main__":
    main()

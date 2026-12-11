# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate audio with the published MLX Audio implementation on a CPU."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _reference_checkpoint(model, directory):
    tokenizer = model / "tokenizer.model"
    if not tokenizer.is_file():
        return model
    directory.mkdir()
    for item in model.iterdir():
        if item.name != "config.json":
            (directory / item.name).symlink_to(item.resolve())
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    config["flow_lm"]["lookup_table"]["tokenizer_path"] = str(tokenizer.resolve())
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.utils import load

    mx.set_default_device(mx.cpu)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        model = load(_reference_checkpoint(args.model, Path(staging) / "model"))
        model.temp = 0.0
        # MLX Audio 0.4.2 accepts encoded voice conditioning through its prefill routine.
        voice = mx.load(str(args.model / "embeddings/alba.safetensors"))["audio_prompt"]
        state = model.init_state()
        model._run_flow_lm_and_increment_step(model_state=state, audio_conditioning=voice)
        model._slice_flow_cache(state, voice.shape[1])
        samples = np.asarray(model.generate_audio(state, args.input.read_text(encoding="utf-8")))
        if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError("MLX returned invalid speech samples")
        np.save(args.output, samples)


if __name__ == "__main__":
    main()

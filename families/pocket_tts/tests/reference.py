# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate audio with the published MLX Audio implementation on a CPU."""

import argparse
from pathlib import Path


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
    model = load(args.model)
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

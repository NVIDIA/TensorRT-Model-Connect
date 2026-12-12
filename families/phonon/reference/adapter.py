# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Phonon's official Transformers + Mimi reference for ``generate_audio`` (``text_to_speech``),
matching families/phonon/tests/reference.py."""

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from transformers import GradiumPhononTTSForConditionalGeneration, PocketTTSAudioTokenizerModel
        from transformers.models.gradium_phonon_tts.convert_gradium_phonon_tts_to_hf import (
            build_audio_tokenizer_config,
            convert_audio_tokenizer_state_dict,
        )

        self.spec, self.host = spec, host
        root = _checkpoint_dir(spec)
        self.model = GradiumPhononTTSForConditionalGeneration.from_pretrained(
            str(root), **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval()
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        codec_config = build_audio_tokenizer_config(config)
        codec_config._attn_implementation = "eager"
        self.codec = PocketTTSAudioTokenizerModel(codec_config).float().eval()
        self.codec.load_state_dict(
            convert_audio_tokenizer_state_dict(load_file(str(root / "model.safetensors")), codec_config),
            strict=True,
        )
        self.codec = self.codec.to(spec.device)
        self.voice = load_file(str(root / "default-voice.safetensors"))["speaker_wavs"][0].T.float()[None].to(
            spec.device, spec.dtype)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        text = str(self.host.required(request, "prompt"))
        tokens = self.tokenizer.encode(text).ids
        ids = torch.tensor([[5] * self.voice.shape[1] + tokens + [4]], device=self.spec.device)
        tail_frames = 3 if len(text.split()) <= 4 else 1
        max_new_tokens = int(request.get("max_new_tokens") or 0) or int(np.ceil((len(tokens) / 3 + 2) * 12.5))

        def run() -> Any:
            torch.manual_seed(max(int(request.get("seed", 0)), 0))
            generated = self.model.generate(
                input_ids=ids,
                audio_prompt_latents=self.voice,
                do_sample=False,
                num_flow_steps=1,
                eos_threshold=4.0,
                frames_after_eos=tail_frames,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
            )
            return self.codec.decode(generated.audio_latents.float(), use_cache=False).audio_values

        audio, model_ms = self.host.timed(run)
        pcm = audio.float().reshape(-1)
        observation = self.host.tensor_observation(pcm, artifact_base)
        seconds = int(pcm.shape[-1]) / SAMPLE_RATE
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )

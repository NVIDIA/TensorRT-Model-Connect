# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLVP official TorToiSe + UnivNet reference adapter for ``generate_audio`` (``text_to_speech``),
preloading all models once before request timing (matching families/clvp/tests/reference.py)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000
TORTOISE_ID = "jbetker/tortoise-tts-v2"
TORTOISE_REVISION = "b20a372926b4d6132bcec0a7087f5dd14c8d9e10"
_TORTOISE_WEIGHTS = (
    "rlg_auto.pth",
    "rlg_diffuser.pth",
    "diffusion_decoder.pth",
    "vocoder.pth",
)


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(
            snapshot_download(repo_id=spec.model, revision=spec.revision, local_files_only=True)
        )
    except LocalEntryNotFoundError:
        return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


def _resolve_auxiliary_weights(root: Path) -> dict[str, Path]:
    if all((root / name).is_file() for name in _TORTOISE_WEIGHTS):
        return {name: root / name for name in _TORTOISE_WEIGHTS}
    if all((root / ".models" / name).is_file() for name in _TORTOISE_WEIGHTS):
        return {name: root / ".models" / name for name in _TORTOISE_WEIGHTS}
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    paths: dict[str, Path] = {}
    for name in _TORTOISE_WEIGHTS:
        try:
            resolved = hf_hub_download(
                repo_id=TORTOISE_ID,
                revision=TORTOISE_REVISION,
                filename=f".models/{name}",
                local_files_only=True,
            )
        except LocalEntryNotFoundError:
            resolved = hf_hub_download(
                repo_id=TORTOISE_ID,
                revision=TORTOISE_REVISION,
                filename=f".models/{name}",
            )
        paths[name] = Path(resolved)
    return paths


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import ClvpModelForConditionalGeneration, ClvpTokenizer

        from families.clvp.tests.reference import _decoder_input, _generate, _noise, _uniforms
        from families.clvp.tests.tortoise_reference import (
            DiffusionTts,
            RandomLatentConverter,
            SpacedDiffusion,
            UnivNetGenerator,
            get_named_beta_schedule,
            space_timesteps,
        )

        self.spec, self.host, self.torch = spec, host, torch
        self._decoder_input = _decoder_input
        self._generate = _generate
        self._noise = _noise
        self._uniforms = _uniforms

        root = _checkpoint_dir(spec)
        aux = _resolve_auxiliary_weights(root)
        device = spec.device

        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            auto_voice = RandomLatentConverter(1024).eval()
            diffuser_voice = RandomLatentConverter(2048).eval()
            auto_voice.load_state_dict(
                torch.load(aux["rlg_auto.pth"], weights_only=True, map_location="cpu")
            )
            diffuser_voice.load_state_dict(
                torch.load(aux["rlg_diffuser.pth"], weights_only=True, map_location="cpu")
            )
            torch.default_generator.manual_seed(0)
            self.voice = auto_voice(torch.zeros(1)).to(device)
            self.diffusion_voice = diffuser_voice(torch.zeros(1)).to(device)

        self.tokenizer = ClvpTokenizer.from_pretrained(root, local_files_only=True)
        self.model = (
            ClvpModelForConditionalGeneration.from_pretrained(
                root, local_files_only=True, attn_implementation="eager"
            )
            .float()
            .eval()
            .to(device)
        )
        self.diffusion = DiffusionTts(
            model_channels=1024,
            num_layers=10,
            in_latent_channels=1024,
            layer_drop=0,
            unconditioned_percentage=0,
        )
        self.diffusion.load_state_dict(
            torch.load(aux["diffusion_decoder.pth"], weights_only=True, map_location="cpu")
        )
        self.diffusion.eval().to(device)
        self.sampler = SpacedDiffusion(
            use_timesteps=space_timesteps(4000, [32]),
            betas=get_named_beta_schedule("linear", 4000),
            model_mean_type="epsilon",
            model_var_type="learned_range",
            loss_type="mse",
            conditioning_free=True,
            conditioning_free_k=2,
        )
        self.vocoder = UnivNetGenerator()
        self.vocoder.load_state_dict(
            torch.load(aux["vocoder.pth"], weights_only=True, map_location="cpu")["model_g"]
        )
        self.vocoder.eval(inference=True)
        self.vocoder.to(device)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        text = str(self.host.required(request, "prompt"))
        raw_seed = request.get("seed", 0)
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            raise self.host.Error(f"seed must be a non-negative integer, got {raw_seed!r}")
        device = self.spec.device

        def run() -> np.ndarray:
            with torch.inference_mode():
                ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
                max_enc = int(
                    getattr(self.model.config.text_config, "max_position_embeddings", 404) or 404
                )
                max_dec = int(
                    getattr(self.model.config.decoder_config, "max_text_tokens", 404) or 404
                )
                max_allowed = min(max_enc - 1, max_dec - 3)
                if len(ids) > max_allowed:
                    raise self.host.Error(
                        f"CLVP prompt has {len(ids)} tokens; maximum supported is {max_allowed}"
                    )
                encoder_text = torch.tensor([ids + [0]], device=device)
                decoder_text = torch.tensor([[255, *ids, 0, 0]], device=device)
                text_features = self.model.get_text_features(
                    input_ids=encoder_text, attention_mask=torch.ones_like(encoder_text)
                ).embeds
                random = self._uniforms(raw_seed)
                winner = None
                best = -math.inf
                for _ in range(2):
                    codes = self._generate(self.model, decoder_text, self.voice, random)
                    if codes:
                        features = self.model.speech_encoder_model(
                            input_ids=torch.tensor([codes], device=device), return_dict=True
                        ).embeds
                        score = torch.nn.functional.cosine_similarity(
                            text_features, features
                        ).item()
                        if score > best:
                            best = score
                            winner = codes
                if winner is None:
                    raise self.host.Error("CLVP reference ran out of acoustic codes without EOS")
                run_len = 0
                for index, value in enumerate(winner):
                    run_len = run_len + 1 if value == 83 else 0
                    if run_len == 9:
                        winner = winner[:index]
                        break
                inputs, position = self._decoder_input(
                    self.model,
                    decoder_text,
                    self.voice,
                    torch.tensor([[8192, *winner[:-1]]], device=device),
                )
                decoder = self.model.speech_decoder_model
                states = decoder.model.decoder(
                    inputs_embeds=inputs,
                    position_ids=position,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state[:, -len(winner) :]
                latents = decoder.final_norm(states)
                frames = len(winner) * 4 * 24000 // 22050
                shape = (1, 100, frames)
                aligned = self.diffusion.timestep_independent(
                    latents, self.diffusion_voice, frames, False
                )
                mel = self.sampler.ddim_sample_loop(
                    self.diffusion,
                    shape,
                    noise=self._noise(random, shape).to(device),
                    model_kwargs={"precomputed_aligned_embeddings": aligned},
                )
                mel = ((mel + 1) / 2) * (
                    2.3143386840820312 + 11.512925148010254
                ) - 11.512925148010254
                wave = self.vocoder.inference(
                    mel, self._noise(random, (1, 64, frames + 10)).to(device)
                )
                return np.asarray(wave.reshape(-1).cpu().numpy(), dtype=np.float32)

        samples, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )

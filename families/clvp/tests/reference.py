# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned upstream CLVP, TorToiSe DDIM and UnivNet waveform reference."""

import math
from pathlib import Path

import numpy as np

_MASK = 2**64 - 1


def _uniforms(seed):
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & _MASK
        n = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & _MASK
        n = (n ^ (n >> 27)) * 0x94D049BB133111EB & _MASK
        yield ((n ^ (n >> 31)) // 4096 + 0.5) / 2**52


def _noise(values, shape):
    import torch

    result = []
    for _ in range((math.prod(shape) + 1) // 2):
        radius = math.sqrt(-2 * math.log(next(values)))
        angle = math.tau * next(values)
        result.extend([radius * math.cos(angle), radius * math.sin(angle)])
    return torch.tensor(result[: math.prod(shape)], dtype=torch.float32).reshape(shape)


def _sample(logits, codes, uniform):
    logits = logits.detach().cpu().numpy().copy()
    for code in set(codes):
        logits[code] = logits[code] * 2 if logits[code] < 0 else logits[code] / 2
    logits[8192] = -np.inf
    if len(codes) < 8:
        logits[8193] = -np.inf
    order = np.argsort(-logits, kind="stable")[:50]
    scores = logits[order].astype(np.float64)
    cdf = np.cumsum(np.exp((scores - scores[0]) / 0.8))
    return int(order[np.searchsorted(cdf, uniform * cdf[-1])])


def _decoder_input(model, text_ids, voice, speech_ids):
    import torch

    decoder = model.speech_decoder_model.model.decoder
    conditioning = model.conditioning_encoder
    text_positions = torch.arange(text_ids.shape[1], device=text_ids.device)
    speech_positions = torch.arange(speech_ids.shape[1], device=text_ids.device)
    text = conditioning.text_token_embedding(text_ids) + conditioning.text_position_embedding(
        text_positions
    )
    speech = decoder.input_embeds_layer(speech_ids) + decoder.position_embeds_layer(
        speech_positions
    )
    embeddings = torch.cat((voice.unsqueeze(1), text, speech), dim=1)
    position_ids = torch.arange(embeddings.shape[1], device=text_ids.device).unsqueeze(0)
    return embeddings - decoder.position_embeds_layer(position_ids), position_ids


def _generate(model, decoder_text, voice, uniforms):
    import torch

    codes = [8192]
    decoder = model.speech_decoder_model
    start = torch.tensor([codes], device=decoder_text.device)
    inputs, position = _decoder_input(model, decoder_text, voice, start)
    output = decoder(inputs_embeds=inputs, position_ids=position, use_cache=True)
    for step in range(257):
        code = _sample(output.logits[0, -1], codes, next(uniforms))
        if code == 8193:
            samples = codes[1:] + [83] * (257 - len(codes))
            samples[-3:] = [45, 45, 248]
            return samples
        if step == 256:
            break
        codes.append(code)
        output = decoder(
            input_ids=torch.tensor([[code]], device=decoder_text.device),
            position_ids=torch.tensor([[len(codes) - 1]], device=decoder_text.device),
            past_key_values=output.past_key_values,
            use_cache=True,
        )
    return []


def _aux_weights(name, root):
    import torch

    return torch.load(root / name, weights_only=True, map_location="cpu")


def synthesize(model_dir, text, seed, *, aux_root, device="cuda"):
    import torch
    from transformers import ClvpModelForConditionalGeneration, ClvpTokenizer

    from .tortoise_reference import (
        DiffusionTts,
        RandomLatentConverter,
        SpacedDiffusion,
        UnivNetGenerator,
        get_named_beta_schedule,
        space_timesteps,
    )

    # Reference initialization uses the author's random-latent networks.
    # The fixed CPU seed is local to evaluation and independent of noise
    # drawn by the waveform sampler.
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        auto_voice = RandomLatentConverter(1024).eval()
        diffuser_voice = RandomLatentConverter(2048).eval()
        auto_voice.load_state_dict(_aux_weights("rlg_auto.pth", aux_root))
        diffuser_voice.load_state_dict(_aux_weights("rlg_diffuser.pth", aux_root))
        torch.default_generator.manual_seed(0)
        voice = auto_voice(torch.zeros(1)).to(device)
        diffusion_voice = diffuser_voice(torch.zeros(1)).to(device)
        del auto_voice, diffuser_voice

        model = (
            ClvpModelForConditionalGeneration.from_pretrained(
                model_dir, local_files_only=True, attn_implementation="eager"
            )
            .float()
            .eval()
            .to(device)
        )
        tokenizer = ClvpTokenizer.from_pretrained(model_dir, local_files_only=True)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        encoder_text = torch.tensor([ids + [0]], device=device)
        decoder_text = torch.tensor([[255, *ids, 0, 0]], device=device)
        text_features = model.get_text_features(
            input_ids=encoder_text, attention_mask=torch.ones_like(encoder_text)
        ).embeds
        random = _uniforms(seed)
        winner = None
        best = -math.inf
        for _ in range(2):
            codes = _generate(model, decoder_text, voice, random)
            if codes:
                features = model.speech_encoder_model(
                    input_ids=torch.tensor([codes], device=device), return_dict=True
                ).embeds
                score = torch.nn.functional.cosine_similarity(text_features, features).item()
                if score > best:
                    best = score
                    winner = codes
        if winner is None:
            raise RuntimeError("Reference ran out of acoustic codes without reaching EOS")
        run = 0
        for index, value in enumerate(winner):
            run = run + 1 if value == 83 else 0
            if run == 9:
                winner = winner[:index]
                break
        inputs, position = _decoder_input(
            model, decoder_text, voice, torch.tensor([[8192, *winner[:-1]]], device=device)
        )
        decoder = model.speech_decoder_model
        states = decoder.model.decoder(
            inputs_embeds=inputs, position_ids=position, use_cache=False, return_dict=True
        ).last_hidden_state[:, -len(winner) :]
        latents = decoder.final_norm(states)
        del model, decoder

        diffusion = DiffusionTts(
            model_channels=1024,
            num_layers=10,
            in_latent_channels=1024,
            layer_drop=0,
            unconditioned_percentage=0,
        )
        diffusion.load_state_dict(_aux_weights("diffusion_decoder.pth", aux_root))
        diffusion.eval().to(device)
        frames = len(winner) * 4 * 24000 // 22050
        shape = (1, 100, frames)
        aligned = diffusion.timestep_independent(latents, diffusion_voice, frames, False)
        sampler = SpacedDiffusion(
            use_timesteps=space_timesteps(4000, [32]),
            betas=get_named_beta_schedule("linear", 4000),
            model_mean_type="epsilon",
            model_var_type="learned_range",
            loss_type="mse",
            conditioning_free=True,
            conditioning_free_k=2,
        )
        mel = sampler.ddim_sample_loop(
            diffusion,
            shape,
            noise=_noise(random, shape).to(device),
            model_kwargs={"precomputed_aligned_embeddings": aligned},
        )
        mel = ((mel + 1) / 2) * (2.3143386840820312 + 11.512925148010254) - 11.512925148010254
        del diffusion
        vocoder = UnivNetGenerator()
        vocoder.load_state_dict(_aux_weights("vocoder.pth", aux_root)["model_g"])
        vocoder.eval(inference=True)
        vocoder.to(device)
        wave = vocoder.inference(mel, _noise(random, (1, 64, frames + 10)).to(device))
        return wave.reshape(-1).cpu().numpy(), ids, winner


def main():
    import argparse

    import torch
    from scipy.io import wavfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("text")
    parser.add_argument("seed", type=int)
    parser.add_argument("waveform", type=Path)
    parser.add_argument("auxiliary", type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    waveform, _, _ = synthesize(args.model, args.text, args.seed, aux_root=args.auxiliary)
    wavfile.write(args.waveform, 24000, waveform)


if __name__ == "__main__":
    main()

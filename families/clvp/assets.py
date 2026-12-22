# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned TorToiSe dependencies and fixed synthetic voice conditioning."""

import json
import math
from pathlib import Path

TORTOISE_ID = "jbetker/tortoise-tts-v2"
TORTOISE_REVISION = "b20a372926b4d6132bcec0a7087f5dd14c8d9e10"


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("CLVP tokenizer JSON contains duplicate keys")
    return result


def _invalid_constant(value):
    raise ValueError(f"CLVP tokenizer JSON contains a nonfinite number: {value}")


def _check_json(value, depth=0):
    if depth > 16:
        raise ValueError("CLVP tokenizer JSON nesting exceeds its supported depth")
    if isinstance(value, dict):
        for key, item in value.items():
            _check_json(key, depth + 1)
            _check_json(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_json(item, depth + 1)
    elif isinstance(value, str) and any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise ValueError("CLVP tokenizer JSON contains a lone Unicode surrogate")
    elif type(value) in (int, float):
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            _invalid_constant(value)


def read_tokenizer(path):
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536 or b"\0" in raw:
        raise ValueError("CLVP tokenizer JSON has invalid size or a null byte")
    document = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )
    _check_json(document)
    model = document["model"]
    if (
        model["type"] != "BPE"
        or document["version"] != "1.0"
        or document["normalizer"] is not None
        or document["pre_tokenizer"]["type"] != "Whitespace"
        or model["dropout"] is not None
        or model["unk_token"] != "[UNK]"
    ):
        raise ValueError("CLVP requires its pinned BPE tokenizer layout")
    vocab = model["vocab"]
    if (
        not isinstance(vocab, dict)
        or len(vocab) != 255
        or any(not piece or len(piece.encode("utf-8")) > 32 for piece in vocab)
        or any(type(token_id) is not int for token_id in vocab.values())
        or set(vocab.values()) != set(range(255))
        or [vocab.get(name) for name in ("[STOP]", "[UNK]", "[SPACE]")] != [0, 1, 2]
    ):
        raise ValueError("CLVP tokenizer has unexpected vocabulary or special IDs")
    merges = model["merges"]
    if (
        not isinstance(merges, list)
        or len(merges) != 215
        or any(not isinstance(merge, str) or len(merge.encode("utf-8")) > 65 for merge in merges)
        or len(set(merges)) != len(merges)
    ):
        raise ValueError("CLVP tokenizer has an invalid merge table")
    for merge in merges:
        left, separator, right = merge.partition(" ")
        if not separator or not {left, right, left + right} <= vocab.keys():
            raise ValueError("CLVP tokenizer contains an invalid BPE merge")
    return raw


def checkpoint_path(name, model_dir=None):
    if model_dir is not None:
        local = Path(model_dir) / name
        if local.is_file():
            return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(TORTOISE_ID, f".models/{name}", revision=TORTOISE_REVISION))


def load_weights(path):
    """Read weight tensors without executing arbitrary serialized Python."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def voice_latent(weights, width, generator):
    import torch
    from torch.nn import functional as F

    expected = {f"layers.{layer}.{kind}" for layer in range(6) for kind in ("weight", "bias")}
    if weights.keys() != expected:
        raise ValueError("Unexpected TorToiSe voice generator state")
    value = torch.randn((1, width), generator=generator)
    for layer in range(6):
        weight = weights[f"layers.{layer}.weight"].float()
        bias = weights[f"layers.{layer}.bias"].float()
        if weight.shape != (width, width) or bias.shape != (width,):
            raise ValueError("Unexpected TorToiSe voice generator geometry")
        if layer < 5:
            value = F.linear(value, weight * (0.1 / width**0.5), bias * 0.1)
            value = F.leaky_relu(value, 0.2) * 2**0.5
        else:
            value = F.linear(value, weight, bias)
    if not torch.all(torch.isfinite(value)):
        raise ValueError("TorToiSe voice generator produced nonfinite latents")
    return value


def default_voice(model_dir=None):
    import torch

    # A fixed synthetic voice needs no recording or runtime voice model.
    generator = torch.Generator(device="cpu").manual_seed(0)
    auto = voice_latent(load_weights(checkpoint_path("rlg_auto.pth", model_dir)), 1024, generator)
    diffusion = voice_latent(load_weights(checkpoint_path("rlg_diffuser.pth", model_dir)), 2048, generator)
    return auto, diffusion

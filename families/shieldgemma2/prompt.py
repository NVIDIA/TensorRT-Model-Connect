# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time policy prompt rendering and tokenization for ShieldGemma 2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .config import ModelConfig


@dataclass(frozen=True)
class EncodedPolicy:
    name: str
    input_ids: tuple[int, ...]
    image_start: int
    image_count: int

    @property
    def seq_len(self) -> int:
        return len(self.input_ids)

    @property
    def text_token_ids(self) -> tuple[int, ...]:
        return self.input_ids[: self.image_start] + self.input_ids[self.image_start + self.image_count :]


def _raise_template_error(message: str) -> None:
    raise ValueError(message)


def render_policy_prompt(config: ModelConfig, policy_description: str) -> str:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[jinja2.ext.loopcontrols],
    )
    env.globals["raise_exception"] = _raise_template_error
    template = env.from_string(config.chat_template)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": policy_description},
            ],
        }
    ]
    rendered = template.render(messages=messages, bos_token=config.special_tokens.bos_token)
    boi = config.special_tokens.boi_token
    if rendered.count(boi) != 1:
        raise ValueError(
            f"ShieldGemma 2 rendered prompt must contain exactly one {boi!r}, got {rendered.count(boi)}"
        )
    full_image_sequence = (
        f"\n\n{boi}"
        + (config.special_tokens.image_token * config.mm_tokens_per_image)
        + f"{config.special_tokens.eoi_token}\n\n"
    )
    return rendered.replace(boi, full_image_sequence, 1)


def encode_policies(model_dir: Path, config: ModelConfig) -> tuple[EncodedPolicy, ...]:
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise ValueError("ShieldGemma 2 requires tokenizer.json in the checkpoint directory")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    encoded: list[EncodedPolicy] = []
    for policy in config.policies:
        prompt = render_policy_prompt(config, policy.description)
        encoding = tokenizer.encode(prompt, add_special_tokens=True)
        ids = tuple(int(token_id) for token_id in encoding.ids)
        if not ids:
            raise ValueError(f"ShieldGemma 2 tokenized policy {policy.name!r} is empty")
        if len(ids) > config.text.max_position_embeddings:
            raise ValueError(
                f"ShieldGemma 2 policy {policy.name!r} length {len(ids)} exceeds "
                f"max_position_embeddings {config.text.max_position_embeddings}"
            )
        image_positions = [idx for idx, tid in enumerate(ids) if tid == config.image_token_index]
        if len(image_positions) != config.mm_tokens_per_image:
            raise ValueError(
                f"ShieldGemma 2 policy {policy.name!r} has {len(image_positions)} image tokens, "
                f"expected {config.mm_tokens_per_image}"
            )
        image_start = image_positions[0]
        if image_positions[-1] - image_start + 1 != config.mm_tokens_per_image:
            raise ValueError(
                f"ShieldGemma 2 policy {policy.name!r} image tokens must form one contiguous block"
            )
        for idx, tid in enumerate(ids):
            if image_start <= idx < image_start + config.mm_tokens_per_image:
                continue
            if not 0 <= tid < config.text.vocab_size:
                raise ValueError(
                    f"ShieldGemma 2 policy {policy.name!r} token id {tid} is outside [0, {config.text.vocab_size})"
                )
        encoded.append(
            EncodedPolicy(
                name=policy.name,
                input_ids=ids,
                image_start=image_start,
                image_count=config.mm_tokens_per_image,
            )
        )
    return tuple(encoded)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline build inputs for the Cosmos prompt and output-video safety checks."""

from pathlib import Path


GUARDRAIL_REPO = "nvidia/Cosmos-1.0-Guardrail"
GUARDRAIL_REVISION = "cf03c0395fac8c4de386c0bdab12cc4fc8d66362"
QWEN_GUARD_REPO = "Qwen/Qwen3Guard-Gen-0.6B"
QWEN_GUARD_REVISION = "fada3b2f655b89601929198343c94cd2f64d93cc"
_MARKER = "COSMOS_TEMPLATE_INSERT_784F2F55"


def guardrail_snapshots() -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    safety = snapshot_download(
        repo_id=GUARDRAIL_REPO, revision=GUARDRAIL_REVISION, local_files_only=True
    )
    guard = snapshot_download(
        repo_id=QWEN_GUARD_REPO, revision=QWEN_GUARD_REVISION, local_files_only=True
    )
    return Path(safety), Path(guard)


def profile_prompt_template(tokenizer) -> tuple[str, str]:
    text = tokenizer.apply_chat_template([{"role": "user", "content": _MARKER}], tokenize=False)
    if not isinstance(text, str) or text.count(_MARKER) != 1:
        raise ValueError("Qwen3Guard chat template must include the user text exactly once")
    prefix, suffix = text.split(_MARKER)
    if not prefix or not suffix:
        raise ValueError("Qwen3Guard chat template must frame the user text")
    return prefix, suffix


def guard_configuration(safety: Path, guard: Path) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(guard, local_files_only=True, trust_remote_code=False)
    prefix, suffix = profile_prompt_template(tokenizer)
    root = safety / "blocklist"

    def read_terms(directory: str) -> list[str]:
        files = sorted(path for path in (root / directory).iterdir() if path.is_file())
        terms = [
            line.strip()
            for path in files
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not terms:
            raise ValueError(f"Missing Cosmos guardrail rules in {directory}")
        return terms

    return {
        "prefix": prefix,
        "suffix": suffix,
        "custom_rules": read_terms("custom"),
        "exact_rules": read_terms("exact_match"),
        "whitelist": read_terms("whitelist"),
    }

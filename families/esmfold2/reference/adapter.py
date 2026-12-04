# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ESMFold2's native pipeline for ``predict_structure``: the family's matched-noise Transformers
reference (families/esmfold2/tests/reference.py) folding the FASTA sequence from ``document_path``
with the same RNG streams as the TRTMC runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


def _parse_sequence(document: bytes) -> str:
    text = document.decode("utf-8").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith(">"):
        lines = lines[1:]
    sequence = "".join("".join(line.split()) for line in lines).upper()
    if not sequence:
        raise ValueError("ESMFold2 request document contains no protein sequence")
    return sequence


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from families.esmfold2.tests.reference import load_reference

        self.spec, self.host = spec, host
        checkpoint = _checkpoint_dir(spec)
        precision = spec.precision if spec.precision in ("fp32", "bf16") else "fp32"
        self.model = load_reference(checkpoint, precision=precision, device=spec.device)
        head = self.model.config.structure_head
        self.default_steps = int(head.inference_num_steps)
        self.default_samples = int(head.num_diffusion_samples)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        from families.esmfold2.tests.reference import reference_fold

        document = self.host.load_bytes(str(self.host.required(request, "document_path")))
        sequence = _parse_sequence(document)
        raw_seed = int(request.get("seed", 0))
        seed = 0 if raw_seed == -1 else raw_seed
        loops = int(request.get("recycling_steps", 3))
        steps = int(request.get("sampling_steps") or 0) or self.default_steps
        samples = int(request.get("diffusion_samples") or 0) or self.default_samples

        fold, model_ms = self.host.timed(
            lambda: reference_fold(
                self.model, sequence, seed=seed, loops=loops, sampling_steps=steps, samples=samples
            )
        )
        best = max(
            range(len(fold.ptm)),
            key=lambda index: (float(fold.ptm[index]), float(fold.complex_plddt[index]), -index),
        )
        coords = fold.coords[best][: fold.real_atoms]
        return self.host.invocation(
            {
                "structures": 1,
                "atoms": int(fold.real_atoms),
                "coords": coords.reshape(-1).tolist(),
                "confidence": {
                    "confidence_score": float(fold.ptm[best]),
                    "ptm": float(fold.ptm[best]),
                    "complex_plddt": float(fold.complex_plddt[best]),
                    "plddt": fold.plddt[best].tolist(),
                },
            },
            model_ms,
        )

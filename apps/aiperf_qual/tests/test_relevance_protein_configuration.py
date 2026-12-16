# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family configuration and parity coverage tests."""

from pathlib import Path

from trtmc_aiperf_qual import gold_metrics
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_relevance_and_protein_configs_are_executable_in_matrix():
    from trtmc_aiperf_qual import matrix, models

    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "bridgetower-large-itm-mlm-itc": "families/bridgetower/reference/adapter.py",
        "tipsv2-so400m14": "families/tipsv2/reference/adapter.py",
        "tipsv2-so400m14-fp16": "families/tipsv2/reference/adapter.py",
        "esmc-300m": "families/esmc/reference/adapter.py",
        "esmc-300m-fp16": "families/esmc/reference/adapter.py",
        "esmc-600m": "families/esmc/reference/adapter.py",
        "esmfold2-ubiquitin-bf16": "families/esmfold2/reference/adapter.py",
        "esmfold2-fast-ubiquitin-bf16": "families/esmfold2/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter

    tipsv2_fp16 = models.resolve_model("tipsv2-so400m14-fp16", env)
    assert tipsv2_fp16["reference"]["trust_remote_code"] is True
    assert tipsv2_fp16["reference"]["requirements"] == "families/tipsv2/requirements.txt"

    esmc_fp16 = models.resolve_model("esmc-300m-fp16", env)
    assert esmc_fp16["reference"]["requirements"] == "families/esmc/requirements.txt"
    assert esmc_fp16["reference"]["options"]["max_sequence_length"] == 256

    esmfold2 = models.resolve_model("esmfold2-ubiquitin-bf16", env)
    assert esmfold2["reference"]["requirements"] == "families/esmfold2/requirements.txt"
    assert esmfold2["absolute"][0]["suite_definition"]["source"]["module"] == "families/esmfold2/reference/inputs.py"


def test_structure_parity_uses_inline_worker_confidence_when_metadata_omits_confidence_score(tmp_path):
    import json

    atoms = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.5, 0.0], [4.0, 2.0, 1.0]]
    cif = tmp_path / "out.cif"
    cif.write_text("data_x\n" + "".join(
        f"ATOM {i + 1} C CA ALA A 1 {x} {y} {z} 1.0 50.0 1\n" for i, (x, y, z) in enumerate(atoms)))
    metadata = tmp_path / "out.metadata.json"
    metadata.write_text(json.dumps({"ptm": 0.85, "plddt": [0.8, 0.9]}))
    candidate = {
        "structure_artifact": str(cif),
        "metadata_artifact": str(metadata),
        "confidence": {"confidence_score": 0.85, "ptm": 0.85, "plddt": [0.8, 0.9]},
    }
    native = {
        "coords": [value for atom in atoms for value in atom],
        "confidence": {"confidence_score": 0.84, "plddt": [0.8, 0.9]},
    }
    ok, message = gold_metrics.structure_parity(candidate, native, {})
    assert ok is True and message.startswith("lDDT 1.000, RMSD 0.00")

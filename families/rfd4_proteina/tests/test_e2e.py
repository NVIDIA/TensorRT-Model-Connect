# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned decoder -> bundle -> native molecular Task -> independent atom37 reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "rfd4_proteina"
TASKS = frozenset({"molecular_document_to_structure"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/rfd4-proteina.json").read_text())


def _selected(config, case_name):
    models = set()
    for value in config.getoption("--e2e-model") or []:
        models.update(item.strip() for item in value.split(",") if item.strip())
    selected_file = config.getoption("--e2e-models-file")
    if selected_file:
        models.update(
            line.strip()
            for line in Path(selected_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = set()
    for value in config.getoption("--e2e-testcase") or []:
        cases.update(item.strip() for item in value.split(",") if item.strip())
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, case_name}))
        and (not cases or case_name in cases)
    )


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select rfd4_proteina to qualify the atom37 decoder")
    import torch
    from safetensors.torch import load_file
    from diffusers import RFD4ProteinaAutoencoder

    record_evidence("inputs", {"manifest": MANIFEST, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_RFD4_PROTEINA_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_rfd4_proteina.so").is_file()
    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            Path(model_dir),
            bundle,
            FAMILY,
            MANIFEST["task"],
            MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            max_sequence_length=MANIFEST["max_sequence_length"],
        )
    )
    torch.set_num_threads(4)
    cfg = json.loads((Path(model_dir) / "vae/config.json").read_text())
    reference = RFD4ProteinaAutoencoder.from_config(cfg).eval()
    state = load_file(
        str(Path(model_dir) / "vae/diffusion_pytorch_model.safetensors"), device="cpu"
    )
    reference.load_state_dict(state, strict=True)
    del state
    rng = np.random.default_rng(561)
    # Explicitly list the public protein class order; the checkpoint supplies atom masks.
    names = [
        "MASK",
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "UNK",
    ]
    for case, length in enumerate((1, 7, 32, 64, 7)):
        record_evidence("inputs", {"fixture_index": case, "fixture_length": length})
        latent = rng.normal(0, 0.5, (1, length, 32)).astype(np.float32)
        ca = rng.normal(0, 0.1, (1, length, 3)).astype(np.float32)
        ca[:, :, 0] += np.arange(length, dtype=np.float32)[None] * np.float32(0.38)
        sequence = rng.integers(0, 22, (1, length), dtype=np.int64)
        sequence[:, ::3] = 0
        document = dict(
            format="rfd4-proteina-local-latents-v1",
            z_latent=latent[0].tolist(),
            ca_coors_nm=ca[0].tolist(),
            condition_sequence=sequence[0].tolist(),
        )
        path, output = tmp_path / f"input-{case}.json", tmp_path / f"output-{case}.cif"
        path.write_text(json.dumps(document))
        completed = subprocess.run(
            [
                str(binary),
                "predict-structure",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--input",
                str(path),
                "--input-encoding",
                "json",
                "--output",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        result = json.loads(completed.stdout)
        assert result["format"] == "mmcif" and result["confidence"] is None
        native_metadata = json.loads(Path(result["metadata_path"]).read_text())
        padding = torch.ones((1, length), dtype=torch.bool)
        with torch.inference_mode():
            expected = reference.decode(
                torch.from_numpy(latent),
                torch.from_numpy(ca),
                padding,
                token_type=torch.zeros((1, length), dtype=torch.long),
                conditioning=dict(
                    is_in_context_conditioning=torch.zeros_like(padding),
                    supports_local_latent=padding,
                    condition_sequence_1_residue=torch.from_numpy(sequence),
                ),
            )
        residues = expected.residue_type.numpy()[0]
        atom_mask = expected.atom_mask.numpy()[0]
        reference_structure = {
            "residue_type": residues,
            "atom_mask": atom_mask,
            "emit_mask": [True] * length,
        }
        native_structure = {key: native_metadata.get(key) for key in reference_structure}
        record_evidence("native", native_structure)
        record_evidence("reference", reference_structure)
        np.testing.assert_array_equal(native_metadata["residue_type"], residues)
        np.testing.assert_array_equal(native_metadata["atom_mask"], atom_mask)
        assert native_metadata["emit_mask"] == reference_structure["emit_mask"]
        expected_coords = expected.coordinates.numpy()[0]
        actual = np.zeros_like(expected_coords)
        # The mmCIF rows preserve atom37 slot order for each residue.
        rows = [
            line.split() for line in output.read_text().splitlines() if line.startswith("ATOM ")
        ]
        assert len(rows) == int(atom_mask.sum())
        cursor = 0
        for residue in range(length):
            for slot in np.flatnonzero(atom_mask[residue]):
                row = rows[cursor]
                cursor += 1
                assert row[5] == names[residues[residue]] and int(row[8]) == residue + 1
                if slot == 1:
                    assert row[3] == "CA"
                actual[residue, slot] = np.asarray(row[9:12], np.float32) / np.float32(10)
        record_evidence(
            "native",
            {
                **native_structure,
                "shape": actual.shape,
                "atom_count": len(rows),
                "coordinates_nm": actual,
            },
        )
        record_evidence(
            "reference",
            {
                **reference_structure,
                "shape": expected_coords.shape,
                "atom_count": int(atom_mask.sum()),
                "coordinates_nm": expected_coords,
            },
        )
        np.testing.assert_allclose(actual, expected_coords, atol=0.001, rtol=0.0001)
    for case, changes in enumerate(
        (dict(condition_sequence=[22]), dict(z_latent=[[0] * 31]), dict(format="cif"))
    ):
        document = dict(
            format="rfd4-proteina-local-latents-v1",
            z_latent=[[0.0] * 32],
            ca_coors_nm=[[0.0] * 3],
            condition_sequence=[0],
        )
        document.update(changes)
        path = tmp_path / f"invalid-{case}.json"
        path.write_text(json.dumps(document))
        rejected = subprocess.run(
            [
                str(binary),
                "predict-structure",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--input",
                str(path),
                "--output",
                str(tmp_path / f"invalid-{case}.cif"),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert rejected.returncode != 0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.rfd4_proteina.model import build, resolve
from families.rfd4_proteina.vocabulary import PROTEIN_ATOMS
from tensorrt_model_connect import BuildRequest


def _config(root):
    (root / "vae").mkdir(exist_ok=True)
    masks = [
        [False] * 37,
        *[[s != "-" for s in row.split()] for row in PROTEIN_ATOMS.values()],
        *[[False] * 37 for _ in range(125)],
    ]
    cfg = dict(
        _class_name="RFD4ProteinaAutoencoder",
        decoder_feats_seq=["ca_coors_nm", "z_latent_seq", "token_type", "cond_residue_type"],
        latent_dim=32,
        n_residue_types=147,
        num_token_types=7,
        nlayers=12,
        token_dim=768,
        nheads=12,
        dim_cond=128,
        token_type_emb_dim=32,
        atom37_mask=masks,
        allowed_residue_types=[
            [False] + [True] * 21 + [False] * 125,
            *[[False] * 147 for _ in range(6)],
        ],
    )
    (root / "model_index.json").write_text(
        json.dumps(
            dict(_class_name="RFD4ProteinaPipeline", vae=["diffusers", "RFD4ProteinaAutoencoder"])
        )
    )
    (root / "vae/config.json").write_text(json.dumps(cfg))
    return cfg


def test_complete_decoder_geometry_and_protein_vocabulary(tmp_path):
    _config(tmp_path)
    cfg, runtime = resolve(tmp_path)
    assert cfg["nlayers"] == 12 and cfg["latent_dim"] == 32
    assert runtime["residue_names"][1] == "ALA" and runtime["residue_names"][21] == "UNK"
    assert runtime["atom_names"][1][:5] == ["N", "CA", "C", "CB", "O"]


@pytest.mark.parametrize(
    "changes",
    [
        {"latent_dim": 16},
        {"n_residue_types": 32},
        {"nlayers": 0},
        {"nheads": 17},
        {"decoder_feats_seq": ["z_latent_seq"]},
        {"atom37_mask": []},
    ],
)
def test_incompatible_decoder_metadata_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    (tmp_path / "vae/config.json").write_text(json.dumps(dict(cfg, **changes)))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize("maximum", [0, 1025, True, 1.5])
def test_profile_is_bounded(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"task": "text_generation"},
        {"quantization": "fp8"},
        {"image_height": 512},
    ],
)
def test_unsupported_requests_fail_before_loading(tmp_path, changes):
    request = BuildRequest(
        tmp_path,
        tmp_path / "model.bundle",
        "rfd4_proteina",
        "molecular_document_to_structure",
        "fp32",
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)

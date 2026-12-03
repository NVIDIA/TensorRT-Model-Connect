# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


def test_edge_controlnet_is_resolved_from_the_pinned_cache(tmp_path, monkeypatch):
    import huggingface_hub

    from families.cosmos2_5.checkpoint import resolve_edge_controlnet

    config_path = tmp_path / "config.json"
    config_path.write_text('{"_class_name": "CosmosControlNetModel"}')
    weights_path = tmp_path / "diffusion_pytorch_model.safetensors"
    weights_path.touch()
    looked_up = []

    def cache_lookup(*, repo_id, revision, filename, local_files_only):
        assert repo_id == "nvidia/Cosmos-Transfer2.5-2B"
        assert revision == "8af466a4bbd893916cb24c7b232f2d83034fb6f4"
        assert local_files_only is True
        looked_up.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cache_lookup)

    assert resolve_edge_controlnet() == weights_path
    assert looked_up == [config_path.name, weights_path.name]


def test_controlnet_refuses_wrong_model_class(tmp_path, monkeypatch):
    import huggingface_hub

    from families.cosmos2_5.checkpoint import resolve_edge_controlnet

    (tmp_path / "config.json").write_text('{"_class_name": "ControlNetModel"}')

    def cache_lookup(*, filename, **_kwargs):
        assert filename == "config.json"
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cache_lookup)

    with pytest.raises(ValueError, match="CosmosControlNetModel"):
        resolve_edge_controlnet()

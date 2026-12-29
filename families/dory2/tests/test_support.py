# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and default task without TensorRT imports."""

from pathlib import Path

from families.dory2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_checkpoint_identity_and_default_task():
    for config in (
        {"model_type": "dory2"},
        {"architectures": ["Dory2ForCausalLM"]},
    ):
        support = describe(ModelMetadata(config=config, model_index={}))
        assert support is not None
        assert support.tasks == ("text_continuation",)
        assert support.default_task == "text_continuation"
        assert support.default_precision == "bf16"


def test_other_nemotron_checkpoints_have_their_own_family():
    for config in (
        {"model_type": "nemotron_h", "architectures": ["NemotronHForCausalLM"]},
        {"model_type": "olmo_hybrid", "architectures": ["OlmoHybridForCausalLM"]},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None


def test_native_kernels_discovers_cli_prefix(tmp_path, monkeypatch):
    from families.dory2 import native_kernels

    prefix = tmp_path / "opt_trtmc"
    bin_dir = prefix / "bin"
    lib_dir = prefix / "lib"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    cli = bin_dir / "trtmc"
    cli.write_text("", encoding="utf-8")
    family_lib = lib_dir / "libtrtmc_model_dory2.so"
    bridge_lib = lib_dir / "libtrtmc_byok_tvm_ffi.so"
    family_lib.write_bytes(b"")
    bridge_lib.write_bytes(b"")

    monkeypatch.setattr(native_kernels, "cmake_prefixes", lambda: [])
    monkeypatch.setattr(native_kernels.byok, "__file__", str(tmp_path / "pkg" / "byok.py"))
    monkeypatch.setattr(native_kernels.shutil, "which", lambda _name: str(cli))
    orig_get_path = native_kernels.sysconfig.get_path
    monkeypatch.setattr(
        native_kernels.sysconfig,
        "get_path",
        lambda name, *args, **kwargs: None if name == "platlib" else orig_get_path(name, *args, **kwargs),
    )

    got_family, got_bridge = native_kernels._resolve_libraries()
    assert got_family == family_lib
    assert got_bridge == bridge_lib


def test_dynamic_graph_uses_explicit_native_kv_masking():
    source = (Path(__file__).resolve().parents[1] / "graph.py").read_text(encoding="utf-8")
    assert "add_kv_cache_update" in source
    assert "key_value_lengths" not in source
    assert "CausalMaskKind" not in source

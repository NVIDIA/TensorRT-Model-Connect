# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from families.nanbeige import support as nanbeige_support
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_nanbeige_support_resolves_model_type_and_architecture() -> None:
    family, descriptor = resolve_family(
        ModelMetadata(
            {
                "model_type": "nanbeige",
                "architectures": ["NanbeigeForCausalLM"],
            },
            {},
        )
    )
    assert family == "nanbeige"
    assert descriptor.default_task == "text_continuation"
    assert descriptor.default_precision == "bf16"
    assert descriptor.tasks == ("text_continuation",)


def test_nanbeige_support_resolves_by_architecture_alone() -> None:
    family, _ = resolve_family(ModelMetadata({"architectures": ["NanbeigeForCausalLM"]}, {}))
    assert family == "nanbeige"


def test_nanbeige_support_does_not_claim_llama_or_qwen() -> None:
    assert (
        nanbeige_support.describe(
            ModelMetadata({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}, {})
        )
        is None
    )
    assert (
        nanbeige_support.describe(
            ModelMetadata({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}, {})
        )
        is None
    )


def test_e2e_require_selected_checks_model_and_testcase_intersection() -> None:
    from pathlib import Path
    from types import SimpleNamespace

    import pytest

    from families.nanbeige.tests import test_e2e

    def _item(family: str, case_name: str):
        return SimpleNamespace(
            originalname="test_nanbeige_e2e" if family == "nanbeige" else f"test_{family}_e2e",
            callspec=SimpleNamespace(params={"case_name": case_name}),
            path=Path(f"families/{family}/tests/test_e2e.py"),
        )

    def _request(models: tuple[str, ...], testcases: tuple[str, ...], items: list):
        options = {
            "--e2e-model": models,
            "--e2e-testcase": testcases,
            "--e2e-models-file": None,
        }
        return SimpleNamespace(
            config=SimpleNamespace(getoption=lambda key: options[key]),
            session=SimpleNamespace(items=items),
        )

    items = [
        _item("nanbeige", "nanbeige4.3-3b"),
        _item("llama", "llama3-case"),
        _item("qwen", "qwen-case"),
    ]

    # Unknown testcase fails cleanly.
    with pytest.raises(pytest.fail.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request((), ("unknown-case",), items),
        )

    # Excluded family's testcase must FAIL even when multiple --e2e-model values are given.
    with pytest.raises(pytest.fail.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(("nanbeige,llama",), ("qwen-case",), items),
        )

    # Testcase belonging to another INCLUDED family skips cleanly without reading sibling modules.
    with pytest.raises(pytest.skip.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(("nanbeige,llama",), ("llama3-case",), items),
        )

    # Testcase selected by name alone (no --e2e-model) skips Nanbeige cleanly.
    with pytest.raises(pytest.skip.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request((), ("llama3-case",), items),
        )

    # Matching model and testcase passes without skipping or failing.
    test_e2e._require_selected(
        "nanbeige4.3-3b",
        _request(("nanbeige,llama",), ("nanbeige4.3-3b",), items),
    )


def test_e2e_testcase_selection_matches_sibling_manifest_aliases(tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace

    from families.nanbeige.tests import test_e2e

    other_tests = tmp_path / "families" / "other_family" / "tests"
    manifests_dir = other_tests / "manifests"
    manifests_dir.mkdir(parents=True)
    (manifests_dir / "other-alias.json").write_text(
        json.dumps(
            {
                "family": "other_family",
                "name": "other-alias",
                "testcases": [{"name": "other-alias-case"}],
            }
        ),
        encoding="utf-8",
    )

    items = [
        SimpleNamespace(
            originalname="test_e2e",
            callspec=SimpleNamespace(params={"case_name": "nanbeige4.3-3b"}),
            path=Path("families/nanbeige/tests/test_e2e.py"),
        ),
        SimpleNamespace(
            originalname="test_e2e",
            callspec=SimpleNamespace(params={"case_name": "other-alias-case"}),
            path=other_tests / "test_e2e.py",
        ),
    ]

    def _request(models: tuple[str, ...], testcases: tuple[str, ...]):
        options = {
            "--e2e-model": models,
            "--e2e-testcase": testcases,
            "--e2e-models-file": None,
        }
        return SimpleNamespace(
            config=SimpleNamespace(getoption=lambda key: options[key]),
            session=SimpleNamespace(items=items),
        )

    # Sibling manifest alias selected via --e2e-model skips Nanbeige cleanly.
    with pytest.raises(pytest.skip.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(("nanbeige,other-alias",), ("other-alias-case",)),
        )

    # Unrelated alias fails cleanly instead of treating the sibling testcase as selected.
    with pytest.raises(pytest.fail.Exception):
        test_e2e._require_selected(
            "nanbeige4.3-3b",
            _request(("nanbeige,wrong-alias",), ("other-alias-case",)),
        )


def test_resolve_checkpoint_skips_incomplete_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    from families.nanbeige.tests import test_e2e

    repo_dir = "models--" + test_e2e.MANIFEST["hf_id"].replace("/", "--")
    rev = test_e2e.MANIFEST["hf_revision"]

    partial_hub = tmp_path / "partial_hub"
    partial_snap = partial_hub / repo_dir / "snapshots" / rev
    partial_snap.mkdir(parents=True)
    (partial_snap / "config.json").write_text("{}", encoding="utf-8")
    (partial_snap / "tokenizer.json").write_text("{}", encoding="utf-8")

    complete_home = tmp_path / "complete_home"
    complete_snap = complete_home / "hub" / repo_dir / "snapshots" / rev
    complete_snap.mkdir(parents=True)
    (complete_snap / "config.json").write_text("{}", encoding="utf-8")
    (complete_snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    (complete_snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (complete_snap / "model-00001-of-00002.safetensors").write_bytes(b"")

    monkeypatch.setenv("HF_HUB_CACHE", str(partial_hub))
    monkeypatch.setenv("HF_HOME", str(complete_home))
    assert test_e2e._resolve_checkpoint() == complete_snap

    # Also skip an indexed snapshot with unhashable non-string values in weight_map.
    (partial_snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": ["model-00001-of-00002.safetensors"]}}),
        encoding="utf-8",
    )
    assert test_e2e._resolve_checkpoint() == complete_snap

    # Also skip an indexed snapshot that is missing a referenced shard.
    (partial_snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "w1": "model-00001-of-00002.safetensors",
                    "w2": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    (partial_snap / "model-00001-of-00002.safetensors").write_bytes(b"")
    assert test_e2e._resolve_checkpoint() == complete_snap

    # Incomplete fallback returned by snapshot_download must also be rejected.
    import huggingface_hub

    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_home"))
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **_kwargs: str(partial_snap),
    )
    with pytest.raises(FileNotFoundError, match="Incomplete Nanbeige snapshot"):
        test_e2e._resolve_checkpoint()


def test_cli_binary_resolves_relative_trt_binary_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from families.nanbeige.tests import test_e2e

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRTMC_BINARY", "./trtmc")
    resolved = test_e2e._cli_binary(tmp_path / "build")
    assert resolved.is_absolute()
    assert resolved == (tmp_path / "trtmc").resolve()


def test_reference_padding_logits_mask_excludes_unused_rows() -> None:
    import numpy as np

    from families.nanbeige.tests import test_e2e

    scores = np.array([[1.0, 4.5, 2.0, 999.0, 1000.0]], dtype=np.float32)
    masked = test_e2e._mask_padding_logits(scores.copy(), tokenizer_vocab_size=3)
    assert int(np.argmax(masked[0])) == 1
    assert masked[0, 3] == float("-inf")
    assert masked[0, 4] == float("-inf")

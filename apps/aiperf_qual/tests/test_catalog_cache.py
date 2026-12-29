# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cache invalidation, isolation, and monkeypatch-safety tests for catalog and config loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tensorrt_model_connect import family_cli
import trtmc_benchmark.catalog as catalog_mod
from trtmc_aiperf_qual import config, models, selection


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sample_manifest(
    name: str,
    *,
    family: str = "alpha",
    task: str = "text_generation",
    precision: str = "fp16",
    hf_id: str = "org/model-a",
) -> dict[str, Any]:
    return {
        "name": name,
        "bundle": f"{name}.bundle",
        "family": family,
        "task": task,
        "precision": precision,
        "hf_id": hf_id,
        "testcases": [{"name": "case0", "prompt": "hello"}],
    }


def _sample_cli(default_tp: int = 1) -> dict[str, Any]:
    return {
        "version": 1,
        "commands": [
            {
                "name": "build",
                "executor": "python",
                "handler": "model:build",
                "arguments": [
                    {"name": "model", "type": "string", "flags": ["--model"], "required": True},
                    {"name": "output", "type": "path", "flags": ["--output"], "required": True},
                    {
                        "name": "task",
                        "type": "string",
                        "flags": ["--task"],
                        "choices": ["text_generation"],
                        "default": "text_generation",
                    },
                    {
                        "name": "precision",
                        "type": "string",
                        "flags": ["--precision"],
                        "choices": ["fp16", "bf16"],
                        "default": "fp16",
                    },
                    {
                        "name": "tensor_parallel_size",
                        "type": "int",
                        "flags": ["--tp"],
                        "default": default_tp,
                    },
                ],
            }
        ],
    }


def test_manifest_entries_caches_and_invalidates_on_manifest_and_cli_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    families_root = repo / "families"
    manifest_a = families_root / "alpha" / "tests" / "manifests" / "alpha-fp16.json"
    cli_path = families_root / "alpha" / "cli.json"
    _write_json(manifest_a, _sample_manifest("alpha-fp16", precision="fp16", hf_id="org/model-a"))
    _write_json(cli_path, _sample_cli(default_tp=1))
    monkeypatch.setattr(family_cli, "_root", lambda: families_root)

    first = models.manifest_entries(repo)
    second = models.manifest_entries(repo)
    assert first is second
    assert [(e.name, e.precision, e.hf_id, e.status) for e in first] == [
        ("alpha-fp16", "fp16", "org/model-a", "ready")
    ]

    # Same-length rapid overwrite inside the coarse timestamp window must still invalidate.
    _write_json(manifest_a, _sample_manifest("alpha-fp16", precision="bf16", hf_id="org/model-b"))
    updated = models.manifest_entries(repo)
    assert updated is not first
    assert [(e.name, e.precision, e.hf_id, e.status) for e in updated] == [
        ("alpha-fp16", "bf16", "org/model-b", "ready")
    ]

    # Adding and removing manifests must invalidate the cached tuple.
    manifest_b = families_root / "alpha" / "tests" / "manifests" / "alpha-extra.json"
    _write_json(manifest_b, _sample_manifest("alpha-extra", precision="fp16", hf_id="org/model-c"))
    with_extra = models.manifest_entries(repo)
    assert [e.name for e in with_extra] == ["alpha-extra", "alpha-fp16"]

    manifest_b.unlink()
    after_delete = models.manifest_entries(repo)
    assert [e.name for e in after_delete] == ["alpha-fp16"]

    # Editing cli.json (changing default TP 1 -> 2) must invalidate and flip ready -> distributed.
    _write_json(cli_path, _sample_cli(default_tp=2))
    distributed = models.manifest_entries(repo)
    assert [(e.name, e.status) for e in distributed] == [("alpha-fp16", "distributed")]


def test_manifest_entries_invalidates_separate_cli_root_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    families_root = repo / "families"
    cli_root = tmp_path / "cli_families"
    manifest = families_root / "wrapper" / "tests" / "manifests" / "beta-fp16.json"
    cli_path = cli_root / "beta" / "cli.json"
    _write_json(manifest, _sample_manifest("beta-fp16", family="beta"))
    _write_json(cli_path, _sample_cli(default_tp=1))
    monkeypatch.setattr(family_cli, "_root", lambda: cli_root)

    first = models.manifest_entries(repo)
    assert [(e.name, e.status) for e in first] == [("beta-fp16", "ready")]

    _write_json(cli_path, _sample_cli(default_tp=2))
    second = models.manifest_entries(repo)
    assert [(e.name, e.status) for e in second] == [("beta-fp16", "distributed")]


def test_manifest_entries_bypasses_cache_when_catalog_or_cli_monkeypatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    families_root = repo / "families"
    _write_json(
        families_root / "alpha" / "tests" / "manifests" / "alpha-fp16.json",
        _sample_manifest("alpha-fp16"),
    )
    _write_json(families_root / "alpha" / "cli.json", _sample_cli(default_tp=1))
    monkeypatch.setattr(family_cli, "_root", lambda: families_root)

    warm = models.manifest_entries(repo)
    assert len(warm) == 1

    calls: list[Path] = []

    class FakeCatalog:
        def __init__(self, root: Path) -> None:
            calls.append(root)

        def entries(self) -> tuple[Any, ...]:
            return ()

    monkeypatch.setattr(catalog_mod, "ManifestCatalog", FakeCatalog)
    assert models.manifest_entries(repo) == ()
    assert calls == [families_root]

    monkeypatch.undo()
    monkeypatch.setattr(family_cli, "_root", lambda: families_root)
    cli_calls: list[str] = []

    def fake_load_family_cli(family: str) -> dict[str, Any]:
        cli_calls.append(family)
        return _sample_cli(default_tp=2)

    monkeypatch.setattr(family_cli, "load_family_cli", fake_load_family_cli)
    entries = models.manifest_entries(repo)
    assert cli_calls == ["alpha", "alpha"]
    assert [(e.name, e.status) for e in entries] == [("alpha-fp16", "distributed")]


def test_yaml_and_json_caches_invalidate_on_same_length_edit_and_isolate_copies(
    tmp_path: Path,
) -> None:
    cfg_root = tmp_path / "config"
    (cfg_root / "models").mkdir(parents=True)
    profile_path = cfg_root / "models" / "demo.yaml"
    profile_path.write_text("request:\n  max_tokens: 100\n", encoding="utf-8")

    raw_first = config.load_yaml_cached(profile_path)
    raw_second = config.load_yaml_cached(profile_path)
    assert raw_first is raw_second

    override = models.profile_override("demo", cfg_root)
    override["request"]["max_tokens"] = 999
    assert models.profile_override("demo", cfg_root)["request"]["max_tokens"] == 100

    # Same-length overwrite must invalidate load_yaml_cached.
    profile_path.write_text("request:\n  max_tokens: 200\n", encoding="utf-8")
    assert models.profile_override("demo", cfg_root)["request"]["max_tokens"] == 200

    # Same-length overwrite must invalidate _load_json_cached.
    json_path = tmp_path / "manifest.json"
    json_path.write_text('{"precision": "fp16"}', encoding="utf-8")
    j1 = models._load_json_cached(json_path)
    j2 = models._load_json_cached(json_path)
    assert j1 is j2
    json_path.write_text('{"precision": "bf16"}', encoding="utf-8")
    assert models._load_json_cached(json_path)["precision"] == "bf16"


def test_selection_catalog_honors_monkeypatched_resolve_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    families_root = repo / "families"
    _write_json(
        families_root / "imgfam" / "tests" / "manifests" / "img-fp16.json",
        {
            "name": "img-fp16",
            "bundle": "img-fp16.bundle",
            "family": "imgfam",
            "task": "text_to_image",
            "precision": "fp16",
            "hf_id": "org/img",
            "testcases": [{"name": "case0", "prompt": "a cat"}],
        },
    )
    monkeypatch.setattr(family_cli, "_root", lambda: families_root)

    cfg_root = tmp_path / "config"
    cfg_root.mkdir()
    (cfg_root / "tasks.yaml").write_text("tasks:\n  text_to_image: {}\n", encoding="utf-8")
    (cfg_root / "exclusions.yaml").write_text("exclude: []\n", encoding="utf-8")

    seen: list[str] = []

    def fake_resolve_model(profile: str, env: Any, root: Path = config.CONFIG_ROOT) -> dict[str, Any]:
        seen.append(profile)
        return {
            "operation": "generate_image",
            "catalog_request": {
                "seed": 42,
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
                "height": 512,
                "width": 512,
            },
        }

    monkeypatch.setattr(models, "resolve_model", fake_resolve_model)
    profiles = selection.catalog(repo, cfg_root)
    assert seen == ["img-fp16"]
    assert len(profiles) == 1
    assert profiles[0].name == "img-fp16"


def test_resolve_model_isolates_cached_tasks_and_rejects_unhashable_absolute_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    families_root = repo / "families"
    _write_json(
        families_root / "alpha" / "tests" / "manifests" / "alpha-fp16.json",
        _sample_manifest("alpha-fp16"),
    )
    _write_json(families_root / "alpha" / "cli.json", _sample_cli(default_tp=1))
    monkeypatch.setattr(family_cli, "_root", lambda: families_root)

    cfg_root = tmp_path / "config"
    (cfg_root / "models").mkdir(parents=True)
    (cfg_root / "tasks.yaml").write_text(
        "defaults:\n"
        "  performance:\n"
        "    suite: catalog\n"
        "    margin_percent: 5\n"
        "    measurement:\n"
        "      settle_s: 0\n"
        "      warmup: 1\n"
        "      requests: 3\n"
        "      runs: 3\n"
        "tasks:\n"
        "  text_generation:\n"
        "    absolute: [toy]\n"
        "benchmarks:\n"
        "  toy:\n"
        "    suite: toy\n"
        "    gate: {max_drop: 0.01}\n",
        encoding="utf-8",
    )
    env = config.Environment({"repo": str(repo)})

    first = models.resolve_model("alpha-fp16", env, cfg_root)
    first["absolute"][0]["gate"]["max_drop"] = 999.0
    first["performance"]["margin_percent"] = 999

    second = models.resolve_model("alpha-fp16", env, cfg_root)
    assert second["absolute"][0]["gate"]["max_drop"] == 0.01
    assert second["performance"]["margin_percent"] == 5

    (cfg_root / "models" / "alpha-fp16.yaml").write_text(
        "absolute:\n  - name: [bad]\n", encoding="utf-8"
    )
    with pytest.raises(config.ConfigError, match="unknown absolute-accuracy benchmark"):
        models.resolve_model("alpha-fp16", env, cfg_root)

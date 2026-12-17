# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for isolated Community GPU family planning and orchestration."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import community_gpu_ci
from tools.ci.process import CiError
from tools.staged_hf_dependencies import ENVIRONMENT_KEY, staged_hf_dependency_path


def _family(repository: Path, name: str, manifests: list[dict[str, object]]) -> Path:
    """Create the physical files required by one family-owned GPU plan."""
    root = repository / "families" / name
    (root / "tests/manifests").mkdir(parents=True)
    (root / "model.py").write_text("# model\n", encoding="utf-8")
    (root / "tests/test_e2e.py").write_text("# e2e\n", encoding="utf-8")
    for index, manifest in enumerate(manifests):
        (root / f"tests/manifests/{index}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_shared_gpu_plan_includes_direct_and_new_families() -> None:
    """Shared changes retain smoke coverage and every directly affected owner."""
    selected = community_gpu_ci.selected_families(
        "all",
        '["bert","gpt2","llama"]',
        '["llama"]',
        '["new_family"]',
    )

    assert selected == tuple(
        sorted((*community_gpu_ci.SHARED_SMOKE_FAMILIES, "llama", "new_family"))
    )


@pytest.mark.parametrize(
    ("scope", "families", "direct", "added"),
    [
        ("docs", "[]", "[]", "[]"),
        ("families", "[]", "[]", "[]"),
        ("families", '["bert"]', '["bert"]', '["new_family"]'),
        ("families", '["bert"]', "[]", "[]"),
        ("all", '["bert"]', '["bert"]', '["bert"]'),
        ("all", '["bert"]', '["gpt2"]', "[]"),
        ("all", '["not-valid"]', "[]", "[]"),
        ("all", '["gpt2","bert"]', "[]", "[]"),
    ],
)
def test_gpu_plan_rejects_malformed_or_inconsistent_selection(
    scope: str,
    families: str,
    direct: str,
    added: str,
) -> None:
    """Selection crossing into the isolated runner stays fail closed."""
    with pytest.raises(CiError):
        community_gpu_ci.selected_families(scope, families, direct, added)


def test_family_plan_selects_only_explicit_premerge_cases(tmp_path: Path) -> None:
    """The runner passes explicit case names and immutable checkpoint inputs."""
    root = _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "hf_id": "example/alpha",
                "hf_revision": "a" * 40,
                "hf_dependencies": [{"repo_id": "example/reference", "revision": "b" * 40}],
                "reference_environment": "isolated",
                "testcases": [
                    {"name": "alpha-smoke", "premerge": True},
                    {"name": "alpha-nightly", "premerge": False},
                ],
            },
            {
                "family": "alpha",
                "testcases": [{"name": "alpha-local", "premerge": True}],
            },
        ],
    )
    (root / "tests/reference-source.json").write_text(
        json.dumps({"repository": "example/publisher", "revision": "c" * 40})
    )

    plan = community_gpu_ci.family_plan(tmp_path, "alpha")

    assert plan.family == "alpha"
    assert plan.testcases == ("alpha-local", "alpha-smoke")
    assert plan.checkpoints == (("example/alpha", "a" * 40),)
    assert plan.dependencies == (("example/reference", "b" * 40),)
    assert plan.stage_reference_source


@pytest.mark.parametrize("opt_in", [False, True])
def test_reference_source_preserves_provisioned_checkout(tmp_path: Path, opt_in: bool) -> None:
    plan = community_gpu_ci.FamilyPlan("alpha", ("alpha-smoke",), (), stage_reference_source=opt_in)
    supplied = tmp_path / "existing-checkout"
    env = {"TRTMC_REFERENCE_SOURCE_DIR": str(supplied)} if opt_in else {}
    destination = tmp_path / "reference-sources"
    assert community_gpu_ci._stage_reference_source(tmp_path, plan, destination, env) == {}
    assert not destination.exists()


def test_nonpremerge_checkpoint_config_is_ignored_when_hf_id_is_present(tmp_path: Path) -> None:
    _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "hf_id": "example/alpha",
                "testcases": [{"name": "alpha-smoke", "premerge": True}],
            },
            {
                "family": "alpha",
                "hf_id": "example/alpha-nightly",
                "checkpoint_config": {"safetensors_file": "weights/model.safetensors"},
                "testcases": [{"name": "alpha-nightly", "premerge": False}],
            },
        ],
    )

    plan = community_gpu_ci.family_plan(tmp_path, "alpha")

    assert plan.testcases == ("alpha-smoke",)
    assert plan.checkpoints == (("example/alpha", None),)
    assert not plan.checkpoint_config_files


def test_checkpoint_config_without_hf_id_is_rejected(tmp_path: Path) -> None:
    _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "checkpoint_config": {"safetensors_file": "weights/model.safetensors"},
                "testcases": [{"name": "alpha-smoke", "premerge": True}],
            }
        ],
    )

    with pytest.raises(CiError, match="checkpoint_config requires hf_id"):
        community_gpu_ci.family_plan(tmp_path, "alpha")


def test_shared_staging_requires_checkpoint_metadata(tmp_path: Path, monkeypatch) -> None:
    _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "hf_id": "example/alpha",
                "testcases": [{"name": "alpha-smoke", "premerge": True}],
            }
        ],
    )
    revision_value = "a" * 40
    snapshot = tmp_path / revision_value
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")

    class FakeApi:
        def model_info(self, _repo_id, revision=None):
            assert revision is None
            return SimpleNamespace(sha=revision_value)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=FakeApi, snapshot_download=lambda **_kwargs: str(snapshot)),
    )
    plan = community_gpu_ci.family_plan(tmp_path, "alpha")
    assert not plan.checkpoint_config_files
    cache_dir = tmp_path / "cache"
    staged = community_gpu_ci._resolve_checkpoint_snapshots((plan,), cache_dir)
    assert staged[0]["path"] == str(snapshot)
    prepared = community_gpu_ci._stage_checkpoints((plan,), staged)
    assert prepared[0]["path"] == str(snapshot)
    (snapshot / "config.json").unlink()
    with pytest.raises(CiError, match="no declared family config source"):
        community_gpu_ci._stage_checkpoints((plan,), staged)
    revision_value = "b" * 40
    with pytest.raises(CiError, match="revision changed"):
        community_gpu_ci._resolve_checkpoint_snapshots((plan,), cache_dir)


def test_shared_staging_accepts_config_in_pinned_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    plan = community_gpu_ci.FamilyPlan("alpha", ("alpha-smoke",), (("example/alpha", "a" * 40),))
    staged = (
        {
            "family": "alpha",
            "repo_id": "example/alpha",
            "requested_revision": "a" * 40,
            "resolved_revision": "a" * 40,
            "path": str(snapshot),
        },
    )

    result = community_gpu_ci._stage_checkpoints((plan,), staged)

    assert result[0]["path"] == str(snapshot)
    assert (Path(result[0]["path"]) / "config.json").is_file()


def test_shared_staging_requires_declared_family_config_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "hf_id": "example/alpha",
                "checkpoint_config": {
                    "safetensors_file": "weights/model.safetensors",
                    "metadata_key": "config",
                },
                "testcases": [{"name": "alpha", "premerge": True}],
            }
        ],
    )
    revision = "a" * 40
    snapshot = tmp_path / revision
    weights = snapshot / "weights"
    weights.mkdir(parents=True)

    class FakeApi:
        def model_info(self, _repo_id: str, revision: str | None):
            assert revision is None
            return SimpleNamespace(sha="a" * 40)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=FakeApi, snapshot_download=lambda **_kwargs: str(snapshot)),
    )
    plan = community_gpu_ci.family_plan(tmp_path, "alpha")
    assert plan.checkpoint_config_files == (("example/alpha", None, "weights/model.safetensors"),)
    cache_dir = tmp_path / "hf" / "hub"
    staged = community_gpu_ci._resolve_checkpoint_snapshots((plan,), cache_dir)
    with pytest.raises(CiError, match="no declared family config source"):
        community_gpu_ci._stage_checkpoints((plan,), staged)

    config = {"architectures": ["TestModel"]}
    header = json.dumps(
        {
            "__metadata__": {"config": json.dumps(config)},
            "weight": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
        }
    ).encode()
    (weights / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    first = community_gpu_ci._stage_checkpoints((plan,), staged)[0]
    second = community_gpu_ci._stage_checkpoints((plan,), staged)[0]

    first_path = Path(first["path"])
    second_path = Path(second["path"])
    assert first_path == second_path == snapshot
    assert (first_path / "weights/model.safetensors").resolve() == (
        weights / "model.safetensors"
    ).resolve()
    assert json.loads((weights / "model.safetensors").read_bytes()[8:])["__metadata__"][
        "config"
    ] == json.dumps(config)
    assert first["resolved_revision"] == second["resolved_revision"] == "a" * 40
    assert not (snapshot / "config.json").exists()


def test_generic_family_staging_and_environment_contract(tmp_path: Path) -> None:
    _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "hf_id": "example/alpha",
                "testcases": [{"name": "alpha-smoke", "premerge": True}],
            }
        ],
    )
    revision = "a" * 40
    snapshot = tmp_path / revision
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    plan = community_gpu_ci.family_plan(tmp_path, "alpha")
    staged = (
        {
            "family": "alpha",
            "repo_id": "example/alpha",
            "requested_revision": None,
            "resolved_revision": revision,
            "path": str(snapshot),
        },
    )
    checkpoint_env, cache_dir = community_gpu_ci._resolve_checkpoint_cache(
        {
            "HF_HOME": str(tmp_path / "hf"),
            "HF_HUB_CACHE": str(tmp_path / "shared-cache"),
            "TRTMC_ALPHA_MODEL_DIR": str(tmp_path / "inherited"),
            "HF_TOKEN": "credential",
        }
    )

    prepared = community_gpu_ci._stage_checkpoints((plan,), staged)
    e2e_env = community_gpu_ci._checkpoint_environment(
        plan.family,
        checkpoint_env,
        {"TRTMC_ALPHA_MODEL_DIR": prepared[0]["path"]},
    )

    assert checkpoint_env["HF_HUB_CACHE"] == str((tmp_path / "shared-cache").resolve())
    assert e2e_env["TRTMC_ALPHA_MODEL_DIR"] == prepared[0]["path"]
    assert "HF_TOKEN" not in e2e_env
    assert Path(e2e_env["TRTMC_ALPHA_MODEL_DIR"], "config.json").is_file()
    assert prepared[0]["resolved_revision"] == revision
    assert Path(prepared[0]["path"]) == snapshot


def test_checkpoint_environment_removes_only_the_selected_model_directory() -> None:
    environment = {
        "HF_HOME": "/cache",
        "HF_TOKEN": "staging-token",
        "HUGGING_FACE_HUB_TOKEN": "legacy-staging-token",
        "HF_TOKEN_PATH": "/credentialed/token",
        "TRTMC_ALPHA_MODEL_DIR": "/unverified-alpha",
        "TRTMC_BETA_MODEL_DIR": "/beta",
    }

    result = community_gpu_ci._checkpoint_environment(
        "alpha", environment, {"TRTMC_ALPHA_MODEL_DIR": "/staged-alpha"}
    )

    assert result == {
        "HF_HOME": "/cache",
        "TRTMC_ALPHA_MODEL_DIR": "/staged-alpha",
        "TRTMC_BETA_MODEL_DIR": "/beta",
    }
    assert environment["TRTMC_ALPHA_MODEL_DIR"] == "/unverified-alpha"
    assert environment["HF_TOKEN"] == "staging-token"
    assert environment["HUGGING_FACE_HUB_TOKEN"] == "legacy-staging-token"
    assert environment["HF_TOKEN_PATH"] == "/credentialed/token"


def test_external_assets_do_not_override_the_staged_checkpoint() -> None:
    result = community_gpu_ci._checkpoint_environment(
        "timm_xcit",
        {
            "TRTMC_TIMM_XCIT_MODEL_DIR": "/unverified-checkpoint",
            "TRTMC_TIMM_XCIT_EXTERNAL_FILES_DIR": "/untrusted-assets",
        },
        {"TRTMC_TIMM_XCIT_EXTERNAL_FILES_DIR": "/staged-assets"},
    )

    assert "TRTMC_TIMM_XCIT_MODEL_DIR" not in result
    assert result["TRTMC_TIMM_XCIT_EXTERNAL_FILES_DIR"] == "/staged-assets"


def test_local_checkpoint_override_is_rejected_for_managed_gpu_runs() -> None:
    with pytest.raises(
        community_gpu_ci.CiError,
        match="TRTMC_ALPHA_MODEL_DIR is unsupported by managed Community GPU CI",
    ):
        community_gpu_ci._reject_local_checkpoint_overrides(
            ("alpha",), {"TRTMC_ALPHA_MODEL_DIR": "/local-checkpoint"}
        )

    community_gpu_ci._reject_local_checkpoint_overrides(
        ("alpha",), {"TRTMC_BETA_MODEL_DIR": "/other-family"}
    )


def test_namespaced_checkpoint_alias_is_rejected_and_removed() -> None:
    family = "alpha_beta"
    alias = "TRTMC_ALPHA_ALPHA_BETA_MODEL_DIR"
    canonical = "TRTMC_ALPHA_BETA_MODEL_DIR"
    with pytest.raises(community_gpu_ci.CiError, match=f"{alias} is unsupported"):
        community_gpu_ci._reject_local_checkpoint_overrides(
            (family,), {alias: "/local-checkpoint"}
        )

    environment = community_gpu_ci._checkpoint_environment(
        family,
        {alias: "/local-checkpoint", "HF_TOKEN": "secret"},
        {canonical: "/staged-checkpoint"},
    )
    assert alias not in environment
    assert environment[canonical] == "/staged-checkpoint"


def test_staged_hf_dependency_requires_and_returns_its_immutable_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / ("a" * 40)
    snapshot.mkdir()
    environment = {
        ENVIRONMENT_KEY: json.dumps(
            [
                {
                    "repo_id": "example/asr",
                    "resolved_revision": "a" * 40,
                    "path": str(snapshot),
                }
            ]
        )
    }

    assert staged_hf_dependency_path("example/asr", None, environment) == snapshot
    assert staged_hf_dependency_path("example/other", None, environment) is None


def test_credentialed_staging_does_not_handoff_missing_checkpoint_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "hf_id": "example/alpha",
                "testcases": [{"name": "alpha-smoke", "premerge": True}],
            }
        ],
    )
    revision = "a" * 40
    snapshot = tmp_path / revision
    snapshot.mkdir()

    class FakeApi:
        def model_info(self, _repo_id: str, revision: str | None):
            assert revision is None
            return SimpleNamespace(sha="a" * 40)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=FakeApi, snapshot_download=lambda **_kwargs: str(snapshot)),
    )
    handoff = {}
    monkeypatch.setattr(community_gpu_ci.os, "execve", lambda _exe, _args, env: handoff.update(env))
    env = {
        "TRTMC_GPU_SCOPE": "families",
        "TRTMC_GPU_FAMILIES": '["alpha"]',
        "TRTMC_GPU_DIRECT_FAMILIES": '["alpha"]',
        "TRTMC_GPU_ADDED_FAMILIES": "[]",
        "HF_HOME": str(tmp_path / "hf"),
        "HF_TOKEN": "credential",
    }

    community_gpu_ci._stage_and_reexec(tmp_path, env)

    assert handoff[community_gpu_ci._STAGED_FAMILIES_ENV] == "[]"
    assert handoff["TRTMC_GPU_STAGED_CHECKPOINTS"] == "[]"


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"HF_HOME": "/hf-home", "HF_HUB_CACHE": "/hub-cache"}, Path("/hub-cache")),
        ({"HF_HOME": "/hf-home"}, Path("/hf-home") / "hub"),
    ],
)
def test_checkpoint_cache_matches_staging_and_offline_lookup(
    environment: dict[str, str], expected: Path
) -> None:
    checkpoint_env, cache_dir = community_gpu_ci._resolve_checkpoint_cache(environment)

    assert cache_dir == expected.resolve()
    assert checkpoint_env["HF_HUB_CACHE"] == str(cache_dir)
    assert checkpoint_env["HF_HOME"] == environment["HF_HOME"]


@pytest.mark.parametrize(
    "manifests",
    [
        [{"family": "alpha", "testcases": [{"name": "nightly"}]}],
        [
            {
                "family": "alpha",
                "testcases": [
                    {"name": "duplicate", "premerge": True},
                    {"name": "duplicate", "premerge": True},
                ],
            }
        ],
    ],
)
def test_family_plan_rejects_missing_or_duplicate_premerge_cases(
    tmp_path: Path,
    manifests: list[dict[str, object]],
) -> None:
    """No selected family can pass without one unambiguous executed case."""
    _family(tmp_path, "alpha", manifests)

    with pytest.raises(CiError):
        community_gpu_ci.family_plan(tmp_path, "alpha")


@pytest.mark.parametrize(
    "missing", [None, "libtrtmc_runtime.so", "libtrtmc_c.so", "libtrtmc_c.so.1"]
)
def test_runtime_root_requires_and_links_native_artifacts(
    tmp_path: Path, missing: str | None
) -> None:
    """The E2E runtime tree contains core, backend, and the selected family DSO."""
    build = tmp_path / "build"
    build.mkdir()
    plan = community_gpu_ci.FamilyPlan("alpha", ("alpha-smoke",), ())
    required = (
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        "libtrtmc_model_alpha.so",
    )
    for name in required:
        if name != missing:
            (build / name).write_bytes(b"native")

    if missing:
        with pytest.raises(CiError, match=missing):
            community_gpu_ci._runtime_root(build, plan)
        return

    runtime = community_gpu_ci._runtime_root(build, plan)

    assert all((runtime / name).is_symlink() for name in required)


@pytest.mark.parametrize("state", ["python", "native", "missing_declaration", "missing_adapter"])
def test_runtime_root_preserves_only_selected_family_cli(tmp_path: Path, state: str) -> None:
    build = tmp_path / "build"
    build.mkdir()
    plan = community_gpu_ci.FamilyPlan("alpha", ("alpha-smoke",), ())
    for name in (
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        "libtrtmc_model_alpha.so",
        "libtrtmc_cli_beta.so",
    ):
        (build / name).write_bytes(b"native")
    source = tmp_path / "families/alpha/cli.json"
    source.parent.mkdir(parents=True)
    executor = "native" if state in {"native", "missing_adapter"} else "python"
    source.write_text(json.dumps({"version": 1, "commands": [{"executor": executor}]}))
    if state == "native":
        (build / "libtrtmc_cli_alpha.so").write_bytes(b"adapter")
    for family in ("alpha", "beta"):
        if family == "alpha" and state == "missing_declaration":
            continue
        declaration = build / "families" / family / "cli.json"
        declaration.parent.mkdir(parents=True)
        declaration.write_bytes(source.read_bytes())
    if state.startswith("missing_"):
        message = (
            "no CLI declaration for alpha"
            if state == "missing_declaration"
            else "libtrtmc_cli_alpha.so"
        )
        with pytest.raises(CiError, match=message):
            community_gpu_ci._runtime_root(build, plan, tmp_path)
        return
    runtime = community_gpu_ci._runtime_root(build, plan, tmp_path)
    assert (runtime / "families/alpha/cli.json").read_bytes() == source.read_bytes()
    assert not (runtime / "families/beta").exists()
    assert (runtime / "libtrtmc_cli_alpha.so").is_file() == (state == "native")
    assert not (runtime / "libtrtmc_cli_beta.so").exists()


@pytest.mark.parametrize("metadata_name", ["config.json", "model_index.json", "modular_model_index.json"])
def test_checkpoint_staging_verifies_the_resolved_revision(
    metadata_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A moving or incomplete checkpoint cannot enter offline E2E execution."""
    revision = "a" * 40
    snapshot = tmp_path / revision
    snapshot.mkdir()
    metadata = snapshot / metadata_name
    metadata.write_text("{}\n", encoding="utf-8")
    calls: list[tuple[str, str | None, Path]] = []

    class FakeApi:
        """Return one immutable revision for the requested model."""

        def model_info(self, _repo_id: str, revision: str | None):
            assert revision in (None, "a" * 40)
            return SimpleNamespace(sha=revision_value)

    def download(*, repo_id: str, revision: str | None, cache_dir: Path) -> str:
        calls.append((repo_id, revision, cache_dir))
        return str(snapshot)

    revision_value = revision
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=FakeApi, snapshot_download=download),
    )
    plan = community_gpu_ci.FamilyPlan(
        "alpha",
        ("alpha-smoke",),
        (("example/alpha", None),),
    )

    cache_dir = tmp_path / "cache"
    staged = community_gpu_ci._resolve_checkpoint_snapshots((plan,), cache_dir)
    community_gpu_ci._stage_checkpoints((plan,), staged)

    assert calls == [("example/alpha", None, tmp_path / "cache")]

    metadata.unlink()
    (snapshot / "modeling_reference.py").write_text("# reference module\n", encoding="utf-8")
    with pytest.raises(CiError, match="no declared family config source"):
        community_gpu_ci._stage_checkpoints((plan,), staged)

    dependency = community_gpu_ci.FamilyPlan(
        "alpha", ("alpha-smoke",), (), dependencies=(("example/reference", revision),)
    )
    dependency_staged = community_gpu_ci._resolve_checkpoint_snapshots((dependency,), cache_dir)
    community_gpu_ci._stage_checkpoints((dependency,), dependency_staged)
    assert calls[-1] == ("example/reference", revision, tmp_path / "cache")
    assert dependency_staged[0]["kind"] == "dependency"
    assert dependency_staged[0]["resolved_revision"] == revision
    assert dependency_staged[0]["path"] == str(snapshot)
    assert community_gpu_ci._stage_dependencies(dependency, dependency_staged) == dependency_staged

    revision_value = "b" * 40
    with pytest.raises(CiError, match="revision changed"):
        community_gpu_ci._resolve_checkpoint_snapshots((plan,), cache_dir)


@pytest.mark.parametrize("metadata_name", ["config.json", "model_index.json", "modular_model_index.json"])
def test_shared_smoke_plans_stage_checkpoint_metadata(
    metadata_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = Path(__file__).resolve().parents[2]
    plans = tuple(
        community_gpu_ci.family_plan(repository, family)
        for family in community_gpu_ci.SHARED_SMOKE_FAMILIES
    )
    assert all(plan.checkpoints for plan in plans)
    cache_dir = tmp_path / "cache"
    snapshots = {}
    for plan in plans:
        for repo_id, revision in plan.checkpoints:
            resolved = revision or "a" * 40
            snapshot = cache_dir / repo_id.replace("/", "--") / resolved
            snapshot.mkdir(parents=True, exist_ok=True)
            (snapshot / metadata_name).write_text("{}\n", encoding="utf-8")
            snapshots[repo_id, revision] = snapshot
    downloaded = set()

    class FakeApi:
        def model_info(self, repo_id: str, revision: str | None):
            return SimpleNamespace(sha=snapshots[repo_id, revision].name)

    def download(*, repo_id: str, revision: str | None, cache_dir: Path) -> str:
        checkpoint = (repo_id, revision)
        assert snapshots[checkpoint].is_relative_to(cache_dir)
        downloaded.add(checkpoint)
        return str(snapshots[checkpoint])

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=FakeApi, snapshot_download=download),
    )
    staged = community_gpu_ci._resolve_checkpoint_snapshots(plans, cache_dir)
    community_gpu_ci._stage_checkpoints(plans, staged)
    assert downloaded == snapshots.keys()


@pytest.mark.parametrize("executor", [None, "python", "native"])
def test_gpu_run_builds_native_contract_before_family_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    executor: str | None,
) -> None:
    """The entrypoint supplies every native path required by E2ERunner."""
    _family(
        tmp_path,
        "alpha",
        [{"family": "alpha", "testcases": [{"name": "alpha-smoke", "premerge": True}]}],
    )
    if executor is not None:
        (tmp_path / "families/alpha/cli.json").write_text(
            json.dumps({"version": 1, "commands": [{"executor": executor}]})
        )
    other = tmp_path / "families/beta/cli.json"
    other.parent.mkdir()
    other.write_text('{"version":1,"commands":[{"executor":"native"}]}')
    build = Path("/tmp") / f"{tmp_path.name}-native-build"
    commands: list[list[str]] = []
    e2e_calls: list[tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]] = []
    staged_families: list[str] = []
    prepared: list[dict[str, str]] = []

    class FakeContext:
        """Record orchestration without requiring CUDA or a compiler."""

        def __init__(self, repository: Path, env: dict[str, str]):
            self.repository = repository
            self.env = env

        def run(self, command, **_kwargs) -> subprocess.CompletedProcess[str]:
            commands.append([str(argument) for argument in command])
            return subprocess.CompletedProcess(command, 0)

    class FakeE2ERunner:
        """Capture the exact family and testcase contract passed by the entrypoint."""

        def __init__(self, context: FakeContext):
            self.context = context

        def _run(self, families: tuple[str, ...], testcases: tuple[str, ...]) -> None:
            assert prepared == [self.context.env]
            e2e_calls.append((self.context.env, families, testcases))

    monkeypatch.setattr(community_gpu_ci, "CiContext", FakeContext)
    monkeypatch.setattr(community_gpu_ci, "E2ERunner", FakeE2ERunner)
    monkeypatch.setattr(
        community_gpu_ci.ReferenceEnvironment,
        "prepare_selected",
        lambda reference: prepared.append(reference.context.env),
    )
    monkeypatch.setattr(community_gpu_ci, "_install_family_requirements", lambda *_args: None)
    monkeypatch.setattr(
        community_gpu_ci,
        "_stage_checkpoints",
        lambda plans, _staged: staged_families.extend(plan.family for plan in plans),
    )
    monkeypatch.setattr(
        community_gpu_ci,
        "_stage_external_files",
        lambda plan, _parent: {f"TRTMC_{plan.family.upper()}_EXTERNAL_FILES_DIR": "/staged-assets"},
    )
    monkeypatch.setattr(
        community_gpu_ci,
        "_runtime_root",
        lambda native_build, _plans, _repository: native_build / "runtime",
    )

    community_gpu_ci.run(
        tmp_path,
        {
            "HF_HOME": str(tmp_path / "hf-home"),
            "HF_HUB_CACHE": str(tmp_path / "shared-hub-cache"),
            "TRTMC_GPU_SCOPE": "families",
            "TRTMC_GPU_FAMILIES": json.dumps(["alpha"]),
            "TRTMC_GPU_DIRECT_FAMILIES": json.dumps(["alpha"]),
            "TRTMC_GPU_ADDED_FAMILIES": "[]",
            "TRTMC_NATIVE_BUILD_DIR": str(build),
            "CMAKE_PREFIX_PATH": "/existing-prefix",
        },
    )

    assert any(command[:2] == ["cmake", "-S"] for command in commands)
    native_builds = [command for command in commands if command[:2] == ["cmake", "--build"]]
    assert "trtmc" in native_builds[0]
    assert "trtmc_backend_trt" in native_builds[0]
    expected_targets = ["trtmc_model_alpha"]
    if executor == "native":
        expected_targets.append("trtmc_cli_alpha")
    else:
        expected_targets = ["trtmc_model_alpha"]
    assert native_builds[1][native_builds[1].index("--target") + 1 :] == expected_targets
    assert len(e2e_calls) == 1
    runtime, families, testcases = e2e_calls[0]
    assert families == ("alpha",)
    assert testcases == ("alpha-smoke",)
    assert runtime["TRTMC_BINARY"] == str(build / "trtmc")
    assert runtime["TRTMC_RUNTIME_ROOT"] == str(build / "runtime")
    assert runtime["TRTMC_NATIVE_BUILD_DIR"] == str(build)
    assert runtime["MODEL"] == "alpha"
    assert runtime["CMAKE_PREFIX_PATH"] == f"{build}{os.pathsep}/existing-prefix"
    assert runtime["HF_HUB_OFFLINE"] == "1"
    assert runtime["HF_HUB_CACHE"] == str((tmp_path / "shared-hub-cache").resolve())
    assert staged_families == ["alpha"]
    assert "TRTMC_ALPHA_MODEL_DIR" not in runtime
    assert runtime["TRTMC_ALPHA_EXTERNAL_FILES_DIR"] == "/staged-assets"


@pytest.mark.parametrize(
    ("staged_families", "failure", "expected_families"),
    [
        pytest.param(None, "bert: E2E failed", ["bert", "gpt2"], id="e2e-failure"),
        pytest.param(
            ["gpt2"],
            "bert: checkpoint staging did not complete",
            ["gpt2"],
            id="checkpoint-staging-failure",
        ),
    ],
)
def test_gpu_run_continues_after_one_family_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    staged_families: list[str] | None,
    failure: str,
    expected_families: list[str],
) -> None:
    """Report each failure after all eligible families have run."""
    for family in ("bert", "gpt2"):
        _family(
            tmp_path,
            family,
            [
                {
                    "family": family,
                    "testcases": [{"name": f"{family}-smoke", "premerge": True}],
                }
            ],
        )
    build = Path("/tmp") / f"{tmp_path.name}-isolated-native-build"
    commands: list[list[str]] = []
    e2e_calls: list[str] = []
    checkpoint_calls: list[str] = []
    checkpoint_resolution_calls: list[str] = []

    class FakeContext:
        def __init__(self, repository: Path, env: dict[str, str]):
            self.repository = repository
            self.env = env

        def run(self, command, **_kwargs) -> subprocess.CompletedProcess[str]:
            commands.append([str(argument) for argument in command])
            return subprocess.CompletedProcess(command, 0)

    class FakeE2ERunner:
        def __init__(self, context: FakeContext):
            self.context = context

        def _run(self, families: tuple[str, ...], _testcases: tuple[str, ...]) -> None:
            family = families[0]
            e2e_calls.append(family)
            assert self.context.env["HF_HUB_OFFLINE"] == "1"
            if family == "bert":
                raise CiError("E2E failed")

    monkeypatch.setattr(community_gpu_ci, "CiContext", FakeContext)
    monkeypatch.setattr(community_gpu_ci, "E2ERunner", FakeE2ERunner)
    monkeypatch.setattr(community_gpu_ci, "_install_family_requirements", lambda *_args: None)

    def resolve_checkpoints(plans, _cache_dir):
        checkpoint_resolution_calls.extend(plan.family for plan in plans)
        return ()

    monkeypatch.setattr(community_gpu_ci, "_resolve_checkpoint_snapshots", resolve_checkpoints)

    def stage_checkpoints(plans, _staged):
        checkpoint_calls.extend(plan.family for plan in plans)

    monkeypatch.setattr(community_gpu_ci, "_stage_checkpoints", stage_checkpoints)
    monkeypatch.setattr(
        community_gpu_ci,
        "_stage_external_files",
        lambda plan, _parent: {f"TRTMC_{plan.family.upper()}_MODEL_DIR": "/staged"},
    )
    monkeypatch.setattr(
        community_gpu_ci,
        "_runtime_root",
        lambda native_build, plan, _repository: native_build / plan.family / "runtime",
    )

    env = {
        "TRTMC_GPU_SCOPE": "families",
        "TRTMC_GPU_FAMILIES": '["bert","gpt2"]',
        "TRTMC_GPU_DIRECT_FAMILIES": '["bert","gpt2"]',
        "TRTMC_GPU_ADDED_FAMILIES": "[]",
        "TRTMC_NATIVE_BUILD_DIR": str(build),
    }
    if staged_families is not None:
        env["TRTMC_GPU_STAGED_FAMILIES"] = json.dumps(staged_families)

    with pytest.raises(CiError, match=failure):
        community_gpu_ci.run(tmp_path, env)

    assert e2e_calls == expected_families
    assert checkpoint_calls == expected_families
    assert checkpoint_resolution_calls == (
        expected_families if staged_families is None else []
    )
    family_builds = [
        command
        for command in commands
        if command[:2] == ["cmake", "--build"]
        and any(argument.startswith("trtmc_model_") for argument in command)
    ]
    assert [command[-1] for command in family_builds] == [
        f"trtmc_model_{family}" for family in expected_families
    ]


def test_brev_wrapper_caches_application_failure_without_retry(tmp_path: Path) -> None:
    """A nonzero remote application is reported once without Brev rerunning it."""
    from tools import brev_exec

    app = tmp_path / "app.sh"
    counter = tmp_path / "counter"
    result_file = tmp_path / "result"
    app.write_text('#!/bin/sh\nprintf run >> "$1"\nexit 17\n', encoding="utf-8")
    app.chmod(0o755)
    marker = "__TRTMC_TEST_EXIT__="
    wrapper = brev_exec.remote_wrapper((str(app), str(counter)), result_file, marker)

    first = subprocess.run(["bash", "-c", wrapper], check=False, capture_output=True, text=True)
    second = subprocess.run(["bash", "-c", wrapper], check=False, capture_output=True, text=True)

    assert first.returncode == 0
    assert second.returncode == 0
    assert first.stdout.endswith(f"{marker}17\n")
    assert second.stdout == f"{marker}17\n"
    assert counter.read_text(encoding="utf-8") == "run"
    assert brev_exec.parse_remote_status(first.stdout.splitlines(), marker) == 17


def test_eagle_vlm_declares_remote_processor_http_dependency() -> None:
    """The official checkpoint processor can import its requests dependency."""
    requirements = (Path(__file__).parents[2] / "families/eagle_vlm/requirements.txt").read_text(
        encoding="utf-8"
    )

    assert "requests==2.32.5" in requirements.splitlines()


def test_external_assets_select_deduplicate_and_reject_conflicts(tmp_path: Path) -> None:
    declaration = {"path": "weights/model.bin", "url": "https://models.example/weights"}
    manifests = [
        {
            "family": "alpha",
            "external_files": [declaration],
            "testcases": [{"name": name, "premerge": True}],
        }
        for name in ("first", "second")
    ]
    root = _family(tmp_path, "alpha", manifests)
    plan = community_gpu_ci.family_plan(tmp_path, "alpha")
    assert plan.external_files == (("weights/model.bin", declaration["url"]),)
    manifests[1]["external_files"] = [{**declaration, "url": "https://models.example/other"}]
    (root / "tests/manifests/1.json").write_text(json.dumps(manifests[1]))
    with pytest.raises(CiError, match="conflicting"):
        community_gpu_ci.family_plan(tmp_path, "alpha")


@pytest.mark.parametrize(
    "declaration",
    [
        {"path": "../escape", "url": "https://models.example/a"},
        {"path": "/absolute", "url": "https://models.example/a"},
        {"path": "a//b", "url": "https://models.example/a"},
        {"path": "weights", "url": "file:///etc/passwd"},
        {"path": "weights", "url": "http://models.example/a"},
        {"path": "weights", "url": "https://user:password@models.example/a"},
        {"path": "weights", "url": "https://models.example/a#fragment"},
    ],
)
def test_external_assets_reject_unsafe_declarations(tmp_path: Path, declaration) -> None:
    _family(
        tmp_path,
        "alpha",
        [
            {
                "family": "alpha",
                "external_files": [declaration],
                "testcases": [{"name": "smoke", "premerge": True}],
            }
        ],
    )
    with pytest.raises(CiError):
        community_gpu_ci.family_plan(tmp_path, "alpha")


@pytest.mark.parametrize("failure", [None, "empty", "download", "redirect"])
def test_external_assets_stage_atomically_without_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
) -> None:
    from io import BytesIO

    class Download(BytesIO):
        def geturl(self):
            return (
                "http://models.example/a" if failure == "redirect" else "https://models.example/a"
            )

    def download(request, *, timeout):
        assert timeout == 120
        assert not request.has_header("Authorization")
        if failure == "download":
            raise OSError("network failure")
        return Download(b"" if failure == "empty" else b"checkpoint")

    monkeypatch.setattr(
        community_gpu_ci.urllib.request,
        "build_opener",
        lambda *_handlers: SimpleNamespace(open=download),
    )
    plan = community_gpu_ci.FamilyPlan(
        "alpha", ("smoke",), (), (("weights/a.bin", "https://models.example/a"),)
    )
    if failure:
        with pytest.raises((OSError, CiError)):
            community_gpu_ci._stage_external_files(plan, tmp_path)
        assert not list(tmp_path.iterdir())
    else:
        env = community_gpu_ci._stage_external_files(plan, tmp_path)
        directory = Path(env["TRTMC_ALPHA_EXTERNAL_FILES_DIR"])
        assert (directory / "weights/a.bin").read_bytes() == b"checkpoint"
        assert not list(directory.rglob("*.part"))


@pytest.mark.parametrize("target", ["http://middle.example/file", "file:///tmp/file"])
def test_external_redirect_rejects_insecure_intermediate_hop(target):
    handler = community_gpu_ci._HttpsRedirectHandler()
    request = community_gpu_ci.urllib.request.Request("https://models.example/start")
    # Even when a later hop would return to HTTPS, reject this hop first.
    with pytest.raises(CiError, match="away from HTTPS"):
        handler.redirect_request(request, None, 302, "Found", {}, target)


def test_external_redirect_preserves_https_mirrors():
    handler = community_gpu_ci._HttpsRedirectHandler()
    request = community_gpu_ci.urllib.request.Request("https://models.example/start")
    redirected = handler.redirect_request(
        request, None, 302, "Found", {}, "https://mirror.example/file"
    )
    assert redirected.full_url == "https://mirror.example/file"


@pytest.mark.parametrize("credential_name", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"])
def test_credentialed_staging_replaces_the_process_before_e2e(
    tmp_path, monkeypatch, credential_name
):
    _family(
        tmp_path,
        "alpha",
        [{"family": "alpha", "testcases": [{"name": "alpha", "premerge": True}]}],
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRTMC_GPU_SCOPE", "families")
    monkeypatch.setenv("TRTMC_GPU_FAMILIES", '["alpha"]')
    monkeypatch.setenv("TRTMC_GPU_DIRECT_FAMILIES", '["alpha"]')
    monkeypatch.setenv("TRTMC_GPU_ADDED_FAMILIES", "[]")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "shared-hub-cache"))
    monkeypatch.setenv(credential_name, str(tmp_path / "token"))
    events = []

    def stage(plans, cache):
        assert plans[0].family == "alpha"
        assert cache == tmp_path / "shared-hub-cache"
        events.append("stage")

    def reexec(executable, argv, env):
        assert executable == sys.executable
        assert argv == [sys.executable, "-m", "tools.community_gpu_ci"]
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
            assert name not in env
        assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        assert json.loads(env["TRTMC_GPU_STAGED_FAMILIES"]) == ["alpha"]
        assert env["HF_HOME"] == str(tmp_path / "hf")
        assert env["HF_HUB_CACHE"] == str((tmp_path / "shared-hub-cache").resolve())
        assert json.loads(env["TRTMC_GPU_STAGED_CHECKPOINTS"]) == []
        events.append("exec")

    def unexpected_run(*_args):
        pytest.fail("credentialed process entered the family runner")

    monkeypatch.setattr(community_gpu_ci, "_resolve_checkpoint_snapshots", stage)
    monkeypatch.setattr(community_gpu_ci.os, "execve", reexec)
    monkeypatch.setattr(community_gpu_ci, "run", unexpected_run)

    assert community_gpu_ci.main() == 0
    assert events == ["stage", "exec"]

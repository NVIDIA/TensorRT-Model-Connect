# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static contract guard for TRTMC_E2E_ARTIFACT_DIR ownership across families."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_KEY = "TRTMC_E2E_ARTIFACT_DIR"
_ENV_KEY_BYTES = ENV_KEY.encode("utf-8")
_ENV_DICT_METHODS = frozenset({"get", "pop", "setdefault"})


def _is_env_key(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == ENV_KEY


def _is_environ_ref(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "environ":
        return True
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _is_getenv_call(func: ast.AST) -> bool:
    if isinstance(func, ast.Name) and func.id == "getenv":
        return True
    return isinstance(func, ast.Attribute) and func.attr == "getenv"


def _direct_artifact_dir_read_lines(source: str) -> list[int]:
    """Return 1-based lines where Python code directly reads TRTMC_E2E_ARTIFACT_DIR."""
    tree = ast.parse(source)
    lines: set[int] = set()

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            if _is_getenv_call(node.func) and node.args and _is_env_key(node.args[0]):
                lines.add(node.lineno)
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _ENV_DICT_METHODS
                and _is_environ_ref(node.func.value)
                and node.args
                and _is_env_key(node.args[0])
            ):
                lines.add(node.lineno)
            self.generic_visit(node)

        def visit_Subscript(self, node: ast.Subscript) -> None:
            if _is_environ_ref(node.value) and _is_env_key(node.slice):
                lines.add(node.lineno)
            self.generic_visit(node)

    Visitor().visit(tree)
    return sorted(lines)


def _semantic_families(root: Path) -> set[str]:
    declared: set[str] = set()
    for manifest_path in sorted((root / "families").glob("*/tests/manifests/*.json")):
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        testcases = payload.get("testcases", [])
        if any(
            isinstance(tc, dict) and tc.get("semantic_assessment") is True
            for tc in testcases
        ):
            declared.add(manifest_path.parents[2].name)
    return declared


def test_non_semantic_families_do_not_directly_read_e2e_artifact_dir() -> None:
    """Only manifest-declared semantic families may write directly to TRTMC_E2E_ARTIFACT_DIR.

    Generic report evidence belongs under ``record_evidence(...)`` (which writes to
    ``TRTMC_E2E_ARTIFACT_DIR/evidence/...``), and scratch tensors/logs belong under
    pytest ``tmp_path``. Writing arbitrary directories at the artifact root causes
    the diffusion semantic gate to reject the family artifact as malformed.
    """
    semantic = _semantic_families(ROOT)
    assert semantic, "expected at least one manifest-declared semantic family"

    violations: list[str] = []
    for family_dir in sorted((ROOT / "families").iterdir()):
        if not family_dir.is_dir() or family_dir.name in semantic:
            continue
        for py_path in sorted(family_dir.rglob("*.py")):
            raw = py_path.read_bytes()
            if _ENV_KEY_BYTES not in raw:
                continue
            for lineno in _direct_artifact_dir_read_lines(raw.decode("utf-8")):
                rel = py_path.relative_to(ROOT)
                violations.append(
                    f"{rel}:{lineno}: non-semantic family '{family_dir.name}' must not "
                    f"read {ENV_KEY} directly; use tmp_path for scratch files or "
                    "record_evidence(...) for CI report evidence"
                )
    assert not violations, "\n".join(violations)


def test_artifact_contract_guard_catches_direct_env_reads_and_allows_monkeypatch() -> None:
    forbidden_snippet = '''
import os
from os import environ, getenv

a = os.environ.get("TRTMC_E2E_ARTIFACT_DIR", "/tmp")
b = os.getenv("TRTMC_E2E_ARTIFACT_DIR")
c = os.environ["TRTMC_E2E_ARTIFACT_DIR"]
d = environ.get("TRTMC_E2E_ARTIFACT_DIR")
e = getenv("TRTMC_E2E_ARTIFACT_DIR")
'''
    assert _direct_artifact_dir_read_lines(forbidden_snippet) == [5, 6, 7, 8, 9]

    allowed_snippet = '''
"""With TRTMC_E2E_ARTIFACT_DIR set, record_evidence saves report evidence."""

def test_evidence_capture(monkeypatch, tmp_path):
    # TRTMC_E2E_ARTIFACT_DIR is tested via monkeypatch in CPU recorder tests.
    monkeypatch.setenv("TRTMC_E2E_ARTIFACT_DIR", str(tmp_path))
    monkeypatch.delenv("TRTMC_E2E_ARTIFACT_DIR", raising=False)
'''
    assert _direct_artifact_dir_read_lines(allowed_snippet) == []

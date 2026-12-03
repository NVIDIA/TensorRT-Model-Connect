# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The single list of acknowledged family E2E failures, applied as strict expected failures.

Each entry in ``tools/e2e_known_failures.yaml`` names one family-owned E2E testcase, the public
issue that tracks it, the owner who will resolve it, and an expiry date. Until the entry expires,
the testcase still runs and records its evidence. An assertion failure is reported as a known
failure rather than a failure, so the rest of the family's cases still run under ``-x``. A pass,
any other exception, or an expired entry fails as usual. Family tests never declare their own
expected failures; CI accepts only the ones marked from this list.
"""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml


KNOWN_FAILURES_FILE = Path("tools/e2e_known_failures.yaml")
# CI recognizes a known failure by this prefix on the JUnit xfail message.
KNOWN_FAILURE_MARKER = "trtmc-known-failure:"
MAX_DAYS = 30
_FIELDS = frozenset({"family", "testcase", "issue", "owner", "expires", "reason"})
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_ISSUE = re.compile(r"https://github\.com/NVIDIA/TensorRT-Model-Connect/issues/[1-9][0-9]*")
_OWNER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
_E2E_CASE_NAME = re.compile(r"^test_.*e2e\[(?P<case>.+)\]$")


@dataclass(frozen=True)
class KnownFailure:
    family: str
    testcase: str
    issue: str
    owner: str
    expires: datetime.date
    reason: str

    def describe(self) -> str:
        return (
            f"{KNOWN_FAILURE_MARKER} {self.issue} (owner {self.owner}, "
            f"expires {self.expires.isoformat()}): {self.reason}"
        )


def today() -> datetime.date:
    return datetime.datetime.now(datetime.timezone.utc).date()


def _entry(path: Path, raw: object) -> KnownFailure:
    if not isinstance(raw, dict) or set(raw) != _FIELDS:
        raise ValueError(f"{path}: a known failure needs exactly {sorted(_FIELDS)}: {raw!r}")
    expires = raw["expires"]
    if type(expires) is not datetime.date:
        raise ValueError(
            f"{path}: expires must be an unquoted YAML date such as 2026-12-31: {raw!r}"
        )
    text = {key: raw[key] for key in _FIELDS - {"expires"}}
    if not all(
        isinstance(value, str) and value.strip() == value and value for value in text.values()
    ):
        raise ValueError(f"{path}: known failure fields must be non-empty trimmed strings: {raw!r}")
    if not (_NAME.fullmatch(text["family"]) and _NAME.fullmatch(text["testcase"])):
        raise ValueError(f"{path}: family and testcase must be plain names: {raw!r}")
    if not _ISSUE.fullmatch(text["issue"]):
        raise ValueError(f"{path}: issue must link a TensorRT-Model-Connect issue: {raw!r}")
    if not _OWNER.fullmatch(text["owner"]):
        raise ValueError(f"{path}: owner must be a GitHub login: {raw!r}")
    return KnownFailure(expires=expires, **text)


def load(path: Path) -> tuple[KnownFailure, ...]:
    """Every entry in ``path``; a missing file declares none."""
    if not path.is_file():
        return ()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != 1
        or not set(data) <= {"schema_version", "known_failures"}
    ):
        raise ValueError(f"{path}: expected schema_version: 1 and a known_failures list")
    # An empty ``known_failures:`` key loads as None and declares nothing.
    raw_entries = data.get("known_failures")
    if raw_entries is None:
        raw_entries = []
    if not isinstance(raw_entries, list):
        raise ValueError(f"{path}: known_failures must be a list of entries")
    entries = tuple(_entry(path, raw) for raw in raw_entries)
    keys = [(entry.family, entry.testcase) for entry in entries]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate known failures: {duplicates}")
    return entries


def problems(entries: tuple[KnownFailure, ...], repository: Path, on: datetime.date) -> list[str]:
    """Entries that name no nightly-only manifest case or that last longer than ``MAX_DAYS``."""
    result = []
    for entry in entries:
        label = f"{entry.family}/{entry.testcase}"
        cases = {
            str(case["name"]): case
            for manifest in sorted(
                (repository / "families" / entry.family / "tests/manifests").glob("*.json")
            )
            for case in json.loads(manifest.read_text(encoding="utf-8"))["testcases"]
        }
        case = cases.get(entry.testcase)
        if case is None:
            result.append(f"{label}: no such family manifest testcase")
        elif case.get("premerge"):
            result.append(f"{label}: a premerge testcase cannot be a known failure")
        if entry.expires > on + datetime.timedelta(days=MAX_DAYS):
            result.append(f"{label}: expires more than {MAX_DAYS} days after {on.isoformat()}")
    return result


def _case(item: pytest.Item, root: Path) -> tuple[str, str] | None:
    match = _E2E_CASE_NAME.fullmatch(item.name)
    try:
        parts = item.path.relative_to(root).parts
    except ValueError:
        return None
    if match is None or len(parts) != 4 or parts[0] != "families":
        return None
    if parts[2:] != ("tests", "test_e2e.py"):
        return None
    return parts[1], match.group("case")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    current = today()
    active = {
        (entry.family, entry.testcase): entry
        for entry in load(config.rootpath / KNOWN_FAILURES_FILE)
        if current <= entry.expires
    }
    if not active:
        return
    for item in items:
        key = _case(item, config.rootpath)
        entry = active.get(key) if key is not None else None
        if entry is not None:
            item.add_marker(
                pytest.mark.xfail(raises=AssertionError, strict=True, reason=entry.describe())
            )

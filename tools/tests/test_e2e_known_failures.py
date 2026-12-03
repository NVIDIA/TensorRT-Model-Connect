# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import datetime
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from tools import e2e_known_failures as known
from tools.ci.e2e import _require_e2e_junit
from tools.ci.process import CiError

pytest_plugins = ("pytester",)

REPO = Path(__file__).resolve().parents[2]
TODAY = known.today()
DAY = datetime.timedelta(days=1)


def _entry(**changes) -> dict:
    entry = {
        "family": "demo",
        "testcase": "demo-fails",
        "issue": "https://github.com/NVIDIA/TensorRT-Model-Connect/issues/1",
        "owner": "octo-cat",
        "expires": TODAY + 7 * DAY,
        "reason": "Both runtimes return the same wrong answer.",
    }
    entry.update(changes)
    return {key: value for key, value in entry.items() if value is not None}


def _yaml(entries: list[dict]) -> str:
    return yaml.safe_dump({"schema_version": 1, "known_failures": entries}, sort_keys=False)


def test_committed_known_failures_name_nightly_cases_within_the_time_limit() -> None:
    entries = known.load(REPO / known.KNOWN_FAILURES_FILE)

    assert known.problems(entries, REPO, TODAY) == []


def test_family_tests_never_declare_their_own_expected_failures() -> None:
    declaration = re.compile(r"\.xfail\b|" + re.escape(known.KNOWN_FAILURE_MARKER))
    offenders = [
        path.relative_to(REPO).as_posix()
        for path in sorted((REPO / "families").rglob("*.py"))
        if declaration.search(path.read_text(encoding="utf-8"))
    ]

    assert offenders == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"issue": "https://github.com/NVIDIA/TensorRT-Model-Connect/pull/1"}, "issue"),
        ({"issue": "https://github.com/example/fork/issues/1"}, "issue"),
        ({"owner": "two words"}, "GitHub login"),
        ({"owner": None}, "exactly"),
        ({"reviewer": "octo-cat"}, "exactly"),
        ({"expires": "2026-12-31"}, "YAML date"),
        ({"expires": datetime.datetime(2026, 12, 31)}, "YAML date"),
        ({"owner": False}, "non-empty"),
        ({"reason": ""}, "non-empty"),
        ({"family": "../demo"}, "plain names"),
    ],
)
def test_load_rejects_an_incomplete_or_unlinked_entry(
    tmp_path: Path, changes: dict, message: str
) -> None:
    path = tmp_path / "known.yaml"
    path.write_text(_yaml([_entry(**changes)]), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        known.load(path)


def test_load_rejects_duplicates_and_accepts_no_entries(tmp_path: Path) -> None:
    path = tmp_path / "known.yaml"
    path.write_text(_yaml([_entry(), _entry()]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        known.load(path)

    for empty in ("schema_version: 1\n", "schema_version: 1\nknown_failures:\n", _yaml([])):
        path.write_text(empty, encoding="utf-8")
        assert known.load(path) == ()
    assert known.load(tmp_path / "missing.yaml") == ()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "schema_version: 1"),
        ("- schema_version: 1\n", "schema_version: 1"),
        ("schema_version: 2\nknown_failures: []\n", "schema_version: 1"),
        ("schema_version: 1\nwaivers: []\n", "schema_version: 1"),
        ("schema_version: 1\nknown_failures: {}\n", "a list of entries"),
    ],
)
def test_load_rejects_a_malformed_document(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "known.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        known.load(path)


def test_problems_reject_unknown_premerge_and_long_lived_entries(tmp_path: Path) -> None:
    manifests = tmp_path / "families/demo/tests/manifests"
    manifests.mkdir(parents=True)
    (manifests / "demo.json").write_text(
        json.dumps(
            {
                "testcases": [
                    {"name": "demo-primes", "premerge": True},
                    {"name": "demo-fails", "premerge": False},
                ]
            }
        ),
        encoding="utf-8",
    )
    limit = TODAY + known.MAX_DAYS * DAY
    accepted = (known.KnownFailure(**_entry(expires=limit)),)
    rejected = (
        known.KnownFailure(**_entry(testcase="demo-missing")),
        known.KnownFailure(**_entry(testcase="demo-primes")),
        known.KnownFailure(**_entry(expires=limit + DAY)),
    )

    assert known.problems(accepted, tmp_path, TODAY) == []
    assert known.problems(rejected, tmp_path, TODAY) == [
        "demo/demo-missing: no such family manifest testcase",
        "demo/demo-primes: a premerge testcase cannot be a known failure",
        f"demo/demo-fails: expires more than {known.MAX_DAYS} days after {TODAY.isoformat()}",
    ]


_FAMILY_E2E = """
import pytest
from tools.e2e_evidence import evidence_stage, record_evidence

@pytest.mark.parametrize("case_name", {cases!r})
def test_official_checkpoint_e2e(case_name):
    record_evidence("native", {{"text": "red panda, cat"}})
    with evidence_stage("compare"):
        if case_name.endswith("-crashes"):
            raise RuntimeError("engine build crashed")
        if case_name.endswith("-fails"):
            assert "red panda, cat" == "red panda, giant panda"
"""


def _run(pytester, monkeypatch, cases: list[str], entries: list[dict], *options: str):
    monkeypatch.setenv("TRTMC_E2E_ARTIFACT_DIR", str(pytester.path / "captured"))
    pytester.makeini("[pytest]\n")
    pytester.makeconftest('pytest_plugins = ("tools.e2e_evidence", "tools.e2e_known_failures")')
    listing = pytester.path / known.KNOWN_FAILURES_FILE
    listing.parent.mkdir(exist_ok=True)
    listing.write_text(_yaml(entries), encoding="utf-8")
    test = pytester.path / "families/demo/tests/test_e2e.py"
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_text(_FAMILY_E2E.format(cases=cases), encoding="utf-8")
    junit = pytester.path / "junit.xml"
    result = pytester.runpytest(
        str(test), "-q", "-p", "no:cacheprovider", "--junitxml", str(junit), *options
    )
    return result, junit


def test_a_listed_failure_is_known_and_does_not_stop_the_family(pytester, monkeypatch) -> None:
    cases = ["demo-fails", "demo-later"]

    result, junit = _run(pytester, monkeypatch, cases, [_entry()], "-x")

    result.assert_outcomes(xfailed=1, passed=1)
    skipped = (
        ET.parse(junit)
        .getroot()
        .find(".//testcase[@name='test_official_checkpoint_e2e[demo-fails]']/skipped")
    )
    assert skipped.get("type") == "pytest.xfail"
    assert skipped.get("message").startswith(
        f"{known.KNOWN_FAILURE_MARKER} https://github.com/NVIDIA/TensorRT-Model-Connect/issues/1"
    )
    _require_e2e_junit(junit, "demo", tuple(cases))
    evidence = json.loads(
        (pytester.path / "captured/evidence/demo/demo-fails/evidence.json").read_text()
    )
    assert evidence["status"] == "failed"
    assert evidence["failure_stage"] == "compare"
    assert evidence["known_failure"].startswith(known.KNOWN_FAILURE_MARKER)
    assert any(check["status"] == "failed" for check in evidence["checks"])


def test_a_pass_another_exception_or_an_expired_entry_still_fails(pytester, monkeypatch) -> None:
    cases = ["demo-passes", "demo-crashes", "demo-expired-fails", "demo-unlisted-fails"]
    entries = [
        _entry(testcase="demo-passes"),
        _entry(testcase="demo-crashes"),
        _entry(testcase="demo-expired-fails", expires=TODAY - DAY),
    ]

    result, junit = _run(pytester, monkeypatch, cases, entries)

    result.assert_outcomes(failed=4)
    result.stdout.fnmatch_lines(["*XPASS(strict)*trtmc-known-failure:*"])
    with pytest.raises(CiError, match="requested E2E testcase failed: " + ", ".join(sorted(cases))):
        _require_e2e_junit(junit, "demo", tuple(cases))


def test_ci_treats_an_unlisted_expected_failure_as_a_skip(tmp_path: Path) -> None:
    report = tmp_path / "e2e.xml"
    report.write_text(
        '<testsuites><testsuite><testcase name="test_e2e[alpha]">'
        '<skipped type="pytest.xfail" message="flaky" /></testcase></testsuite></testsuites>',
        encoding="utf-8",
    )

    with pytest.raises(CiError, match="requested E2E testcase skipped: alpha"):
        _require_e2e_junit(report, "family", ("alpha",))

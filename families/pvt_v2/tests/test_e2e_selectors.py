# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

_TEST_ROOT = Path(__file__).resolve().parent
_REPO = _TEST_ROOT.parents[2]


def _run_pytest(tmp_path, selectors, *args, collect_only=True):
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = gpu: GPU test\n", encoding="utf-8")
    pvt = tmp_path / "pvt"
    pvt.mkdir()
    shutil.copyfile(_REPO / "conftest.py", tmp_path / "conftest.py")
    for name in ("test_e2e.py", "conftest.py"):
        shutil.copyfile(_TEST_ROOT / name, pvt / name)
    shutil.copytree(_TEST_ROOT / "manifests", pvt / "manifests")
    foreign = tmp_path / "test_foreign.py"
    foreign.write_text(
        'import pytest\n\n'
        '@pytest.mark.parametrize(("manifest", "case"), [pytest.param('
        '{}, {"name": "foreign-invoice"}, id="foreign-display-only")])\n'
        'def test_e2e(manifest, case):\n'
        '    pass\n',
        encoding="utf-8",
    )
    mode = ["--collect-only"] if collect_only else ["-rs"]
    return subprocess.run(
        [
            sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *mode,
            str(pvt / "test_e2e.py"), str(foreign), "--e2e-testcase", selectors, *args,
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTEST_ADDOPTS": "",
            "PYTHONPATH": os.pathsep.join(
                [str(_REPO), *(str(Path(entry).resolve()) for entry in sys.path if entry)]
            ),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_mixed_selection_collects_cases_from_both_families(tmp_path):
    run = _run_pytest(tmp_path, "pvt-v2-b0-fp32-vehicle,foreign-invoice")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "test_e2e[pvt-v2-b0-fp32-vehicle]" in run.stdout
    assert "test_e2e[foreign-display-only]" in run.stdout


def test_foreign_only_selection_skips_pvt_before_inference(tmp_path):
    run = _run_pytest(tmp_path, "foreign-invoice", collect_only=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 passed, 1 skipped" in run.stdout
    assert "selection belongs to another family" in run.stdout


@pytest.mark.parametrize(
    ("selectors", "diagnostic", "exit_code", "extra"),
    [
        ("pvt-v2-b0-typo", "Unrecognized PVTv2 E2E testcases: pvt-v2-b0-typo",
         pytest.ExitCode.INTERRUPTED, ()),
        ("pvt-v2-b0-fp32-vehicle,pvt-v2-b0-typo", "Unrecognized PVTv2 E2E testcases: pvt-v2-b0-typo",
         pytest.ExitCode.INTERRUPTED, ()),
        ("nobody-case", "Unrecognized E2E testcases: nobody-case", pytest.ExitCode.USAGE_ERROR, ()),
        ("foreign-display-only", "Unrecognized E2E testcases: foreign-display-only",
         pytest.ExitCode.USAGE_ERROR, ()),
        ("foreign-invoice", "The PVTv2-B0 selectors matched no E2E case",
         pytest.ExitCode.INTERRUPTED, ("--e2e-model", "pvt_v2")),
        ("pvt-v2-b0-fp32-vehicle", "The PVTv2-B0 selectors matched no E2E case",
         pytest.ExitCode.INTERRUPTED, ("--e2e-model", "pvt-v2-b0-fp16")),
        ("pvt-v2-b0-fp32-vehicle", "The PVTv2-B0 selectors matched no E2E case",
         pytest.ExitCode.INTERRUPTED, ("--e2e-model", "foreign-family")),
    ],
)
def test_invalid_selectors_fail_during_cpu_collection(tmp_path, selectors, diagnostic, exit_code, extra):
    run = _run_pytest(tmp_path, selectors, "-m", "not gpu", *extra)
    assert run.returncode == exit_code, run.stdout + run.stderr
    assert diagnostic in run.stdout + run.stderr

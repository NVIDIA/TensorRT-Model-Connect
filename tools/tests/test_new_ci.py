# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools.ci.context import CiContext
from tools.ci import environment as reference
from tools.ci.container import CiContainer
from tools.ci.docker_image import DockerImageManager, toolchain_identity
from tools.ci.e2e import (
    E2ERunner,
    SDK_CONSUMER_LANGUAGES,
    _require_e2e_junit,
    _require_e2e_process_result,
    _require_passing_junit,
)
from tools.ci.package import (
    SourceArchiveValidator,
    WheelArchiveValidator,
    WheelPackageManager,
    load_native_libraries,
    validate_installed_runtime,
    validate_installed_sdk,
)
from tools.ci.pipeline import CiPipeline
from tools.ci.process import CiError
from tools.ci.quality import SourceQualityChecks, UnitTestRunner


class RecordingContext:
    def __init__(self, repository: Path, env: dict[str, str]):
        self.repository = repository
        self.env = env
        self.calls = []
        self.runtime_snapshots = []
        self.skip_ctest = False
        self.no_family_ctests = False
        self.no_cpu_family_tests = False
        self.missing_e2e_testcases = set()
        self.failing_hardware = False
        self.hardware_exit_code = 0

    def run(self, command, **kwargs):
        self.calls.append((list(command), kwargs))
        runtime_root = kwargs.get("updates", {}).get("TRTMC_RUNTIME_ROOT")
        if runtime_root:
            self.runtime_snapshots.append(
                tuple(sorted(path.name for path in Path(runtime_root).iterdir()))
            )
        if "--show-only=json-v1" in command and self.no_family_ctests:
            return SimpleNamespace(stdout=json.dumps({"tests": []}))
        if "--show-only=json-v1" in command:
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "tests": [
                            {
                                "name": "beta_runtime",
                                "properties": [
                                    {
                                        "name": "WORKING_DIRECTORY",
                                        "value": str(
                                            Path(self.env["TRTMC_NATIVE_BUILD_DIR"])
                                            / "families/beta"
                                        ),
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
        if "--output-junit" in command:
            report = Path(command[command.index("--output-junit") + 1])
            outcome = '<skipped message="not run" />' if self.skip_ctest else ""
            report.write_text(
                f'<testsuites><testsuite><testcase name="beta_runtime">{outcome}'
                "</testcase></testsuite></testsuites>",
                encoding="utf-8",
            )
        if "--junitxml" in command:
            report = Path(command[command.index("--junitxml") + 1])
            empty = self.no_cpu_family_tests and "-unit-junit.xml" in report.name
            failing = self.failing_hardware and "-hardware-junit.xml" in report.name
            testcases = "" if empty else '<testcase name="hardware" />'
            if failing:
                testcases = '<testcase name="hardware"><failure /></testcase>'
            if any(str(item).endswith("/test_e2e.py") for item in command):
                family = str(command[3]).split("/")[1]
                if "--e2e-testcase" in command:
                    raw = str(command[command.index("--e2e-testcase") + 1])
                    selected = set(raw.split(",")) - self.missing_e2e_testcases
                else:
                    selected = {
                        str(case["name"])
                        for path in (self.repository / f"families/{family}/tests/manifests").glob(
                            "*.json"
                        )
                        for case in json.loads(path.read_text(encoding="utf-8"))["testcases"]
                    }
                testcases = "".join(
                    f'<testcase name="test_e2e[{name}]" />' for name in sorted(selected)
                )
            report.write_text(
                f"<testsuites><testsuite>{testcases}</testsuite></testsuites>",
                encoding="utf-8",
            )
            if empty:
                return SimpleNamespace(stdout="", returncode=5)
            if failing:
                return SimpleNamespace(stdout="", returncode=1)
            if "-hardware-junit.xml" in report.name and self.hardware_exit_code:
                return SimpleNamespace(stdout="", returncode=self.hardware_exit_code)
        return SimpleNamespace(stdout="", returncode=0)


@pytest.mark.parametrize(
    ("testcases", "selector", "external_junit"),
    (
        (None, ["--e2e-model", "beta"], False),
        (["beta-case"], ["--e2e-testcase", "beta-case"], False),
        (["beta-case"], ["--e2e-testcase", "beta-case"], True),
    ),
)
def test_selective_e2e_calls_family_tests_directly(
    tmp_path: Path,
    testcases: list[str] | None,
    selector: list[str],
    external_junit: bool,
) -> None:
    for family in ("alpha", "beta"):
        root = tmp_path / "families" / family
        (root / "tests").mkdir(parents=True)
        (root / "tests/manifests").mkdir()
        (root / "model.py").write_text("def build(request, writer): pass\n")
        (root / "tests/test_e2e.py").write_text("def test_e2e(): pass\n")
        manifest = json.dumps({"testcases": [{"name": f"{family}-case"}]})
        if family == "beta" and testcases is not None:
            # Explicit auxiliary E2E cases do not depend on model manifests.
            manifest = "invalid manifest"
        (root / "tests/manifests/case.json").write_text(manifest, encoding="utf-8")
        if family == "beta":
            (root / "tests/test_model.py").write_text(
                "def test_model(): pass\n",
                encoding="utf-8",
            )
            (root / "tests/test_gpu.py").write_text(
                "import pytest\n\n@pytest.mark.gpu\ndef test_gpu(): pass\n",
                encoding="utf-8",
            )
    binary = tmp_path / "trtmc"
    binary.write_text("")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "libtrtmc_core.so").write_text("")
    (runtime / "libtrtmc_runtime.so").write_text("")
    (runtime / "libtrtmc_c.so").write_text("")
    (runtime / "libtrtmc_c.so.1").write_text("")
    (runtime / "libtrtmc_backend_trt.so").write_text("")
    (runtime / "libtrtmc_model_beta.so").write_text("")
    native_build = tmp_path / "native-build"
    native_build.mkdir()
    (native_build / "CTestTestfile.cmake").write_text("")
    impact = {"families": ["beta"]}
    if testcases is not None:
        impact["testcases"] = testcases
    (tmp_path / "impact.json").write_text(json.dumps(impact))
    env = {
        "TRTMC_BINARY": str(binary),
        "TRTMC_RUNTIME_ROOT": str(runtime),
        "TRTMC_NATIVE_BUILD_DIR": str(native_build),
    }
    expected_e2e_junit = native_build / "trtmc-beta-e2e-junit.xml"
    if external_junit:
        expected_e2e_junit = tmp_path / ".ci/family-beta-junit.xml"
        expected_e2e_junit.parent.mkdir()
        env["PYTEST_ADDOPTS"] = f"--maxfail=2 --junitxml={expected_e2e_junit}"
    context = RecordingContext(tmp_path, env)

    E2ERunner(context).selective()

    assert context.calls[0][0][:3] == ["ctest", "--test-dir", native_build]
    assert context.calls[1][0][-1] == "test_beta_runtime"
    assert context.calls[2][0][0] == "ctest"
    assert "--output-junit" in context.calls[2][0]
    unit_command, unit_options = context.calls[3]
    assert unit_command[:5] == [
        "python",
        "-m",
        "pytest",
        "families/beta/tests/test_gpu.py",
        "families/beta/tests/test_model.py",
    ]
    assert ["-m", "not gpu and not trt"] == unit_command[5:7]
    assert unit_command[-2:] == [
        "--junitxml",
        native_build / "trtmc-beta-unit-junit.xml",
    ]
    assert unit_options["unset"] == ("PYTEST_ADDOPTS",)
    assert unit_options["check"] is False

    hardware_command, _ = context.calls[4]
    assert hardware_command[:4] == [
        "python",
        "-m",
        "pytest",
        "families/beta/tests/test_gpu.py",
    ]
    assert ["-m", "gpu or trt"] == hardware_command[4:6]
    assert hardware_command[-2:] == [
        "--junitxml",
        native_build / "trtmc-beta-hardware-junit.xml",
    ]
    assert context.calls[4][1]["unset"] == ("PYTEST_ADDOPTS",)

    command, options = context.calls[5]
    assert command[:4] == ["python", "-m", "pytest", "families/beta/tests/test_e2e.py"]
    assert selector == command[4:6]
    assert command[-2:] == [
        "--junitxml",
        expected_e2e_junit,
    ]
    rendered = " ".join(map(str, command))
    assert "e2e_harness" not in rendered
    assert "--trtmc-binary" not in rendered
    assert "--model-plugin-dir" not in rendered
    assert options["updates"]["TRTMC_BINARY"] == str(binary)
    assert options["updates"]["TRTMC_RUNTIME_ROOT"] != str(runtime)
    assert options["unset"] == ("PYTEST_ADDOPTS",)
    assert context.runtime_snapshots == [
        (
            "libtrtmc_backend_trt.so",
            "libtrtmc_c.so",
            "libtrtmc_c.so.1",
            "libtrtmc_core.so",
            "libtrtmc_model_beta.so",
            "libtrtmc_runtime.so",
        )
    ]


def test_family_with_only_hardware_tests_accepts_exact_empty_cpu_result(
    tmp_path: Path,
) -> None:
    family = tmp_path / "families/beta"
    (family / "tests").mkdir(parents=True)
    (family / "tests/manifests").mkdir()
    (family / "model.py").write_text("def build(request, writer): pass\n")
    (family / "tests/test_e2e.py").write_text("def test_e2e(): pass\n")
    (family / "tests/manifests/case.json").write_text(
        json.dumps({"testcases": [{"name": "beta-case"}]}),
        encoding="utf-8",
    )
    (family / "tests/test_gpu.py").write_text(
        "import pytest\n\n@pytest.mark.gpu\ndef test_gpu(): pass\n",
        encoding="utf-8",
    )
    binary = tmp_path / "trtmc"
    binary.write_text("")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    for name in (
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        "libtrtmc_model_beta.so",
    ):
        (runtime / name).write_text("")
    native_build = tmp_path / "native-build"
    native_build.mkdir()
    (native_build / "CTestTestfile.cmake").write_text("")
    context = RecordingContext(
        tmp_path,
        {
            "TRTMC_BINARY": str(binary),
            "TRTMC_RUNTIME_ROOT": str(runtime),
            "TRTMC_NATIVE_BUILD_DIR": str(native_build),
        },
    )
    context.no_cpu_family_tests = True

    E2ERunner(context)._run(("beta",))

    unit_command, unit_options = context.calls[3]
    assert ["-m", "not gpu and not trt"] == unit_command[4:6]
    assert unit_options["check"] is False
    assert context.calls[-1][0][:4] == [
        "python",
        "-m",
        "pytest",
        "families/beta/tests/test_e2e.py",
    ]


def _hardware_family(tmp_path: Path, env: dict[str, str]) -> RecordingContext:
    family = tmp_path / "families/beta"
    (family / "tests/manifests").mkdir(parents=True)
    (family / "model.py").write_text("def build(request, writer): pass\n")
    (family / "tests/test_e2e.py").write_text("def test_e2e(): pass\n")
    (family / "tests/manifests/case.json").write_text(
        json.dumps({"testcases": [{"name": "beta-case"}]}), encoding="utf-8"
    )
    (family / "tests/test_gpu.py").write_text(
        "import pytest\n\n@pytest.mark.gpu\ndef test_gpu(): pass\n", encoding="utf-8"
    )
    binary = tmp_path / "trtmc"
    binary.write_text("")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    for name in (
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        "libtrtmc_model_beta.so",
    ):
        (runtime / name).write_text("")
    native_build = tmp_path / "native-build"
    native_build.mkdir()
    (native_build / "CTestTestfile.cmake").write_text("")
    context = RecordingContext(
        tmp_path,
        {
            "TRTMC_BINARY": str(binary),
            "TRTMC_RUNTIME_ROOT": str(runtime),
            "TRTMC_NATIVE_BUILD_DIR": str(native_build),
            **env,
        },
    )
    context.failing_hardware = True
    return context


def _pytest_calls(context: RecordingContext, marker: str) -> list[list]:
    return [
        command
        for command, _ in context.calls
        if command[:3] == ["python", "-m", "pytest"] and any(marker in str(item) for item in command)
    ]


def test_hardware_failure_stops_the_family_by_default(tmp_path: Path) -> None:
    context = _hardware_family(tmp_path, {})

    with pytest.raises(CiError, match="family hardware tests"):
        E2ERunner(context)._run(("beta",))

    assert _pytest_calls(context, "test_e2e.py") == []
    assert "-x" in _pytest_calls(context, "test_gpu.py")[-1]


def test_stop_after_sweep_reports_a_hardware_exit_code_behind_passing_junit(
    tmp_path: Path,
) -> None:
    context = _hardware_family(tmp_path, {"TRTMC_E2E_STOP_AFTER": "loaded"})
    context.failing_hardware = False
    context.hardware_exit_code = 2

    with pytest.raises(CiError, match="exited with code 2 after a passing JUnit report"):
        E2ERunner(context)._run(("beta",))

    assert len(_pytest_calls(context, "test_e2e.py")) == 1


def test_stop_after_sweep_runs_every_case_and_still_reports_hardware_failure(
    tmp_path: Path,
) -> None:
    context = _hardware_family(tmp_path, {"TRTMC_E2E_STOP_AFTER": "loaded"})

    with pytest.raises(CiError, match="family hardware tests"):
        E2ERunner(context)._run(("beta",))

    hardware = [
        (command, options)
        for command, options in context.calls
        if "-hardware-junit.xml" in str(command[-1])
    ]
    assert len(hardware) == 1
    assert "-x" not in hardware[0][0]
    assert hardware[0][1]["check"] is False
    e2e = _pytest_calls(context, "test_e2e.py")
    assert len(e2e) == 1
    assert "-x" not in e2e[0]


def test_family_cpp_skip_fails_closed(tmp_path: Path) -> None:
    family = tmp_path / "families/beta"
    family.mkdir(parents=True)
    build = tmp_path / "native-build"
    build.mkdir()
    context = RecordingContext(
        tmp_path,
        {"TRTMC_NATIVE_BUILD_DIR": str(build)},
    )
    context.skip_ctest = True

    with pytest.raises(CiError, match=r"family C\+\+ tests skipped"):
        E2ERunner(context)._run_family_ctests(build, ("beta",))


def _write_sdk_consumers(repository: Path, family: str, languages: tuple[str, ...]) -> None:
    tests = repository / "families" / family / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    for language in languages:
        (tests / f"sdk_consumer.{language}").write_text("int main(void) { return 0; }\n")


def _built_targets(context: RecordingContext) -> list[list[str]]:
    return [
        command[command.index("--target") + 1 :]
        for command, _ in context.calls
        if command[:2] == ["cmake", "--build"]
    ]


def test_family_sdk_consumers_build_with_the_family_ctests(tmp_path: Path) -> None:
    build = tmp_path / "native-build"
    build.mkdir()
    _write_sdk_consumers(tmp_path, "beta", SDK_CONSUMER_LANGUAGES)
    context = RecordingContext(tmp_path, {"TRTMC_NATIVE_BUILD_DIR": str(build)})

    E2ERunner(context)._run_family_ctests(build, ("beta",))

    assert _built_targets(context) == [
        ["test_beta_runtime", "test_beta_sdk_c", "test_beta_sdk_cpp"]
    ]
    assert any("--output-junit" in command for command, _ in context.calls)


def test_family_sdk_consumers_build_without_family_ctests(tmp_path: Path) -> None:
    """Premerge loads a prebuilt model library; nothing else builds the consumers."""
    build = tmp_path / "native-build"
    build.mkdir()
    _write_sdk_consumers(tmp_path, "beta", ("c",))
    context = RecordingContext(tmp_path, {"TRTMC_NATIVE_BUILD_DIR": str(build)})
    context.no_family_ctests = True

    E2ERunner(context)._run_family_ctests(build, ("beta",))

    assert _built_targets(context) == [["test_beta_sdk_c"]]
    assert not any("--output-junit" in command for command, _ in context.calls)


def test_family_without_ctests_or_sdk_consumers_builds_nothing(tmp_path: Path) -> None:
    build = tmp_path / "native-build"
    build.mkdir()
    (tmp_path / "families/beta/tests").mkdir(parents=True)
    context = RecordingContext(tmp_path, {"TRTMC_NATIVE_BUILD_DIR": str(build)})
    context.no_family_ctests = True

    E2ERunner(context)._run_family_ctests(build, ("beta",))

    assert _built_targets(context) == []


def test_family_hardware_skip_fails_closed(tmp_path: Path) -> None:
    report = tmp_path / "hardware.xml"
    report.write_text(
        '<testsuites><testsuite><testcase name="gpu"><skipped />'
        "</testcase></testsuite></testsuites>",
        encoding="utf-8",
    )

    with pytest.raises(CiError, match="family hardware tests skipped: gpu"):
        _require_passing_junit(report, "family hardware tests")


@pytest.mark.parametrize(
    ("element", "outcome"),
    (("skipped", "skipped"), ("error", "errors"), ("failure", "failures")),
)
def test_family_python_unit_junit_fails_closed(
    tmp_path: Path,
    element: str,
    outcome: str,
) -> None:
    report = tmp_path / "unit.xml"
    report.write_text(
        f'<testsuites><testsuite><testcase name="unit"><{element} />'
        "</testcase></testsuite></testsuites>",
        encoding="utf-8",
    )

    with pytest.raises(CiError, match=f"family Python unit tests {outcome}: unit"):
        _require_passing_junit(report, "family Python unit tests")


def test_e2e_junit_reports_exact_requested_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "e2e.xml"
    report.write_text(
        '<testsuites><testsuite><testcase name="test_e2e[alpha]" />'
        '<testcase name="test_e2e[beta]"><skipped /></testcase>'
        '<testcase name="test_helper" /></testsuite></testsuites>',
        encoding="utf-8",
    )

    _require_e2e_junit(report, "family", ("alpha",))

    assert (
        "family E2E results: requested=1 executed=1 passed=1 failed=0 skipped=0"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    ("testcases", "requested", "message"),
    (
        ("", ("missing",), "missing requested E2E testcase: missing"),
        (
            '<testcase name="test_e2e[duplicate]" />'
            '<testcase name="test_official_checkpoint_e2e[duplicate]" />',
            ("duplicate",),
            "duplicate E2E testcase result: duplicate",
        ),
        (
            '<testcase name="test_e2e[skipped]"><skipped /></testcase>',
            ("skipped",),
            "requested E2E testcase skipped: skipped",
        ),
        (
            '<testcase name="test_e2e[failed]"><failure /></testcase>',
            ("failed",),
            "requested E2E testcase failed: failed",
        ),
        (
            '<testcase name="test_e2e[duplicate-request]" />',
            ("duplicate-request", "duplicate-request"),
            "duplicate requested E2E testcase: duplicate-request",
        ),
    ),
)
def test_e2e_junit_fails_closed_for_invalid_result_cardinality_or_skip(
    tmp_path: Path,
    testcases: str,
    requested: tuple[str, ...],
    message: str,
) -> None:
    report = tmp_path / "e2e.xml"
    report.write_text(
        f"<testsuites><testsuite>{testcases}</testsuite></testsuites>",
        encoding="utf-8",
    )

    with pytest.raises(CiError, match=message):
        _require_e2e_junit(report, "family", requested)


def test_e2e_junit_accepts_a_testcase_stopped_after_the_requested_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "e2e.xml"
    report.write_text(
        '<testsuites><testsuite><testcase name="test_e2e[alpha]">'
        '<skipped message="trtmc-e2e-stopped-after:loaded" />'
        '</testcase><testcase name="test_e2e[beta]" /></testsuite></testsuites>',
        encoding="utf-8",
    )

    _require_e2e_junit(report, "family", ("alpha", "beta"), stop_after="loaded")

    assert (
        "family E2E results: requested=2 executed=1 passed=1 failed=0 skipped=0 "
        "stopped_after_loaded=1" in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    ("message", "stop_after"),
    (
        ("trtmc-e2e-stopped-after:loaded", ""),
        ("trtmc-e2e-stopped-after:native", "loaded"),
        ("real family E2E requires TRTMC_E2E=1", "loaded"),
    ),
)
def test_e2e_junit_rejects_other_skips_in_a_stopped_run(
    tmp_path: Path, message: str, stop_after: str
) -> None:
    report = tmp_path / "e2e.xml"
    report.write_text(
        '<testsuites><testsuite><testcase name="test_e2e[alpha]">'
        f'<skipped message="{message}" /></testcase></testsuite></testsuites>',
        encoding="utf-8",
    )

    with pytest.raises(CiError, match="requested E2E testcase skipped: alpha"):
        _require_e2e_junit(report, "family", ("alpha",), stop_after=stop_after)


@pytest.mark.parametrize(
    ("returncode", "message"),
    ((-9, "terminated by SIGKILL"), (137, r"exit code 137 \(SIGKILL\)")),
)
def test_e2e_process_failure_preserves_signal_when_junit_is_missing(
    tmp_path: Path, returncode: int, message: str
) -> None:
    with pytest.raises(CiError, match=message):
        _require_e2e_process_result(
            tmp_path / "missing.xml",
            "family",
            ("family-case",),
            returncode,
        )


def test_e2e_rejects_multiple_family_environments(tmp_path: Path) -> None:
    context = RecordingContext(tmp_path, {})

    with pytest.raises(CiError, match="exactly one family"):
        E2ERunner(context)._run(("alpha", "beta"))


@pytest.mark.parametrize("missing", (None, "libtrtmc_c.so.1", "libtrtmc_runtime.so"))
def test_isolated_family_runtime_carries_public_api_only_for_selected_family(
    tmp_path: Path, missing: str | None
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    required = {
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        "libtrtmc_model_alpha.so",
    }
    for name in required | {"libtrtmc_model_beta.so"}:
        if name != missing:
            (runtime / name).write_text("")
    runner = E2ERunner(RecordingContext(tmp_path, {}))
    if missing:
        with pytest.raises(CiError, match=re.escape(missing)):
            with runner._isolated_runtime_root(runtime, "alpha"):
                pytest.fail("incomplete runtime must be rejected")
    else:
        with runner._isolated_runtime_root(runtime, "alpha") as isolated:
            assert {path.name for path in isolated.iterdir()} == required
            assert all(path.is_file() for path in isolated.iterdir())


def test_isolated_family_runtime_preserves_installed_byok(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    runtime = site_packages / "tensorrt_model_connect/bin"
    runtime.mkdir(parents=True)
    expected = {
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        "libtrtmc_model_alpha.so",
        "libtrtmc_byok_tvm_ffi.so",
    }
    for name in expected | {"libtrtmc_model_beta.so"}:
        (runtime / name).write_text("")
    ffi = site_packages / "tvm_ffi"
    ffi.mkdir()
    runner = E2ERunner(RecordingContext(tmp_path, {}))
    with runner._isolated_runtime_root(runtime, "alpha") as isolated:
        assert {path.name for path in isolated.iterdir()} == expected
        assert (isolated.parent.parent / "tvm_ffi").resolve() == ffi


@pytest.mark.parametrize("state", ["python", "native", "missing_declaration", "missing_adapter"])
def test_isolated_family_runtime_preserves_only_owner_cli(tmp_path: Path, state: str) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    for name in (
        "libtrtmc_core.so", "libtrtmc_runtime.so", "libtrtmc_c.so", "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so", "libtrtmc_model_alpha.so", "libtrtmc_cli_beta.so",
    ):
        (runtime / name).write_bytes(b"native")
    source = tmp_path / "families/alpha/cli.json"
    source.parent.mkdir(parents=True)
    executor = "native" if state in {"native", "missing_adapter"} else "python"
    source.write_text(json.dumps({"version": 1, "commands": [{"executor": executor}]}))
    if state == "native":
        (runtime / "libtrtmc_cli_alpha.so").write_bytes(b"adapter")
    for family in ("alpha", "beta"):
        if family == "alpha" and state == "missing_declaration":
            continue
        declaration = runtime / "families" / family / "cli.json"
        declaration.parent.mkdir(parents=True)
        declaration.write_bytes(source.read_bytes())
    runner = E2ERunner(RecordingContext(tmp_path, {}))
    if state.startswith("missing_"):
        message = "no CLI declaration for alpha" if state == "missing_declaration" else "libtrtmc_cli_alpha.so"
        with pytest.raises(CiError, match=message):
            with runner._isolated_runtime_root(runtime, "alpha"):
                pytest.fail("declared family CLI must be installed")
        return
    with runner._isolated_runtime_root(runtime, "alpha") as isolated:
        assert (isolated / "families/alpha/cli.json").read_bytes() == source.read_bytes()
        assert not (isolated / "families/beta").exists()
        assert (isolated / "libtrtmc_cli_alpha.so").is_file() == (state == "native")
        assert not (isolated / "libtrtmc_cli_beta.so").exists()


def test_e2e_nonexistent_testcase_fails_closed(tmp_path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    binary = tmp_path / "trtmc"
    binary.write_text("")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    for name in (
        "libtrtmc_core.so",
        "libtrtmc_runtime.so",
        "libtrtmc_c.so",
        "libtrtmc_c.so.1",
        "libtrtmc_backend_trt.so",
        "libtrtmc_model_gpt2.so",
    ):
        (runtime / name).write_text("")
    native_build = tmp_path / "native-build"
    native_build.mkdir()
    (native_build / "CTestTestfile.cmake").write_text("")
    context = RecordingContext(
        repository,
        {
            "TRTMC_BINARY": str(binary),
            "TRTMC_RUNTIME_ROOT": str(runtime),
            "TRTMC_NATIVE_BUILD_DIR": str(native_build),
        },
    )
    context.missing_e2e_testcases.add("does-not-exist")

    with pytest.raises(CiError, match="missing requested E2E testcase: does-not-exist"):
        E2ERunner(context)._run(("gpt2",), ("does-not-exist",))


def test_pipeline_exposes_only_active_stages(tmp_path: Path) -> None:
    pipeline = CiPipeline(CiContext(tmp_path, {}))
    assert tuple(pipeline.stages) == (
        "impact",
        "family-coverage",
        "complexity",
        "lint",
        "source-quality",
        "premerge-unit",
        "premerge-unit-python",
        "premerge-unit-cpp",
        "package",
        "setup",
        "selective-e2e",
    )


def test_package_build_uses_the_preinstalled_offline_toolchain(tmp_path, monkeypatch) -> None:
    source = inspect.getsource(WheelPackageManager.build)
    assert '"--no-isolation"' in source
    assert '"build>=1.2"' not in source
    repository = Path(__file__).resolve().parents[2]
    conanfile = (repository / "conanfile.py").read_text()
    assert "self.requires(" not in conanfile
    assert "CMakeDeps" not in conanfile
    assert "libtrtmc_model_sana_wm" not in conanfile
    assert '"--print-needed"' in conanfile
    # Conan's output_dirs block overrides a cache-only CMAKE_INSTALL_LIBDIR.
    # The SDK library must share the wheel's bin directory with its runtime.
    assert 'self.cpp.package.libdirs = ["bin"]' in conanfile
    assert 'cache_variables["CMAKE_INSTALL_LIBDIR"]' not in conanfile
    assert 'for component in ("sdk", "runtime"):' in conanfile
    assert '"trtmcRuntimeTargets.cmake"' in conanfile
    dockerfile = (repository / "Dockerfile").read_text()
    assert "openmpi-bin" in dockerfile
    assert "nvidia/nccl/lib" in dockerfile
    # cuTile for the family GDN prefill kernels; its compiler comes from the CUDA toolkit in the base image.
    assert '"cuda-tile==1.8.1"' in dockerfile
    # The final Torch reinstall must not leave CUDA Python with incompatible bindings.
    cuda_pin = dockerfile.rindex("cuda-python==13.0.3")
    assert dockerfile.rindex("pip install") < cuda_pin
    assert dockerfile.index("pip install --force-reinstall") < cuda_pin
    assert dockerfile.index("&& pip check", cuda_pin) > cuda_pin
    repair_step = dockerfile.index("&& python3.12 /tmp/trtmc-docker-image.py repair-cusparselt-wheel")
    assert cuda_pin < repair_step < dockerfile.index("&& pip check")
    assert "!tools/ci/docker_image.py" in (repository / ".dockerignore").read_text()

    import csv
    import hashlib
    from tools.ci import docker_image as repair

    info = tmp_path / "nvidia_cusparselt_cu13-0.8.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: nvidia-cusparselt-cu13\nVersion: 0.8.1\n")
    library = tmp_path / repair._LIBRARY
    library.parent.mkdir(parents=True)
    payload = bytearray(64)
    payload[:6] = b"\x7fELF\x02\x01"
    payload[18:20] = (183).to_bytes(2, "little")
    library.write_bytes(payload)
    monkeypatch.setattr(repair, "_LIBRARY_SIZE", len(payload))
    monkeypatch.setattr(repair, "_LIBRARY_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(repair.platform, "machine", lambda: "aarch64")
    distribution = repair.metadata.PathDistribution(info)
    monkeypatch.setattr(repair.metadata, "distribution", lambda _name: distribution)
    original = ("Wheel-Version: 1.0\n" + repair._BAD_TAG).encode()
    wheel = info / "WHEEL"
    wheel.write_bytes(original)
    original_record = f"{info.name}/WHEEL,{repair._record_hash(original)},{len(original)}\n"
    original_record += f"{repair._LIBRARY},{repair._record_hash(payload)},{len(payload)}\n"
    record = info / "RECORD"
    record.write_text(original_record)
    assert repair.repair_cusparselt_wheel()
    corrected = original.replace(repair._BAD_TAG.encode(), repair._GOOD_TAG.encode())
    assert wheel.read_bytes() == corrected
    assert library.read_bytes() == payload
    rows = list(csv.reader(io.StringIO(record.read_text())))
    assert rows[0][1:] == [repair._record_hash(corrected), str(len(corrected))]
    assert rows[1][1:] == [repair._record_hash(payload), str(len(payload))]
    assert not repair.repair_cusparselt_wheel()  # Already-correct metadata is unchanged.

    wheel.write_bytes(original)
    record.write_text(original_record)
    library.write_bytes(payload[:-1] + b"x")
    with pytest.raises(ValueError, match="library digest"):
        repair.repair_cusparselt_wheel()
    assert wheel.read_bytes() == original
    library.write_bytes(payload[:18] + b"\x3e\x00" + payload[20:])
    with pytest.raises(ValueError, match="AArch64 ELF"):
        repair.repair_cusparselt_wheel()
    assert wheel.read_bytes() == original
    library.write_bytes(payload)
    record.write_text(original_record.replace(repair._record_hash(original), "sha256=corrupt"))
    with pytest.raises(ValueError, match="disagrees with RECORD"):
        repair.repair_cusparselt_wheel()
    assert wheel.read_bytes() == original
    monkeypatch.setattr(repair.platform, "machine", lambda: "x86_64")
    assert not repair.repair_cusparselt_wheel()


def test_internal_ci_image_supports_embedded_workflow_shell_regressions() -> None:
    """Protected units need the same jq executable used by workflow scripts."""
    repository = Path(__file__).resolve().parents[2]
    dockerfile = (repository / "Dockerfile").read_text(encoding="utf-8")

    assert "      jq \\\n" in dockerfile


def test_source_quality_runs_complexity_before_other_checks() -> None:
    source = inspect.getsource(SourceQualityChecks.run)
    assert source.index("self.family_coverage()") < source.index("self.complexity()")
    assert source.index("self.complexity()") < source.index("self.lint_changed_files()")
    assert source.index("self.lint_changed_files()") < source.index("self.architecture_contracts()")


def test_source_quality_lints_only_files_that_still_exist(tmp_path: Path) -> None:
    (tmp_path / "kept.py").write_text("", encoding="utf-8")
    context = RecordingContext(tmp_path, {})
    context.run = lambda *_args, **_kwargs: SimpleNamespace(stdout="kept.py\ndeleted.py\n")

    assert SourceQualityChecks(context)._changed_files("base", "*.py") == ["kept.py"]


def test_retired_central_ci_modules_are_absent() -> None:
    repository = Path(__file__).resolve().parents[2]
    retired = (
        "coverage.py",
        "e2e_schedule.py",
        "e2e_scheduler.py",
        "gpu_lease.py",
        "isolation.py",
        "model_proof.py",
        "model_proof_inner.py",
        "model_proof_selection.py",
        "model_reference_cache.py",
        "selected_wheel.py",
        "validation.py",
    )
    assert not [name for name in retired if (repository / "tools/ci" / name).exists()]
    assert not (repository / "scripts/schedule_e2e.py").exists()


def test_internal_bridge_waits_for_the_exact_run_until_the_job_timeout() -> None:
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/internal-ci-bridge.yml"
    source = workflow.read_text(encoding="utf-8")
    assert "timeout-minutes: 360" in source
    wait = source.split("- name: Wait for the exact Internal CI result", 1)[1].split(
        "\n  publish:", 1
    )[0]
    assert "while true; do" in wait
    assert "poll_seconds=120" in wait and 'sleep "$poll_seconds"' in wait
    assert "seq " not in wait
    assert "gh run download" not in source
    assert "tools.public_failure" not in source
    assert "policy_sha" not in source
    assert "Protected failure details are not transferred to the public repository." in source


def _run_bridge_wait(
    tmp_path: Path, responses: list[str]
) -> tuple[subprocess.CompletedProcess, list[str], Path]:
    """Run the bridge wait step against a fake gh that answers the run polls with ``responses``."""
    path = Path(__file__).resolve().parents[2] / ".github/workflows/internal-ci-bridge.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    script = next(
        step["run"]
        for step in workflow["jobs"]["dispatch"]["steps"]
        if step["name"] == "Wait for the exact Internal CI result"
    )
    queue, calls, output = tmp_path / "responses", tmp_path / "calls", tmp_path / "output"
    queue.write_text("".join(f"{response}\n" for response in responses), encoding="utf-8")
    (tmp_path / "gh").write_text(
        "#!/usr/bin/env bash\n"
        'echo "gh $*" >> "$CALLS"\n'
        'if [[ "$*" == *" /rate_limit "* ]]; then echo $(( $(date +%s) + 300 )); exit 0; fi\n'
        'next=$(head -n 1 "$RESPONSES")\n'
        'tail -n +2 "$RESPONSES" > "$RESPONSES.rest" && mv "$RESPONSES.rest" "$RESPONSES"\n'
        'case "$next" in\n'
        '  rate) echo "gh: API rate limit exceeded for user ID 1." >&2; exit 1 ;;\n'
        '  missing) echo "gh: Not Found (HTTP 404)" >&2; exit 1 ;;\n'
        '  *) echo "$next" ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    (tmp_path / "sleep").write_text(
        '#!/usr/bin/env bash\necho "sleep $*" >> "$CALLS"\n', encoding="utf-8"
    )
    for fake in ("gh", "sleep"):
        (tmp_path / fake).chmod(0o755)
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CALLS": str(calls),
            "RESPONSES": str(queue),
            "RUN_ID": "7",
            "PRIVATE_CI_OWNER": "owner",
            "PRIVATE_CI_REPOSITORY": "repo",
            "GITHUB_OUTPUT": str(output),
            "RUNNER_TEMP": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result, calls.read_text(encoding="utf-8").splitlines(), output


def test_internal_bridge_waits_out_a_rate_limit_instead_of_failing_the_gate(tmp_path: Path) -> None:
    result, calls, output = _run_bridge_wait(
        tmp_path,
        ["rate", '{"status": "queued"}', '{"status": "completed", "conclusion": "success"}'],
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8") == "conclusion=success\n"
    assert "rate limit reached" in result.stdout
    sleeps = [int(call.split()[1]) for call in calls if call.startswith("sleep ")]
    # The first wait lasts until the token's reset instead of failing the gate.
    assert len(sleeps) == 2 and 290 <= sleeps[0] <= 305
    assert sleeps[1] == 120  # an ordinary poll


def test_internal_bridge_still_fails_on_other_api_errors(tmp_path: Path) -> None:
    result, calls, output = _run_bridge_wait(tmp_path, ["missing"])
    assert result.returncode != 0 and "Not Found" in result.stderr
    assert not output.exists() and not [call for call in calls if call.startswith("sleep ")]


def test_internal_bridge_remains_a_one_shot_maintainer_label_trigger() -> None:
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/internal-ci-bridge.yml"
    source = workflow.read_text(encoding="utf-8")

    assert "\n  pull_request_target:\n" in source
    assert "types: [labeled]" in source
    assert "github.event.label.name == 'run-internal-ci'" in source
    assert "maintain|admin" in source
    assert "issues/$PR_NUMBER/labels/run-internal-ci" in source
    assert "workflow_run:" not in source
    assert "Community CPU / Required must pass" in source
    assert "/actions/runs/$candidate_run/jobs?filter=latest&per_page=100" in source
    assert 'name == "Community CPU / Required"' in source
    assert '[ "$cpu_status" = "completed" ] && [ "$cpu_conclusion" = "success" ]' in source
    assert "/compare/$candidate_base...$base_sha?per_page=1" in source
    assert '.status == "ahead" and .merge_base_commit.sha == $base' in source
    assert '[ "$candidate_base" = "$base_sha" ]' in source
    assert '[ "$candidate_head" != "$head_sha" ]' in source
    assert '[ "$candidate_tree" = "$merge_tree" ] || continue' in source
    assert "Community CI must pass" not in source


def test_community_activity_alert_uses_only_trusted_external_metadata() -> None:
    path = (
        Path(__file__).resolve().parents[2] / ".github/workflows/community-activity-slack-alert.yml"
    )
    source = path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(source)
    ready = workflow["jobs"]["notify-ready-pr"]
    merge_ready = workflow["jobs"]["notify-merge-ready-pr"]
    activity = workflow["jobs"]["notify-activity"]

    events = workflow.get("on", workflow.get(True))
    assert events["workflow_run"]["workflows"] == [
        "Community CI",
        "PR Metadata",
        "TensorRT-Model-Connect Internal CI Bridge",
    ]
    assert "schedule" in events
    assert "workflow_dispatch" in events
    assert workflow["permissions"] == {}
    # Community CI sets a run-name, which becomes the run's name, so the gate must
    # identify its pull-request runs by the title they are actually given.
    assert "workflow_run.name" not in ready["if"]
    gate = re.search(r"display_title, '([^']+)'", ready["if"]).group(1)
    community_ci = yaml.safe_load(
        (path.parent / "community-ci.yml").read_text(encoding="utf-8")
    )
    assert gate in community_ci["run-name"]
    run_name_pattern = re.search(r"run_name_pattern='([^']+)'", source).group(1)
    title = f"PR #7 \u00b7 community CI \u00b7 head {'a' * 40} \u00b7 merge {'b' * 40}"
    assert re.match(run_name_pattern, title)
    assert "github.event.workflow_run.event == 'pull_request'" in ready["if"]
    assert "merge_revision_matches_tested" in source
    assert '[ "$current_base_sha" = "$tested_base_sha" ]' in source
    assert '[ "$current_head_sha" = "$HEAD_SHA" ]' in source
    assert '[ "$current_tree_sha" = "$tested_tree_sha" ]' in source
    assert '[ "$current_merge_sha" != "$MERGE_SHA" ]' not in source
    assert ready["permissions"] == {
        "actions": "read",
        "checks": "read",
        "contents": "read",
        "pull-requests": "read",
    }
    assert activity["permissions"] == {}
    assert ready["timeout-minutes"] == 7
    assert merge_ready["timeout-minutes"] == 10
    assert merge_ready["permissions"] == {
        "checks": "read",
        "pull-requests": "read",
        "statuses": "write",
    }
    assert merge_ready["concurrency"] == {
        "group": "slack-merge-ready-alerts",
        "cancel-in-progress": False,
    }
    merge_ready_script = merge_ready["steps"][0]["run"]
    for trusted in ("OWNER", "MEMBER", "COLLABORATOR"):
        assert f'.author_association != "{trusted}"' in merge_ready_script
    assert activity["timeout-minutes"] == 5
    assert all(
        "uses" not in step for job in (ready, merge_ready, activity) for step in job["steps"]
    )
    assert "actions/checkout" not in source

    condition = activity["if"]
    assert "github.repository == 'NVIDIA/TensorRT-Model-Connect'" in condition
    assert "github.event.sender.type != 'Bot'" in condition
    association_fields = {
        "issues": "github.event.issue.author_association",
        "issue_comment": "github.event.comment.author_association",
        "discussion": "github.event.discussion.author_association",
        "discussion_comment": "github.event.comment.author_association",
    }
    for event_name, association in association_fields.items():
        assert f"github.event_name == '{event_name}'" in condition
        for trusted in ("OWNER", "MEMBER", "COLLABORATOR"):
            assert f"{association} != '{trusted}'" in condition

    assert set(re.findall(r"secrets\.([A-Z][A-Z0-9_]*)", source)) == {
        "SLACK_COMMUNITY_ACTIVITY_WEBHOOK_URL"
    }
    post = activity["steps"][0]
    assert post["env"]["SLACK_WEBHOOK_URL"] == (
        "${{ secrets.SLACK_COMMUNITY_ACTIVITY_WEBHOOK_URL }}"
    )

    script = post["run"]
    assert "${{" not in script
    assert "External maintainer request" in script

    ready_script = ready["steps"][0]["run"]
    assert "· community CI · head" in ready_script
    assert "· merge" in ready_script
    assert "Unexpected Community CI run name" in ready_script
    assert "for attempt in {1..30}; do" in ready_script
    assert "sleep 10" in ready_script
    assert (
        ready_script.count(
            'current_merge_sha="$(jq -r ".merge_commit_sha // empty" <<<"$pr_json")"'
        )
        == 2
    )
    for check in ("Community CPU / Required", "PR Metadata / Required", "DCO"):
        assert check in ready_script
    assert "sort_by(.started_at) | last" in ready_script
    assert "External PR ready for maintainer" in ready_script
    merge_ready_script = merge_ready["steps"][0]["run"]
    assert "pulls?state=open&base=main" in merge_ready_script
    assert 'marker="Slack / Merge-ready alert #$number"' in merge_ready_script
    assert 'and .mergeable_state == "clean"' in merge_ready_script
    assert "TRTMC Internal CI / Automated premerge gate" in merge_ready_script
    assert "✅ PASS · PR ready to merge" in merge_ready_script
    assert "Merge-ready Slack notification delivered" in merge_ready_script
    assert 'if [ -z "$SLACK_WEBHOOK_URL" ]; then' in script
    assert 'gsub("&"; "&amp;")' in script
    assert 'gsub("<"; "&lt;")' in script
    assert 'gsub(">"; "&gt;")' in script
    assert "($title | slack_escape)" in script
    assert '" + $title +' not in script
    assert "curl --fail-with-body --silent --show-error" in script
    assert "--header 'Content-Type: application/json'" in script
    assert '--data "$payload"' in script
    assert '"$SLACK_WEBHOOK_URL"' in script


def test_dev_images_install_the_pinned_requirements_without_deleted_docs() -> None:
    repository = Path(__file__).resolve().parents[2]
    for name in ("Dockerfile.dev.aarch64", "Dockerfile.dev.x86"):
        source = (repository / name).read_text(encoding="utf-8")
        assert "COPY community-ci.txt" in source
        assert "source-build.md" not in source


def test_gpu_free_unit_scope_keeps_family_python_in_physical_jobs(tmp_path: Path) -> None:
    context = RecordingContext(
        tmp_path,
        {"TRTMC_CORE_BUILD_DIR": str(tmp_path / "core-build")},
    )

    UnitTestRunner(context).premerge()

    python_command = context.calls[2][0]
    assert python_command[:3] == ["python", "-m", "pytest"]
    assert python_command[3:9] == [
        "core/builder/tests",
        "apps/benchmark/trtmc_benchmark/tests",
        "examples/audio_streaming/test_audio_streaming.py",
        "examples/models/cosmos3/dual_spark/test_cosmos3_dual_spark_source.py",
        ("examples/models/nemotron_voicechat/full_duplex/test_voicechat_full_duplex_source.py"),
        "tools/tests",
    ]
    assert "families" not in python_command

    ctest_command = context.calls[5][0]
    assert "--no-tests=error" in ctest_command
    assert ctest_command[-2:] == ["--label-exclude", "gpu"]
    cmake_command = context.calls[3][0]
    assert "-DCMAKE_C_COMPILER_LAUNCHER=ccache" not in cmake_command
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" not in cmake_command

    source = inspect.getsource(UnitTestRunner)
    assert "TRTMC_PREMERGE_UNIT_SCOPE" not in source
    assert '"pytest"' in source
    assert '"not gpu and not trt"' in source
    assert '"cmake"' in source
    assert '"ctest"' in source
    assert '"--target"' not in source
    assert '"-R"' not in source
    assert "CMAKE_CUDA_COMPILER_LAUNCHER" not in source

    cpp_context = RecordingContext(
        tmp_path,
        {
            "TRTMC_CORE_BUILD_DIR": str(tmp_path / "core-build-ccache"),
            "CCACHE_DIR": "/work/ccache",
        },
    )
    UnitTestRunner(cpp_context).cpp_units()
    assert not any(cmd[:3] == ["python", "-m", "pytest"] for cmd, _ in cpp_context.calls)
    cpp_cmake = cpp_context.calls[2][0]
    assert "-DCMAKE_BUILD_TYPE=Release" in cpp_cmake
    assert "-DCMAKE_C_COMPILER_LAUNCHER=ccache" in cpp_cmake
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" in cpp_cmake
    assert cpp_context.calls[4][0][-3:] == ["--no-tests=error", "--label-exclude", "gpu"]

    py_context = RecordingContext(tmp_path, {})
    UnitTestRunner(py_context).python_units()
    assert len(py_context.calls) == 3
    assert py_context.calls[2][0][:3] == ["python", "-m", "pytest"]

    physical = inspect.getsource(E2ERunner._run)
    assert '"not gpu and not trt"' in physical
    assert '"test_e2e.py"' in physical
    assert '"trtmc-{family}-unit-junit.xml"' in physical
    assert '"gpu or trt"' in physical
    assert '"pip"' not in physical
    assert "requirements.txt" not in physical


def test_premerge_adds_physical_family_support_tests_without_expanding_runtime_scope(
    tmp_path: Path,
) -> None:
    support_paths = [
        "families/zeta/tests/test_support.py",
        "families/alpha/tests/test_support.py",
    ]
    excluded_paths = [
        "families/alpha/tests/test_runtime.py",
        "families/alpha/tests/test_unknown.py",
        "families/alpha/tests/gpu/test_support.py",
        "families/alpha/test_support.py",
        "other/tests/test_support.py",
    ]
    for name in (*support_paths, *excluded_paths):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Discovery fixture; not a runtime test.\n", encoding="utf-8")
    # A directory with the matching basename is not a test file.
    (tmp_path / "families/empty/tests/test_support.py").mkdir(parents=True)
    context = RecordingContext(tmp_path, {"TRTMC_CORE_BUILD_DIR": str(tmp_path / "core-build")})
    runner = UnitTestRunner(context)
    runner.premerge()
    python_commands = [command for command, _ in context.calls if command[:3] == ["python", "-m", "pytest"]]
    assert len(python_commands) == 1
    command = python_commands[0]
    assert command[9:11] == sorted(support_paths)
    assert all(name not in command for name in excluded_paths)
    assert "families/empty/tests/test_support.py" not in command
    assert "families" not in command
    assert command[command.index("-m", 3) + 1] == "not gpu and not trt"

    new_path = tmp_path / "families/new_owner/tests/test_support.py"
    new_path.parent.mkdir(parents=True)
    new_path.write_text("# A new family is discovered without editing CI lists.\n", encoding="utf-8")
    runner.premerge()
    python_commands = [command for command, _ in context.calls if command[:3] == ["python", "-m", "pytest"]]
    assert len(python_commands) == 2  # Still exactly one pytest invocation per premerge.
    assert python_commands[1][9:12] == sorted([*support_paths, str(new_path.relative_to(tmp_path))])
    assert python_commands[1][python_commands[1].index("-m", 3) + 1] == "not gpu and not trt"


def test_docker_ensure_builds_the_current_dockerfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    github_env = tmp_path / "github-env"
    manager = DockerImageManager(
        tmp_path,
        {"TRTMC_CI_IMAGE": "trtmc:test", "GITHUB_ENV": str(github_env)},
    )
    commands = []
    monkeypatch.setattr(
        manager.commands,
        "run",
        lambda command, **_kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )

    assert manager.ensure() == "trtmc:test"
    assert commands == [["docker", "build", "--file", "Dockerfile", "--tag", "trtmc:test", "."]]
    assert github_env.read_text() == "TRTMC_CI_IMAGE=trtmc:test\n"


def test_docker_ensure_defaults_to_the_tag_of_the_pinned_tensorrt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text('dependencies = ["tensorrt==12.0.1.5"]\n')
    (tmp_path / "Dockerfile").write_text('RUN pip install "tensorrt==12.0.1.5"\n')
    manager = DockerImageManager(tmp_path, {"GITHUB_ENV": str(tmp_path / "github-env")})
    commands = []
    monkeypatch.setattr(
        manager.commands,
        "run",
        lambda command, **_kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )

    assert manager.ensure() == "trtmc-ci:trt12.0"
    assert commands[0][-2] == "trtmc-ci:trt12.0"


def test_toolchain_identity_reads_the_pin_and_the_gating_dockerfile(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('dependencies = ["tensorrt==11.4.0.106"]\n')
    dockerfile = (
        "FROM nvidia/cuda:13.4.3-devel-ubuntu24.04@sha256:abc AS base\n"
        'RUN apt-get install "libnvinfer11=11.4.0.106-1+cuda13.4" '
        '"libnvinfer-dev=11.4.0.106-1+cuda13.4" "libnvonnxparsers-dev=11.4.0.106-1+cuda13.4"\n'
        'RUN pip install "tensorrt==11.4.0.106"\n'
        "RUN python -c \"import tensorrt; assert tensorrt.__version__ == '11.4.0.106'\"\n"
    )
    (tmp_path / "Dockerfile").write_text(dockerfile)

    assert toolchain_identity(tmp_path) == {
        "tensorrt": "11.4.0.106",
        "dockerfile_tensorrt": ["11.4.0.106"],
        "cuda": ["13.4"],
        "base_images": ["nvidia/cuda:13.4.3-devel-ubuntu24.04@sha256:abc"],
        "image": "trtmc-ci:trt11.4",
    }
    for old, new in (
        ("13.4.3-devel", "13.4.4-devel"),
        ('"libnvinfer-dev=11.4.0.106', '"libnvinfer-dev=11.4.1.1'),
    ):
        (tmp_path / "Dockerfile").write_text(dockerfile.replace(old, new))
        assert toolchain_identity(tmp_path) != {
            "tensorrt": "11.4.0.106",
            "dockerfile_tensorrt": ["11.4.0.106"],
            "cuda": ["13.4"],
            "base_images": ["nvidia/cuda:13.4.3-devel-ubuntu24.04@sha256:abc"],
            "image": "trtmc-ci:trt11.4",
        }


def test_toolchain_identity_requires_a_tensorrt_pin(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("dependencies = []\n")
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")

    with pytest.raises(CiError, match="does not pin tensorrt"):
        toolchain_identity(tmp_path)


def test_toolchain_identity_reports_missing_files_as_ci_errors(tmp_path: Path) -> None:
    with pytest.raises(CiError, match="cannot read the toolchain files"):
        toolchain_identity(tmp_path)


def test_container_does_not_chmod_the_shared_workspace() -> None:
    source = Path(inspect.getsourcefile(CiContainer)).read_text()
    assert '"chmod"' not in source


def test_hardened_container_mounts_ccache_read_only_by_default_and_validates_paths(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    runner_temp = tmp_path / "runner-temp"
    scratch = runner_temp / "scratch"
    ccache = runner_temp / "ccache"
    for path in (workspace, scratch, ccache):
        path.mkdir(parents=True)

    base_env = {
        "RUNNER_TEMP": str(runner_temp),
        "TRTMC_CI_WORKSPACE": str(workspace),
        "TRTMC_CI_IMAGE": "trtmc:test",
        "TRTMC_CI_CONTAINER_NAME": "trtmc-test",
        "TRTMC_CI_HARDENED": "true",
        "TRTMC_CI_SCRATCH_HOST": str(scratch),
        "TRTMC_CI_CCACHE_HOST": str(ccache),
    }
    options, mounts = CiContainer(base_env)._runtime_boundary()
    assert f"{ccache}:/work/ccache:ro" in mounts
    assert "CCACHE_DIR=/work/ccache" in options
    assert "CCACHE_TEMPDIR=/work/tmp/ccache-tmp" in options
    assert "CCACHE_CONFIGPATH=/etc/trtmc-ccache.conf" in options
    assert "CCACHE_READONLY=1" in options
    assert "CCACHE_NOSTATS=1" in options
    assert "CCACHE_MAXSIZE=1.5G" not in options

    rw_options, rw_mounts = CiContainer(
        {**base_env, "TRTMC_CI_CCACHE_WRITABLE": "true"}
    )._runtime_boundary()
    assert f"{ccache}:/work/ccache:rw" in rw_mounts
    assert "CCACHE_MAXSIZE=1.5G" in rw_options
    assert "CCACHE_READONLY=1" not in rw_options

    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(CiError, match="inside RUNNER_TEMP"):
        CiContainer({**base_env, "TRTMC_CI_CCACHE_HOST": str(outside)})._runtime_boundary()

    link = runner_temp / "ccache-link"
    link.symlink_to(ccache)
    with pytest.raises(CiError, match="must not be a symlink"):
        CiContainer({**base_env, "TRTMC_CI_CCACHE_HOST": str(link)})._runtime_boundary()

    with pytest.raises(CiError, match="separate from scratch"):
        CiContainer({**base_env, "TRTMC_CI_CCACHE_HOST": str(scratch)})._runtime_boundary()


def test_trusted_container_mounts_hugging_face_caches_read_only(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    cache = tmp_path / "cache"
    nested_cache = cache / "hub"
    modules_cache = tmp_path / "modules"
    runtime = tmp_path / "runtime"
    model = tmp_path / "model"
    for path in (workspace, nested_cache, modules_cache, runtime, model):
        path.mkdir(parents=True)
    container = CiContainer(
        {
            "TRTMC_CI_WORKSPACE": str(workspace),
            "TRTMC_CI_IMAGE": "trtmc:test",
            "TRTMC_CI_CONTAINER_NAME": "trtmc-test",
            "HF_HOME": str(cache),
            "HF_HUB_CACHE": str(nested_cache),
            "HUGGINGFACE_HUB_CACHE": str(cache),
            "HF_MODULES_CACHE": str(modules_cache),
            "TRTMC_RUNTIME_ROOT": str(runtime),
            "TRTMC_ALPHA_MODEL_DIR": str(model),
        }
    )

    _options, mounts = container._runtime_boundary()
    specifications = set(mounts[1::2])

    assert f"{cache}:{cache}:ro" in specifications
    assert f"{modules_cache}:{modules_cache}" in specifications
    assert f"{nested_cache}:{nested_cache}" not in specifications
    assert f"{runtime}:{runtime}" in specifications
    assert f"{model}:{model}" in specifications
    assert not any(
        specification.startswith(f"{cache}:{cache}") and not specification.endswith(":ro")
        for specification in specifications
    )


def test_workspace_local_hub_state_uses_the_workspace_mount(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    hub = tmp_path / "hub"
    workspace.mkdir()
    hub.mkdir()
    container = CiContainer(
        {
            "TRTMC_CI_WORKSPACE": str(workspace),
            "TRTMC_CI_IMAGE": "trtmc:test",
            "HF_HOME": str(workspace / ".ci/hf-home"),
            "HF_HUB_CACHE": str(hub),
            "HUGGINGFACE_HUB_CACHE": str(hub),
            "HF_MODULES_CACHE": str(workspace / ".ci/hf-modules"),
        }
    )
    (workspace / ".ci/hf-home").mkdir(parents=True)
    (workspace / ".ci/hf-modules").mkdir(parents=True)

    _options, mounts = container._runtime_boundary()

    assert mounts == ["-v", f"{hub}:{hub}:ro"]


def test_source_archive_carries_base_and_family_requirements(tmp_path: Path) -> None:
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements/base.txt").write_text("build\n")
    family = tmp_path / "families/alpha"
    family.mkdir(parents=True)
    (family / "model.py").write_text("def build(request, writer): pass\n")
    (family / "requirements.txt").write_text("family-dependency\n")
    archive_path = tmp_path / "package.tar.gz"

    def write_archive(paths: tuple[str, ...]) -> None:
        with tarfile.open(archive_path, "w:gz") as archive:
            for path in paths:
                payload = b"content\n"
                member = tarfile.TarInfo(f"package-0.1/{path}")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))

    write_archive(("requirements/base.txt",))
    with pytest.raises(CiError, match="dependency declarations are missing"):
        SourceArchiveValidator(CiContext(tmp_path, {})).validate([archive_path])

    write_archive(("requirements/base.txt", "families/alpha/requirements.txt"))
    SourceArchiveValidator(CiContext(tmp_path, {})).validate([archive_path])


@pytest.mark.parametrize("executor", ["python", "native"])
def test_wheel_validation_requires_exact_new_payload(tmp_path: Path, executor: str) -> None:
    family_names = ("alpha", "beta", "gamma")
    for family in family_names:
        root = tmp_path / "families" / family
        root.mkdir(parents=True)
        (root / "model.py").write_text("def build(request, writer): pass\n")
    wheel = tmp_path / "package.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tensorrt_model_connect/__init__.py", "")
        archive.writestr("tensorrt_model_connect/__main__.py", "def main(): pass\n")
        archive.writestr("trtmc_benchmark/__init__.py", "")
        server_source = tmp_path / "apps/server/python/trtmc_server/__init__.py"
        server_source.parent.mkdir(parents=True)
        server_source.write_text("")
        archive.writestr("trtmc_server/__init__.py", "")
        archive.writestr("families/__init__.py", "")
        archive.writestr("tensorrt_model_connect/bin/trtmc", "")
        archive.writestr("tensorrt_model_connect/bin/trtmc-server", "")
        archive.writestr("tensorrt_model_connect/bin/trtmc_benchmark_worker", "")
        archive.writestr("tensorrt_model_connect/bin/trtmc_dataset_benchmark", "")
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_core.so", "")
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_runtime.so", "")
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_c.so", "")
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_c.so.1", "")
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_backend_trt.so", "")
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_byok_tvm_ffi.so", "")
        archive.writestr(
            "package-0.1.dist-info/entry_points.txt",
            "[console_scripts]\ntrtmc = tensorrt_model_connect.__main__:main\n"
            "trtmc-bench = trtmc_benchmark.cli:main\n"
            "trtmc-server = trtmc_server.cli:main\n",
        )
        archive.writestr(
            "package-0.1.dist-info/METADATA",
            "Metadata-Version: 2.4\n"
            "Name: package\n"
            "Version: 0.1\n"
            "Provides-Extra: cutedsl\n"
            "Provides-Extra: edgellm\n"
            "Provides-Extra: serve\n"
            "Provides-Extra: test\n",
        )
        for name in ("trtmc.h", "trtmc.hpp"):
            archive.writestr(f"tensorrt_model_connect/include/trtmc/{name}", "")
        for name in ("span.h", "family_factory.h"):
            archive.writestr(f"tensorrt_model_connect/include/trtmc/runtime/{name}", "")
        for name in (
            "trtmcConfig.cmake",
            "trtmcConfigVersion.cmake",
            "trtmcTargets.cmake",
            "trtmcRuntimeTargets.cmake",
        ):
            archive.writestr(f"tensorrt_model_connect/share/cmake/trtmc/{name}", "")
        for family in family_names:
            archive.writestr(
                f"families/{family}/model.py",
                (tmp_path / "families" / family / "model.py").read_bytes(),
            )
            archive.writestr(f"tensorrt_model_connect/bin/libtrtmc_model_{family}.so", "")

    WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])

    for missing_name, message in (
        ("tensorrt_model_connect/bin/libtrtmc_c.so.1", "native package is missing"),
        ("tensorrt_model_connect/include/trtmc/trtmc.hpp", "public SDK is missing"),
        ("tensorrt_model_connect/share/cmake/trtmc/trtmcTargets.cmake", "public SDK is missing"),
        (
            "tensorrt_model_connect/include/trtmc/runtime/family_factory.h",
            "runtime plugin SDK is missing",
        ),
        (
            "tensorrt_model_connect/share/cmake/trtmc/trtmcRuntimeTargets.cmake",
            "runtime plugin SDK is missing",
        ),
        ("tensorrt_model_connect/__main__.py", "console launcher is missing"),
        ("package-0.1.dist-info/entry_points.txt", "console entrypoints are missing"),
    ):
        missing_wheel = tmp_path / "missing.whl"
        with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(missing_wheel, "w") as output:
            for entry in source.infolist():
                if entry.filename != missing_name:
                    output.writestr(entry, source.read(entry.filename))
        with pytest.raises(CiError, match=message):
            WheelArchiveValidator(CiContext(tmp_path, {})).validate([missing_wheel])

    for name, payload, message in (
        ("package-0.1.data/scripts/trtmc", "native", "must not be duplicated"),
        ("package-0.1.data/scripts/libtrtmc_c.so.1", "library", "must not be duplicated"),
        ("package-0.1.dist-info/entry_points.txt",
         "[console_scripts]\ntrtmc-bench = trtmc_benchmark.cli:main\n",
         "trtmc console entrypoint is missing"),
        ("package-0.1.dist-info/entry_points.txt",
         "[console_scripts]\ntrtmc = other_module:main\n"
         "trtmc-bench = trtmc_benchmark.cli:main\n", "trtmc console entrypoint is missing"),
    ):
        invalid = tmp_path / "invalid-entrypoint.whl"
        with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(invalid, "w") as output:
            for entry in source.infolist():
                if entry.filename != name:
                    output.writestr(entry, source.read(entry.filename))
            output.writestr(name, payload)
        with pytest.raises(CiError, match=message):
            WheelArchiveValidator(CiContext(tmp_path, {})).validate([invalid])

    typed_header = tmp_path / "core/api/include/trtmc/tasks/image.h"
    typed_header.parent.mkdir(parents=True)
    typed_header.write_text("/* typed image API */\n")
    with pytest.raises(CiError, match="public SDK is missing"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr(
            "tensorrt_model_connect/include/trtmc/tasks/image.h", typed_header.read_bytes()
        )

    runtime_header = tmp_path / "core/runtime/include/trtmc/internal/extra.h"
    runtime_header.parent.mkdir(parents=True)
    runtime_header.write_text("/* internal plugin header */\n")
    with pytest.raises(CiError, match="runtime plugin SDK is missing"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr(
            "tensorrt_model_connect/include/trtmc/internal/extra.h", runtime_header.read_bytes()
        )

    corrupt = tmp_path / "corrupt.whl"
    with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(corrupt, "w") as output:
        for entry in source.infolist():
            payload = source.read(entry.filename)
            if entry.filename == "families/alpha/model.py":
                payload = b"def build(request, writer):\n    raise RuntimeError('corrupt')\n"
            output.writestr(entry, payload)
    with pytest.raises(CiError, match="family Python files differ from Source"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([corrupt])

    helper = tmp_path / "families/alpha/helper.py"
    helper.write_text("VALUE = 1\n")
    with pytest.raises(CiError, match="family Python files are missing"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
    helper.unlink()

    requirements = tmp_path / "families/alpha/requirements.txt"
    requirements.write_text("family-dependency\n")
    with pytest.raises(CiError, match="family build data is missing"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("families/alpha/requirements.txt", "family-dependency\n")

    declaration = tmp_path / "families/alpha/cli.json"
    declaration.write_text(json.dumps({"version": 1, "commands": [{"executor": executor}]}))
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("families/alpha/cli.json", declaration.read_bytes())
    with pytest.raises(CiError, match="family CLI declaration is missing"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr(
            "tensorrt_model_connect/bin/families/alpha/cli.json", declaration.read_bytes()
        )
    if executor == "native":
        with pytest.raises(CiError, match="family CLI adapter set does not match"):
            WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("tensorrt_model_connect/bin/libtrtmc_cli_alpha.so", "adapter")
    WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
    unexpected_cli = tmp_path / "unexpected-cli.whl"
    shutil.copyfile(wheel, unexpected_cli)
    with zipfile.ZipFile(unexpected_cli, "a") as archive:
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_cli_beta.so", "unexpected")
    with pytest.raises(CiError, match="family CLI adapter set does not match"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([unexpected_cli])
    for changed in ("families/alpha/cli.json", "tensorrt_model_connect/bin/families/alpha/cli.json"):
        corrupt_cli = tmp_path / "corrupt-cli.whl"
        with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(corrupt_cli, "w") as output:
            for entry in source.infolist():
                payload = b'{"version":2}' if entry.filename == changed else source.read(entry)
                output.writestr(entry, payload)
        with pytest.raises(CiError, match="family CLI declaration differs from Source"):
            WheelArchiveValidator(CiContext(tmp_path, {})).validate([corrupt_cli])

    benchmark_asset = tmp_path / "families/alpha/tests/data/input.txt"
    benchmark_asset.parent.mkdir(parents=True)
    benchmark_asset.write_text("input\n")
    with pytest.raises(CiError, match="benchmark catalog is missing"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])
    benchmark_asset.unlink()

    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_backend_trt_rtx.so", "")
    WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])

    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("tensorrt_model_connect/bin/libtrtmc_backend_trt_11_1.so", "")
    with pytest.raises(CiError, match="unaliased"):
        WheelArchiveValidator(CiContext(tmp_path, {})).validate([wheel])


@pytest.mark.parametrize("library", ["libtrtmc_model_beta.so", "libtrtmc_cli_alpha.so"])
def test_native_validation_rejects_unresolved_family_symbols(tmp_path: Path, library: str) -> None:
    def compile_library(name: str, source: str) -> None:
        source_path = tmp_path / f"{name}.c"
        source_path.write_text(source)
        subprocess.run(
            ["cc", "-shared", "-fPIC", source_path, "-o", tmp_path / name],
            check=True,
        )

    compile_library("libtrtmc_core.so", "void core_symbol(void) {}\n")
    compile_library("libtrtmc_runtime.so", "void runtime_symbol(void) {}\n")
    compile_library("libtrtmc_c.so.1", "void api_symbol(void) {}\n")
    compile_library("libtrtmc_backend_trt.so", "void backend_symbol(void) {}\n")
    compile_library("libtrtmc_byok_tvm_ffi.so", "void byok_symbol(void) {}\n")
    compile_library("libtrtmc_model_alpha.so", "void alpha_symbol(void) {}\n")
    compile_library("libtrtmc_model_beta.so", "void beta_symbol(void) {}\n")
    compile_library("libtrtmc_cli_alpha.so", "void cli_symbol(void) {}\n")
    declaration = tmp_path / "families/alpha/cli.json"
    declaration.parent.mkdir(parents=True)
    declaration.write_text('{"version":1,"commands":[{"executor":"native"}]}')
    load_native_libraries(tmp_path, ("alpha", "beta"))

    compile_library(
        library,
        "extern void missing_symbol(void); void beta_symbol(void) { missing_symbol(); }\n",
    )
    with pytest.raises(CiError, match="undefined symbol: missing_symbol"):
        load_native_libraries(tmp_path, ("alpha", "beta"))


def test_sdk_package_component_configuration(tmp_path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    prefix = tmp_path / "installed"
    config = prefix / "share/cmake/trtmc"
    config.mkdir(parents=True)
    (config / "trtmcTargets.cmake").write_text("add_library(trtmc::c INTERFACE IMPORTED)\n")
    producer = tmp_path / "producer"
    producer.mkdir()
    (producer / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(package_config LANGUAGES NONE)\n"
        "include(CMakePackageConfigHelpers)\n"
        "configure_package_config_file(\n"
        f'  "{repository / "cmake/trtmcConfig.cmake.in"}"\n'
        f'  "{config / "trtmcConfig.cmake"}"\n'
        "  INSTALL_DESTINATION share/cmake/trtmc)\n"
    )
    subprocess.run(
        ["cmake", "-S", str(producer), "-B", str(tmp_path / "producer-build")],
        check=True, capture_output=True, text=True,
    )
    def configure(name: str, body: str) -> subprocess.CompletedProcess[str]:
        consumer = tmp_path / name
        consumer.mkdir()
        (consumer / "CMakeLists.txt").write_text(
            f"cmake_minimum_required(VERSION 3.20)\nproject({name} LANGUAGES NONE)\n{body}"
        )
        return subprocess.run(
            ["cmake", "-S", str(consumer), "-B", str(consumer / "build"),
             f"-DCMAKE_PREFIX_PATH={prefix}", "-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE"],
            check=False, capture_output=True, text=True,
        )

    for component in ("", "sdk", "unknown"):
        requested = f" COMPONENTS {component}" if component else ""
        completed = configure(
            component or "default",
            f"find_package(trtmc CONFIG REQUIRED{requested})\n"
            'if(NOT TARGET trtmc::c)\n  message(FATAL_ERROR "public SDK target missing")\nendif()\n',
        )
        assert (completed.returncode != 0) if component == "unknown" else (completed.returncode == 0)

    # SDK-only install requesting required runtime fails before CUDAToolkit lookup.
    missing_runtime = configure(
        "runtime_missing", "find_package(trtmc CONFIG REQUIRED COMPONENTS runtime)\n"
    )
    assert missing_runtime.returncode != 0
    combined = missing_runtime.stdout + missing_runtime.stderr
    assert "not installed in this trtmc prefix" in combined
    assert "CUDAToolkit" not in combined

    # OPTIONAL_COMPONENTS runtime on SDK-only install succeeds without CUDA.
    optional_result = configure(
        "runtime_optional",
        "find_package(trtmc CONFIG REQUIRED COMPONENTS sdk OPTIONAL_COMPONENTS runtime)\n"
        'if(trtmc_runtime_FOUND)\n  message(FATAL_ERROR "trtmc_runtime_FOUND must be FALSE")\nendif()\n',
    )
    assert optional_result.returncode == 0, optional_result.stdout + optional_result.stderr

    # With trtmcRuntimeTargets.cmake installed (wheel / full prefix), sdk and optional-runtime
    # consumers stay CUDA-free.
    (config / "trtmcRuntimeTargets.cmake").write_text(
        "add_library(trtmc::trtmc_core INTERFACE IMPORTED)\n"
        "add_library(trtmc::trtmc_runtime INTERFACE IMPORTED)\n"
    )
    for name, body in (
        (
            "sdk_with_rt_default",
            "find_package(trtmc CONFIG REQUIRED)\n"
            'if(NOT TARGET trtmc::c)\n  message(FATAL_ERROR "public SDK target missing")\nendif()\n',
        ),
        (
            "sdk_with_rt_sdk",
            "find_package(trtmc CONFIG REQUIRED COMPONENTS sdk)\n"
            'if(NOT TARGET trtmc::c)\n  message(FATAL_ERROR "public SDK target missing")\nendif()\n',
        ),
        (
            "sdk_with_rt_optional",
            "find_package(trtmc CONFIG REQUIRED COMPONENTS sdk OPTIONAL_COMPONENTS runtime)\n"
            'if(trtmc_runtime_FOUND)\n  message(FATAL_ERROR "trtmc_runtime_FOUND must be FALSE")\nendif()\n',
        ),
    ):
        sdk_res = configure(name, body)
        assert sdk_res.returncode == 0, sdk_res.stdout + sdk_res.stderr


@pytest.mark.parametrize(
    "broken", (None, "header", "cuda_dependency", "library", "cpp_wrapper", "cpp_runtime")
)
def test_installed_sdk_builds_plain_c_and_cpp_without_cuda(
    tmp_path: Path, broken: str | None
) -> None:
    prefix = tmp_path / "installed"
    include = prefix / "include/trtmc"
    config = prefix / "share/cmake/trtmc"
    include.mkdir(parents=True)
    config.mkdir(parents=True)
    (prefix / "bin").mkdir()
    repository = Path(__file__).resolve().parents[2]
    shutil.copytree(repository / "core/api/include", prefix / "include", dirs_exist_ok=True)
    (include / "runtime").mkdir()
    shutil.copy2(
        repository / "core/runtime/include/trtmc/runtime/span.h", include / "runtime/span.h"
    )
    if broken == "header":
        (include / "trtmc.hpp").unlink()
    elif broken == "cpp_wrapper":
        (include / "trtmc.hpp").write_text("#include <trtmc/trtmc.h>\n")
    version = "{0, 0}" if broken == "cpp_runtime" else '{"fixture", 7}'
    library_source = tmp_path / "api.c"
    library_source.write_text(
        "#include <trtmc/trtmc.h>\n"
        f"static trtmc_string_view version(void) {{ return (trtmc_string_view){version}; }}\n"
        "trtmc_status trtmc_get_api(uint32_t major, uint32_t minor, const trtmc_core_api_v1 **out) {\n"
        "    static trtmc_core_api_v1 table = {0};\n"
        "    table.header.major = 1; table.header.minor = 0;\n"
        "    table.header.byte_size = sizeof(table); table.runtime_version = version;\n"
        "    (void)major; (void)minor; *out = &table; return TRTMC_OK;\n"
        "}\n"
    )
    if broken != "library":
        subprocess.run(
            [
                "cc",
                "-shared",
                "-fPIC",
                "-I",
                prefix / "include",
                library_source,
                "-Wl,-soname,libtrtmc_c.so.1",
                "-o",
                prefix / "bin/libtrtmc_c.so.1",
            ],
            check=True,
        )
    (config / "trtmcConfig.cmake").write_text(
        ("find_package(CUDAToolkit REQUIRED)\n" if broken == "cuda_dependency" else "")
        + 'get_filename_component(_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)\n'
        "add_library(trtmc::c SHARED IMPORTED)\n"
        "set_target_properties(trtmc::c PROPERTIES\n"
        '  IMPORTED_LOCATION "${_prefix}/bin/libtrtmc_c.so.1"\n'
        '  INTERFACE_INCLUDE_DIRECTORIES "${_prefix}/include")\n'
    )
    if broken:
        with pytest.raises(CiError, match="installed public SDK consumer failed"):
            validate_installed_sdk(prefix)
    else:
        validate_installed_sdk(prefix)


@pytest.mark.parametrize(
    "broken", (None, "header", "library", "version_macro", "runtime_target", "missing_runtime")
)
def test_installed_runtime_builds_out_of_tree_plugin(
    tmp_path: Path, broken: str | None
) -> None:
    prefix = tmp_path / "installed"
    include = prefix / "include/trtmc"
    config = prefix / "share/cmake/trtmc"
    include.mkdir(parents=True)
    config.mkdir(parents=True)
    (prefix / "bin").mkdir()
    repository = Path(__file__).resolve().parents[2]
    shutil.copytree(repository / "core/runtime/include", prefix / "include", dirs_exist_ok=True)
    if broken == "header":
        (include / "runtime/family_factory.h").unlink()
    core_source = tmp_path / "core.c"
    core_source.write_text("void trtmc_core_fixture(void) {}\n")
    if broken != "library":
        subprocess.run(
            [
                "cc",
                "-shared",
                "-fPIC",
                core_source,
                "-o",
                prefix / "bin/libtrtmc_core.so",
            ],
            check=True,
        )
    version_def = "" if broken == "version_macro" else '  INTERFACE_COMPILE_DEFINITIONS "TRTMC_RUNTIME_VERSION_STRING=\\"0.1.0\\""\n'
    runtime_target = (
        ""
        if broken == "runtime_target"
        else "add_library(trtmc::trtmc_runtime INTERFACE IMPORTED)\n"
    )
    if broken != "missing_runtime":
        (config / "trtmcRuntimeTargets.cmake").write_text(
            "add_library(trtmc::trtmc_core SHARED IMPORTED)\n"
            "set_target_properties(trtmc::trtmc_core PROPERTIES\n"
            '  IMPORTED_LOCATION "${_prefix}/bin/libtrtmc_core.so"\n'
            '  INTERFACE_INCLUDE_DIRECTORIES "${_prefix}/include"\n'
            + version_def
            + ")\n"
            + runtime_target
        )
    (config / "trtmcConfig.cmake").write_text(
        'get_filename_component(_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)\n'
        'if("runtime" IN_LIST trtmc_FIND_COMPONENTS)\n'
        '  if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/trtmcRuntimeTargets.cmake")\n'
        "    set(trtmc_runtime_FOUND FALSE)\n"
        "    set(trtmc_FOUND FALSE)\n"
        "    return()\n"
        "  endif()\n"
        '  include("${CMAKE_CURRENT_LIST_DIR}/trtmcRuntimeTargets.cmake")\n'
        "  set(trtmc_runtime_FOUND TRUE)\n"
        "endif()\n"
    )
    if broken:
        with pytest.raises(CiError, match="installed runtime plugin consumer failed"):
            validate_installed_runtime(prefix)
    else:
        validate_installed_runtime(prefix)


def test_family_staging_preserves_product_files_and_excludes_references(tmp_path: Path, monkeypatch) -> None:
    import runpy
    import sys

    # The staging function uses only pathlib/shutil. CPU CI does not install
    # Conan, so isolate the recipe's unrelated build-tool imports here.
    with monkeypatch.context() as patch:
        for name, module in {
            "conan": SimpleNamespace(ConanFile=object),
            "conan.errors": SimpleNamespace(ConanException=RuntimeError),
            "conan.tools.cmake": SimpleNamespace(CMake=None, CMakeToolchain=None, cmake_layout=None),
            "conan.tools.files": SimpleNamespace(copy=None),
        }.items():
            patch.setitem(sys.modules, name, module)
        recipe = runpy.run_path(str(Path(__file__).resolve().parents[2] / "conanfile.py"))
    _package_families = recipe["_package_families"]

    source, package = tmp_path / "source", tmp_path / "package"
    files = {
        "__init__.py": "",
        "alpha/model.py": "def build(): pass\n",
        "alpha/requirements.txt": "numpy\n",
        "alpha/native_plugins/kernel.cu": "// build input\n",
        "alpha/tests/test_model.py": "def test_shape(): pass\n",
        "alpha/tests/reference/adapter.py": "import torch\n",
        "alpha/tests/requirements.txt": "torch>=2.6\n",
        "alpha/__pycache__/model.pyc": "cache",
    }
    for name, text in files.items():
        path = source / "families" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _package_families(source, package)
    actual = {p.relative_to(package / "families").as_posix()
              for p in (package / "families").rglob("*") if p.is_file()}
    assert actual == {"__init__.py", "alpha/model.py", "alpha/requirements.txt",
                      "alpha/native_plugins/kernel.cu", "alpha/tests/test_model.py"}
    for name in actual:
        assert (package / "families" / name).read_text() == files[name]


def test_wheel_validation_rejects_a_leaked_test_reference(tmp_path: Path) -> None:
    family = tmp_path / "families/alpha"
    family.mkdir(parents=True)
    (family / "model.py").write_text("def build(): pass\n")
    wheel = tmp_path / "leaked.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("families/alpha/tests/reference/adapter.py", "import torch\n")
    validator = WheelArchiveValidator(SimpleNamespace(repository=tmp_path))
    with pytest.raises(CiError, match="isolated test references are packaged"):
        validator.validate([wheel])


def _reference_declaration(repository, value="isolated"):
    tests = repository / "families/alpha/tests"
    (tests / "manifests").mkdir(parents=True)
    (tests / "manifests/case.json").write_text(json.dumps({"reference_environment": value}))
    (tests / "requirements.txt").write_text("reference-probe==1.0\n")
    return tests


def _reference_wheel(directory):
    directory.mkdir()
    destination = directory / "reference_probe-1.0-py3-none-any.whl"
    prefix = "reference_probe-1.0.dist-info/"
    entries = {
        "reference_probe.py": 'VALUE = "reference"\n',
        prefix + "METADATA": "Metadata-Version: 2.1\nName: reference-probe\nVersion: 1.0\n",
        prefix
        + "WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    entries[prefix + "RECORD"] = "".join(name + ",,\n" for name in [*entries, prefix + "RECORD"])
    with zipfile.ZipFile(destination, "w") as archive:
        for name, contents in entries.items():
            archive.writestr(name, contents)


def test_reference_overrides_stay_local_and_base_packages_are_reused_offline(tmp_path, monkeypatch):
    _reference_declaration(tmp_path)
    base = tmp_path / "base-packages"
    base.mkdir()
    (base / "reference_probe.py").write_text('VALUE = "builder"\n')
    (base / "shared_tensor_stack.py").write_text('VALUE = "reused"\n')
    monkeypatch.setattr(reference, "_base_site_packages", lambda: [str(base)])
    wheelhouse = tmp_path / "wheels"
    _reference_wheel(wheelhouse)
    environment = dict(os.environ, MODEL="alpha", PIP_NO_INDEX="1", PIP_FIND_LINKS=str(wheelhouse))
    environment.pop("TRTMC_CI_STATE_DIR", None)
    context = CiContext(tmp_path, environment)
    reference.ReferenceEnvironment(context).prepare_selected()
    python = reference.prepared_python(tmp_path, "alpha", environment)
    output = subprocess.check_output(
        [
            str(python),
            "-c",
            "import reference_probe, shared_tensor_stack; print(reference_probe.VALUE, shared_tensor_stack.VALUE)",
        ],
        text=True,
        env=dict(environment, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PIP_NO_INDEX="1"),
    )
    assert output.strip() == "reference reused"
    builder = subprocess.check_output(
        [sys.executable, "-c", "import reference_probe; print(reference_probe.VALUE)"],
        text=True,
        env=dict(environment, PYTHONPATH=str(base)),
    )
    assert builder.strip() == "builder"
    assert python.parent.parent == tmp_path / ".ci/reference/alpha"
    (tmp_path / "families/alpha/tests/requirements.txt").write_text("reference-probe==2.0\n")
    with pytest.raises(CiError, match="stale"):
        reference.prepared_python(tmp_path, "alpha", environment)


def test_setup_prepares_only_the_selected_opted_in_family(tmp_path, monkeypatch):
    _reference_declaration(tmp_path)
    commands = []
    context = CiContext(tmp_path, {"MODEL": "beta"})
    monkeypatch.setattr(context, "run", lambda *args, **kwargs: commands.append(args))
    reference.ReferenceEnvironment(context).prepare_selected()
    context.env.pop("MODEL")
    reference.ReferenceEnvironment(context).prepare_selected()
    context.env["MODEL"] = "alpha"
    (tmp_path / "families/alpha/tests/manifests/case.json").write_text("{}")
    reference.ReferenceEnvironment(context).prepare_selected()
    assert not commands


def test_reference_build_packages_use_the_prepared_environment(tmp_path, monkeypatch):
    tests = _reference_declaration(tmp_path)
    configuration = tests / "reference-build.json"
    configuration.write_text(json.dumps({
        "packages": ["reference-probe==1.0"],
        "jobs_env": "PROBE_N_WORKERS",
    }))
    wheelhouse = tmp_path / "wheels"
    _reference_wheel(wheelhouse)
    context = CiContext(tmp_path, {"MODEL": "alpha", "PIP_NO_INDEX": "1", "PIP_FIND_LINKS": str(wheelhouse)})
    commands = []
    run = context.run

    def record(command, **kwargs):
        if list(command[1:3]) == ["-m", "pip"]:
            commands.append((command, kwargs))
            # The offline fixture has a wheel. Exercise the real installer and
            # receipt checks while recording the source-only install flag.
            command = [item for item in command if item != "--no-binary=:all:"]
        return run(command, **kwargs)

    monkeypatch.setattr(context, "run", record)
    reference.ReferenceEnvironment(context).prepare_selected()
    base, build = commands
    assert "--requirement" in base[0]
    assert {
        "--no-build-isolation",
        "--ignore-installed",
        "--no-deps",
        "--no-binary=:all:",
        "--no-cache-dir",
    }.issubset(build[0])
    updates = build[1]["updates"]
    assert updates["CUDA_VISIBLE_DEVICES"] == ""
    assert updates["PROBE_N_WORKERS"] == "4"
    assert Path(updates["PATH"].split(os.pathsep)[0]) == Path(build[0][0]).absolute().parent
    python = reference.prepared_python(tmp_path, "alpha", context.env)
    receipt = python.parent.parent / "ready.json"
    ready = json.loads(receipt.read_text())
    stale = {**ready, "native_provenance": {**ready["native_provenance"], "torch_record": "stale"}}
    receipt.write_text(json.dumps(stale))
    with pytest.raises(CiError, match="stale"):
        reference.prepared_python(tmp_path, "alpha", context.env)
    receipt.write_text(json.dumps(ready))

    configuration.write_text(json.dumps({
        "packages": ["reference-probe==2.0"],
        "jobs_env": "PROBE_N_WORKERS",
    }))
    with pytest.raises(CiError, match="stale"):
        reference.prepared_python(tmp_path, "alpha", context.env)


@pytest.mark.parametrize("family", ["../alpha", "alpha/beta", "ALPHA", "alpha;true"])
def test_invalid_family_is_rejected_before_running_commands(tmp_path, family):
    with pytest.raises(CiError, match="Invalid reference family"):
        reference.ReferenceEnvironment(CiContext(tmp_path, {"MODEL": family})).prepare_selected()


def test_missing_requirements_fail_before_environment_creation(tmp_path):
    tests = _reference_declaration(tmp_path)
    (tests / "requirements.txt").unlink()
    with pytest.raises(CiError, match="requirements are missing"):
        reference.ReferenceEnvironment(CiContext(tmp_path, {"MODEL": "alpha"})).prepare_selected()
    assert not (tmp_path / ".ci").exists()


def test_failed_install_does_not_leave_a_ready_environment(tmp_path):
    _reference_declaration(tmp_path)
    directory = tmp_path / ".ci/reference/alpha"
    directory.mkdir(parents=True)
    (directory / "ready.json").write_text('{"requirements":"old"}')
    context = CiContext(tmp_path, dict(os.environ, MODEL="alpha", PIP_NO_INDEX="1"))
    with pytest.raises(CiError, match="Command failed"):
        reference.ReferenceEnvironment(context).prepare_selected()
    assert not (directory / "ready.json").exists()
    with pytest.raises(CiError, match="not prepared"):
        reference.prepared_python(tmp_path, "alpha", context.env)


def test_family_selector_reaches_only_trusted_container_setup(tmp_path):
    environment = {"TRTMC_CI_WORKSPACE": str(tmp_path), "TRTMC_CI_IMAGE": "base", "MODEL": "alpha"}
    assert "MODEL=alpha" in CiContainer(environment)._environment_arguments()
    assert (
        "MODEL=alpha"
        not in CiContainer(dict(environment, TRTMC_CI_HARDENED="true"))._environment_arguments()
    )
    pipeline = CiPipeline(CiContext(tmp_path, environment))
    assert [name for name, _ in pipeline.stages["setup"]] == [
        "Install and verify native wheel",
        "Prepare isolated family reference",
    ]


def test_blank_state_override_keeps_reference_environment_under_ci(tmp_path):
    assert reference.environment_directory(tmp_path, "alpha", {"TRTMC_CI_STATE_DIR": ""}) == (
        tmp_path / ".ci/reference/alpha"
    )

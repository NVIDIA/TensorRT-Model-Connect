# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run family-owned E2E tests directly, without a central harness."""

from __future__ import annotations

import json
import re
import signal
import shlex
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from tools import test_impact
from tools.e2e_evidence import STOP_AFTER_ENV, STOPPED_AFTER_MARKER
from tools.e2e_known_failures import KNOWN_FAILURE_MARKER

from .context import CiContext
from .package import native_cli_library
from .process import CiError


_E2E_CASE_NAME = re.compile(r"^test_.*e2e\[(?P<case>.+)\]$")
_JUNIT_OPTIONS = ("--junitxml", "--junit-xml")
SDK_CONSUMER_LANGUAGES = ("c", "cpp")


def sdk_consumer_targets(repository: Path, families: tuple[str, ...]) -> list[str]:
    """Name the public SDK consumers that each family's E2E executes.

    A family source ``tests/sdk_consumer.<language>`` builds the CMake target
    ``test_<family>_sdk_<language>``.
    """
    return sorted(
        f"test_{family}_sdk_{language}"
        for family in families
        for language in SDK_CONSUMER_LANGUAGES
        if (repository / "families" / family / "tests" / f"sdk_consumer.{language}").is_file()
    )


def _pytest_addopts_junit(repository: Path, value: str) -> Path | None:
    """Preserve the caller-owned JUnit destination without honoring other addopts."""
    try:
        options = shlex.split(value)
    except ValueError as error:
        raise CiError(f"PYTEST_ADDOPTS is invalid: {error}") from error

    destinations = []
    index = 0
    while index < len(options):
        option = options[index]
        if option in _JUNIT_OPTIONS:
            index += 1
            if index == len(options) or options[index].startswith("-"):
                raise CiError(f"PYTEST_ADDOPTS {option} requires a path")
            destinations.append(options[index])
        else:
            for name in _JUNIT_OPTIONS:
                prefix = f"{name}="
                if option.startswith(prefix):
                    destination = option.removeprefix(prefix)
                    if not destination:
                        raise CiError(f"PYTEST_ADDOPTS {name} requires a path")
                    destinations.append(destination)
                    break
        index += 1

    if not destinations:
        return None
    if len(destinations) != 1:
        raise CiError("PYTEST_ADDOPTS must specify at most one JUnit destination")
    path = Path(destinations[0])
    return path if path.is_absolute() else repository / path


def _read_junit(path: Path, label: str) -> list[ET.Element]:
    if not path.is_file():
        raise CiError(f"{label} report is missing")
    try:
        return ET.parse(path).getroot().findall(".//testcase")
    except (OSError, ET.ParseError) as error:
        raise CiError(f"{label} report is invalid: {error}") from error


def _require_passing_junit(path: Path, label: str, *, allow_empty: bool = False) -> int:
    testcases = _read_junit(path, label)
    if not testcases and not allow_empty:
        raise CiError(f"{label} report has no test cases")
    for element, outcome in (
        ("skipped", "skipped"),
        ("error", "errors"),
        ("failure", "failures"),
    ):
        affected = [
            test.get("name", "<unnamed>") for test in testcases if test.find(element) is not None
        ]
        if affected:
            raise CiError(f"{label} {outcome}: " + ", ".join(affected))
    return len(testcases)


def _stopped(result: ET.Element, stop_after: str) -> bool:
    """A testcase that a build sweep stopped after its ``stop_after`` stage passed."""
    skipped = result.find("skipped")
    message = "" if skipped is None else skipped.get("message") or ""
    return bool(stop_after) and f"{STOPPED_AFTER_MARKER}{stop_after}" in message


def _known_failure(result: ET.Element) -> bool:
    """A testcase that failed as declared in ``tools/e2e_known_failures.yaml``.

    Pytest reports an expected failure as a skip of type ``pytest.xfail``; only the
    shared known-failure list writes this marker, so a test-local xfail stays a skip.
    """
    skipped = result.find("skipped")
    return (
        skipped is not None
        and skipped.get("type") == "pytest.xfail"
        and (skipped.get("message") or "").startswith(KNOWN_FAILURE_MARKER)
    )


def _not_run(result: ET.Element, stop_after: str) -> bool:
    return (
        result.find("skipped") is not None
        and not _stopped(result, stop_after)
        and not _known_failure(result)
    )


def _require_e2e_junit(
    path: Path,
    family: str,
    requested: tuple[str, ...],
    *,
    stop_after: str = "",
) -> None:
    testcases = _read_junit(path, f"{family} E2E")
    results: dict[str, list[ET.Element]] = {}
    for testcase in testcases:
        match = _E2E_CASE_NAME.fullmatch(testcase.get("name", ""))
        if match:
            results.setdefault(match.group("case"), []).append(testcase)

    requested_counts = Counter(requested)
    selected_results = [result for name in requested_counts for result in results.get(name, ())]
    stopped = [result for result in selected_results if _stopped(result, stop_after)]
    skipped = [result for result in selected_results if _not_run(result, stop_after)]
    known = [result for result in selected_results if _known_failure(result)]
    failed = [
        result
        for result in selected_results
        if result.find("failure") is not None or result.find("error") is not None
    ]
    passed = [
        result
        for result in selected_results
        if result.find("skipped") is None
        and result.find("failure") is None
        and result.find("error") is None
    ]
    print(
        f"{family} E2E results: requested={len(requested)} "
        f"executed={len(passed) + len(failed) + len(known)} passed={len(passed)} "
        f"failed={len(failed)} skipped={len(skipped)}"
        + (f" known_failures={len(known)}" if known else "")
        + (f" stopped_after_{stop_after}={len(stopped)}" if stop_after else "")
    )

    problems = []
    duplicate_requests = sorted(name for name, count in requested_counts.items() if count != 1)
    if duplicate_requests:
        problems.append("duplicate requested E2E testcase: " + ", ".join(duplicate_requests))
    missing = sorted(name for name in requested_counts if not results.get(name))
    if missing:
        problems.append("missing requested E2E testcase: " + ", ".join(missing))
    duplicate_results = sorted(name for name in requested_counts if len(results.get(name, ())) > 1)
    if duplicate_results:
        problems.append("duplicate E2E testcase result: " + ", ".join(duplicate_results))
    skipped_names = sorted(
        name
        for name in requested_counts
        if any(_not_run(result, stop_after) for result in results.get(name, ()))
    )
    if skipped_names:
        problems.append("requested E2E testcase skipped: " + ", ".join(skipped_names))
    failed_names = sorted(
        name
        for name in requested_counts
        if any(
            result.find("failure") is not None or result.find("error") is not None
            for result in results.get(name, ())
        )
    )
    if failed_names:
        problems.append("requested E2E testcase failed: " + ", ".join(failed_names))

    unexpected_executions = sorted(
        name
        for name, testcase_results in results.items()
        if name not in requested_counts
        and any(
            result.find("skipped") is None or _known_failure(result) for result in testcase_results
        )
    )
    if unexpected_executions:
        problems.append("unrequested E2E testcase executed: " + ", ".join(unexpected_executions))
    if problems:
        raise CiError(f"{family} E2E result validation failed: " + "; ".join(problems))


def _require_e2e_process_result(
    report: Path,
    family: str,
    requested_testcases: tuple[str, ...],
    returncode: int,
    *,
    stop_after: str = "",
) -> None:
    """Preserve process termination details when pytest cannot write JUnit."""
    if returncode and not report.is_file():
        if returncode < 0:
            try:
                cause = signal.Signals(-returncode).name
            except ValueError:
                cause = f"signal {-returncode}"
            raise CiError(
                f"{family} E2E pytest was terminated by {cause} before writing JUnit report"
            )
        cause = f"exit code {returncode}"
        if 128 < returncode <= 192:
            try:
                cause += f" ({signal.Signals(returncode - 128).name})"
            except ValueError:
                pass
        raise CiError(f"{family} E2E pytest failed with {cause} before writing JUnit report")
    _require_e2e_junit(report, family, requested_testcases, stop_after=stop_after)
    if returncode:
        raise CiError(f"{family} E2E pytest failed with exit code {returncode}")


class E2ERunner:
    def __init__(self, context: CiContext):
        self.context = context

    def selective(self) -> None:
        impact_path = self.context.repository / "impact.json"
        if not impact_path.is_file():
            raise CiError("selective E2E requires impact.json")
        payload = json.loads(impact_path.read_text(encoding="utf-8"))
        self._run(
            tuple(str(value) for value in payload["families"]),
            tuple(str(value) for value in payload.get("testcases", ())),
        )

    def _run(self, families: tuple[str, ...], testcases: tuple[str, ...] = ()) -> None:
        selected_families = tuple(sorted(set(families)))
        if not selected_families:
            print("No family E2E tests selected")
            return
        if len(selected_families) != 1:
            raise CiError("one E2E job must select exactly one family")
        binary = self._required_path("TRTMC_BINARY")
        runtime_root = self._required_path("TRTMC_RUNTIME_ROOT")
        native_build = self._required_path("TRTMC_NATIVE_BUILD_DIR")
        if not binary.is_file():
            raise CiError(f"TRTMC_BINARY is not a file: {binary}")
        if not runtime_root.is_dir():
            raise CiError(f"TRTMC_RUNTIME_ROOT is not a directory: {runtime_root}")
        if not native_build.is_dir() or not (native_build / "CTestTestfile.cmake").is_file():
            raise CiError("TRTMC_NATIVE_BUILD_DIR is not a configured CTest build tree")
        if not (runtime_root / "libtrtmc_backend_trt.so").is_file():
            raise CiError("TRTMC_RUNTIME_ROOT has no libtrtmc_backend_trt.so")
        known = set(test_impact.inventory(self.context.repository))
        unknown = sorted(set(selected_families) - known)
        if unknown:
            raise CiError("unknown E2E families: " + ", ".join(unknown))
        self._run_family_ctests(native_build, selected_families)
        stop_after = self.context.env.get(STOP_AFTER_ENV, "")
        # A stop-after sweep reports every case: one failure must not hide the rest.
        fail_fast = () if stop_after else ("-x",)
        for family in selected_families:
            family_tests = self.context.repository / "families" / family / "tests"
            ordinary_paths = [
                path
                for path in sorted(family_tests.glob("test_*.py"))
                if path.name != "test_e2e.py"
            ]
            ordinary_tests = [
                str(path.relative_to(self.context.repository)) for path in ordinary_paths
            ]
            if ordinary_tests:
                unit_junit = native_build / f"trtmc-{family}-unit-junit.xml"
                completed = self.context.run(
                    [
                        "python",
                        "-m",
                        "pytest",
                        *ordinary_tests,
                        "-m",
                        "not gpu and not trt",
                        "-q",
                        "-x",
                        "-p",
                        "no:cacheprovider",
                        "--junitxml",
                        unit_junit,
                    ],
                    updates={"PYTHONDONTWRITEBYTECODE": "1"},
                    unset=("PYTEST_ADDOPTS",),
                    check=False,
                    limit=self.context.env.get("PYTHON_UNIT_TIMEOUT", "20m"),
                )
                test_count = _require_passing_junit(
                    unit_junit,
                    "family Python unit tests",
                    allow_empty=completed.returncode == 5,
                )
                if completed.returncode == 5:
                    if test_count:
                        raise CiError(
                            "family Python unit tests reported no tests collected "
                            f"but wrote {test_count} test cases"
                        )
                    print("No CPU family Python tests selected")
                elif completed.returncode:
                    raise CiError(
                        f"family Python unit tests failed with exit code {completed.returncode}"
                    )
            hardware_tests = [
                str(path.relative_to(self.context.repository))
                for path in ordinary_paths
                if any(
                    marker in path.read_text(encoding="utf-8")
                    for marker in ("pytest.mark.gpu", "pytest.mark.trt")
                )
            ]
            hardware_error: CiError | None = None
            if hardware_tests:
                hardware_junit = native_build / f"trtmc-{family}-hardware-junit.xml"
                hardware_run = self.context.run(
                    [
                        "python",
                        "-m",
                        "pytest",
                        *hardware_tests,
                        "-m",
                        "gpu or trt",
                        "-q",
                        *fail_fast,
                        "-p",
                        "no:cacheprovider",
                        "--junitxml",
                        hardware_junit,
                    ],
                    updates={"PYTHONDONTWRITEBYTECODE": "1"},
                    unset=("PYTEST_ADDOPTS",),
                    check=not stop_after,
                    limit=self.context.env.get("TRTMC_E2E_TIMEOUT", "12h"),
                )
                try:
                    _require_passing_junit(hardware_junit, "family hardware tests")
                    if stop_after and hardware_run.returncode:
                        raise CiError(
                            "family hardware tests exited with code "
                            f"{hardware_run.returncode} after a passing JUnit report"
                        )
                except CiError as error:
                    if not stop_after:
                        raise
                    # The sweep still builds and loads every case; report both.
                    hardware_error = error
            requested_testcases = testcases or self._family_testcases(family)
            test = f"families/{family}/tests/test_e2e.py"
            # Protected runners historically own the evidence path through
            # PYTEST_ADDOPTS. Keep that path contract, but do not allow unrelated
            # addopts to alter selection or execution.
            e2e_junit = (
                _pytest_addopts_junit(
                    self.context.repository,
                    self.context.env.get("PYTEST_ADDOPTS", ""),
                )
                or native_build / f"trtmc-{family}-e2e-junit.xml"
            )
            with self._isolated_runtime_root(runtime_root, family) as isolated:
                command = [
                    "python",
                    "-m",
                    "pytest",
                    test,
                ]
                if testcases:
                    command.extend(("--e2e-testcase", ",".join(sorted(set(testcases)))))
                else:
                    command.extend(("--e2e-model", family))
                command.extend(
                    (
                        "-q",
                        *fail_fast,
                        "-p",
                        "no:cacheprovider",
                        "-o",
                        "tmp_path_retention_policy=failed",
                        "--junitxml",
                        e2e_junit,
                    )
                )
                completed = self.context.run(
                    command,
                    updates={
                        "TRTMC_BINARY": str(binary),
                        "TRTMC_RUNTIME_ROOT": str(isolated),
                        "PYTHONDONTWRITEBYTECODE": "1",
                    },
                    unset=("PYTEST_ADDOPTS",),
                    check=False,
                    limit=self.context.env.get("TRTMC_E2E_TIMEOUT", "12h"),
                )
            try:
                _require_e2e_process_result(
                    e2e_junit,
                    family,
                    tuple(requested_testcases),
                    completed.returncode,
                    stop_after=stop_after,
                )
            except CiError as error:
                if hardware_error is not None:
                    raise CiError(f"{hardware_error}; {error}") from error
                raise
            if hardware_error is not None:
                raise hardware_error

    def _family_testcases(self, family: str) -> tuple[str, ...]:
        manifests = self.context.repository / "families" / family / "tests/manifests"
        names = []
        for path in sorted(manifests.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                names.extend(str(case["name"]) for case in payload["testcases"])
            except (KeyError, OSError, TypeError, json.JSONDecodeError) as error:
                raise CiError(f"invalid E2E manifest {path}: {error}") from error
        if not names:
            raise CiError(f"{family} has no declared E2E testcases")
        duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
        if duplicates:
            raise CiError(f"{family} has duplicate E2E testcases: " + ", ".join(duplicates))
        return tuple(sorted(names))

    @contextmanager
    def _isolated_runtime_root(self, runtime_root: Path, family: str):
        required = (
            "libtrtmc_core.so",
            "libtrtmc_runtime.so",
            "libtrtmc_c.so",
            "libtrtmc_c.so.1",
            "libtrtmc_backend_trt.so",
            f"libtrtmc_model_{family}.so",
        )
        for name in required:
            if not (runtime_root / name).is_file():
                raise CiError(f"TRTMC_RUNTIME_ROOT has no {name}")

        with tempfile.TemporaryDirectory(prefix=f"trtmc-{family}-runtime-") as directory:
            root = Path(directory)
            isolated = root / "tensorrt_model_connect/bin"
            isolated.mkdir(parents=True)
            for name in required:
                (isolated / name).symlink_to((runtime_root / name).resolve())
            byok = runtime_root / "libtrtmc_byok_tvm_ffi.so"
            if byok.is_file():
                (isolated / byok.name).symlink_to(byok.resolve())
            declaration = runtime_root / "families" / family / "cli.json"
            if (
                self.context.repository / "families" / family / "cli.json"
            ).is_file() and not declaration.is_file():
                raise CiError(f"TRTMC_RUNTIME_ROOT has no CLI declaration for {family}")
            if declaration.is_file():
                destination = isolated / "families" / family / "cli.json"
                destination.parent.mkdir(parents=True)
                destination.symlink_to(declaration.resolve())
                if library := native_cli_library(declaration):
                    if not (runtime_root / library).is_file():
                        raise CiError(f"TRTMC_RUNTIME_ROOT has no {library}")
                    (isolated / library).symlink_to((runtime_root / library).resolve())

            # Preserve only non-family wheel dependencies expected by RUNPATH.
            site_packages = runtime_root.parent.parent
            for package in ("tensorrt_libs", "torch", "tvm_ffi"):
                source = site_packages / package
                if source.is_dir():
                    (root / package).symlink_to(source.resolve(), target_is_directory=True)
            yield isolated

    def _run_family_ctests(self, build: Path, families: tuple[str, ...]) -> None:
        listing = self.context.run(
            ["ctest", "--test-dir", build, "--show-only=json-v1"],
            capture_output=True,
        )
        tests = json.loads(listing.stdout).get("tests", [])
        selected = []
        targets = []
        owners = {f"/families/{family}" for family in families}
        for test in tests:
            command = test.get("command") or []
            properties = {
                str(item["name"]): str(item["value"])
                for item in test.get("properties", [])
                if "name" in item and "value" in item
            }
            location = properties.get("WORKING_DIRECTORY", "")
            if not any(location.endswith(owner) or f"{owner}/" in location for owner in owners):
                continue
            name = str(test["name"])
            selected.append(name)
            targets.append(
                Path(str(command[0])).name
                if command
                else name
                if name.startswith("test_")
                else f"test_{name}"
            )
        # Build SDK consumers by name: premerge loads a prebuilt model library,
        # so a consumer that only the model target depends on is never built.
        targets = sorted(
            set(targets) | set(sdk_consumer_targets(self.context.repository, families))
        )
        if targets:
            self.context.run(
                ["cmake", "--build", build, "--parallel", "8", "--target", *targets],
                limit=self.context.env.get("CPP_BUILD_TIMEOUT", "30m"),
            )
        if not selected:
            print("No family-owned C++ tests selected")
            return
        expression = "^(" + "|".join(re.escape(name) for name in sorted(selected)) + ")$"
        junit = build / "trtmc-family-ctest.xml"
        self.context.run(
            [
                "ctest",
                "--test-dir",
                build,
                "--output-on-failure",
                "--output-junit",
                junit,
                "-R",
                expression,
            ],
            limit=self.context.env.get("CPP_UNIT_TIMEOUT", "20m"),
        )
        _require_passing_junit(junit, "family C++ tests")

    def _required_path(self, name: str) -> Path:
        value = self.context.env.get(name, "")
        if not value:
            raise CiError(f"{name} is required")
        path = Path(value)
        if not path.exists():
            raise CiError(f"{name} does not exist: {path}")
        return path

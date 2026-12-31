# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""New-architecture source checks, physical impact, and CPU core units."""

from __future__ import annotations

from collections import Counter
import json
import shutil
from pathlib import Path

from tools import test_impact

from .context import CiContext
from .process import CiError


class EnvironmentVerifier:
    def __init__(self, context: CiContext):
        self.context = context

    def verify(self) -> None:
        self.context.run(["python", "--version"])
        self.context.run(["cmake", "--version"])


class ImpactAnalyzer:
    def __init__(self, context: CiContext):
        self.context = context

    def run(self) -> dict[str, object]:
        base = self.context.env.get("CI_BASE_REF", "")
        if not base:
            raise CiError("CI_BASE_REF is required")
        try:
            test_impact.validate(self.context.repository)
            changed = test_impact.changed_files(self.context.repository, base, "HEAD")
            selected = test_impact.classify(self.context.repository, changed)
        except (OSError, ValueError) as error:
            raise CiError(f"impact analysis failed: {error}") from error
        payload = {
            "scope": selected.scope,
            "families": list(selected.families),
            "changed_files": list(selected.changed_files),
            "run_core_tests": selected.run_core_tests,
            "run_docs": selected.run_docs,
        }
        (self.context.repository / "impact.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return payload


class SourceQualityChecks:
    def __init__(self, context: CiContext):
        self.context = context

    def run(self) -> None:
        self.legal_compliance()
        self.family_coverage()
        self.complexity()
        self.lint_changed_files()
        self.architecture_contracts()

    def legal_compliance(self) -> None:
        base = self.context.env.get("CI_BASE_REF", "")
        if not base:
            raise CiError("CI_BASE_REF is required")
        self.context.run(["python", "tools/legal_headers.py", "--check"])
        self.context.run(
            ["git", "diff", "--exit-code", "--name-only", base, "--", "LICENSE", "NOTICE"]
        )

    def family_coverage(self) -> None:
        self.context.run(["python", "-m", "tools.model_ci", "validate"])

    def complexity(self) -> None:
        self.context.run(
            [
                "python",
                "tools/check_cyclomatic_complexity.py",
                "core/runtime",
                "--max-ccn",
                "10",
                "--top",
                "20",
            ]
        )

    def lint_changed_files(self) -> None:
        missing = [name for name in ("ruff", "clang-format") if shutil.which(name) is None]
        if missing:
            raise CiError("missing source formatter: " + ", ".join(missing))
        base = self.context.env.get("CI_BASE_REF", "")
        if not base:
            raise CiError("CI_BASE_REF is required")
        python_files = self._changed_files(base, "*.py")
        if python_files:
            self.context.run(["ruff", "check", "--config", "ruff.toml", *python_files])
        native_files = self._changed_files(
            base,
            "*.c",
            "*.cc",
            "*.cpp",
            "*.cu",
            "*.cuh",
            "*.h",
            "*.hpp",
        )
        if native_files:
            self.context.run(["clang-format", "--dry-run", "--Werror", *native_files])

    def architecture_contracts(self) -> None:
        self.context.run(
            [
                "python",
                "-m",
                "pytest",
                "tools/tests/test_architecture.py",
                "tools/tests/test_family_impact.py",
                "tools/tests/test_community_ci.py",
                "tools/tests/test_public_source_hygiene.py",
                "tools/tests/test_new_ci.py",
                "tools/tests/test_pr_metadata.py",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            updates={
                "PYTHONPATH": (
                    f"{self.context.repository / 'core/builder'}:"
                    f"{self.context.repository / 'apps/benchmark'}:"
                    f"{self.context.repository}"
                ),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            limit=self.context.env.get("SOURCE_QUALITY_TIMEOUT", "10m"),
        )

    def _changed_files(self, base: str, *patterns: str) -> list[str]:
        result = self.context.run(
            [
                "git",
                "diff",
                "--name-only",
                "--diff-filter=ACMRT",
                f"{base}...HEAD",
                "--",
                *patterns,
            ],
            capture_output=True,
        )
        return [
            line
            for line in result.stdout.splitlines()
            if line and (self.context.repository / line).is_file()
        ]


class UnitTestRunner:
    def __init__(self, context: CiContext):
        self.context = context

    def premerge(self) -> None:
        EnvironmentVerifier(self.context).verify()
        self._run_python_units()
        self._run_cpp_units()

    def python_units(self) -> None:
        EnvironmentVerifier(self.context).verify()
        self._run_python_units()

    def cpp_units(self) -> None:
        EnvironmentVerifier(self.context).verify()
        self._run_cpp_units()

    def _run_python_units(self) -> None:
        self.context.run(
            [
                "python",
                "-m",
                "pytest",
                "core/builder/tests",
                "apps/benchmark/trtmc_benchmark/tests",
                "examples/audio_streaming/test_audio_streaming.py",
                "examples/models/cosmos3/dual_spark/test_cosmos3_dual_spark_source.py",
                (
                    "examples/models/nemotron_voicechat/full_duplex/"
                    "test_voicechat_full_duplex_source.py"
                ),
                "tools/tests",
                *(
                    str(path.relative_to(self.context.repository))
                    for path in sorted(self.context.repository.glob("families/*/tests/test_support.py"))
                    if path.is_file()
                ),
                "plugins/trtmc-agent-skills/skills/transform-model/tests",
                "-q",
                "-x",
                "-m",
                "not gpu and not trt",
                "-p",
                "no:cacheprovider",
            ],
            updates={
                "PYTHONPATH": (
                    f"{self.context.repository / 'core/builder'}:"
                    f"{self.context.repository / 'apps/benchmark'}:"
                    f"{self.context.repository}"
                ),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            limit=self.context.env.get("PYTHON_UNIT_TIMEOUT", "20m"),
        )

    def _run_cpp_units(self) -> None:
        build = Path(
            self.context.env.get(
                "TRTMC_CORE_BUILD_DIR",
                "/tmp/trtmc-core-unit-build",
            )
        )
        if build.exists():
            shutil.rmtree(build)
        configure = [
            "cmake",
            "-S",
            self.context.repository,
            "-B",
            build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DTRTMC_BUILD_TESTS=ON",
            "-DTRTMC_REQUIRE_LIBJPEG=ON",
        ]
        if self.context.env.get("CCACHE_DIR"):
            configure.extend(
                [
                    "-DCMAKE_C_COMPILER_LAUNCHER=ccache",
                    "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                ]
            )
        self.context.run(configure)
        try:
            self.context.run(
                [
                    "cmake",
                    "--build",
                    build,
                    "--parallel",
                    "8",
                ],
                limit=self.context.env.get("CPP_BUILD_TIMEOUT", "30m"),
            )
        finally:
            self._log_ccache_stats()
        self.context.run(
            [
                "ctest",
                "--test-dir",
                build,
                "--output-on-failure",
                "--no-tests=error",
                "--label-exclude",
                "gpu",
            ],
            limit=self.context.env.get("CPP_UNIT_TIMEOUT", "20m"),
        )

    def _log_ccache_stats(self) -> None:
        stats_log = self.context.env.get("CCACHE_STATSLOG", "").strip()
        if not stats_log:
            return
        path = Path(stats_log)
        try:
            if not path.is_file():
                return
            counts = Counter(
                line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
            )
        except OSError:
            return
        if not counts:
            return
        hits = counts["direct_cache_hit"] + counts["preprocessed_cache_hit"]
        misses = counts["cache_miss"]
        total = hits + misses
        rate = (100.0 * hits / total) if total else 0.0
        print(
            f"ccache summary: hits={hits} (direct={counts['direct_cache_hit']}, "
            f"preprocessed={counts['preprocessed_cache_hit']}), "
            f"misses={misses}, hit_rate={rate:.1f}%"
        )

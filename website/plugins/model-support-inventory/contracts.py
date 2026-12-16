# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect type names and model-specific documentation from the current source tree."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cli_metadata import shared_commands
from fields import build_checks, runtime_info

ROOT = Path(__file__).resolve().parents[3]


def cli_options():
    source = (ROOT / "apps/cli/cli.cpp").read_text(encoding="utf-8")
    spec = source.split("CommandSpec> specs{", 1)[1].split("return specs;", 1)[0]
    commands = {}
    for name, options in re.findall(r'\{"([\w-]+)",\s*\{CommandKind::\w+,\s*\{([^}]*)\}', spec):
        commands[name] = re.findall(r'"(--[\w-]+)"', options)
    if len(commands) != spec.count("CommandKind::"):
        raise ValueError("Unrecognized command declaration in cli.cpp")
    parse = source.split("Command parse_args(", 1)[1].split("if (!is_byok_option(option)", 1)[0]
    byok = source.split("bool is_byok_option(", 1)[1].split("}", 1)[0]
    common = re.findall(r'option == "(--[\w-]+)"', parse + byok)
    return commands, common


def sdk_types():
    root = ROOT / "core/api/include/trtmc"
    public = {}
    for path in sorted(root.glob("*.h")):
        text = path.read_text(encoding="utf-8").replace("\\\n", "")
        for macro, task in re.findall(r'^#define\s+(TRTMC_TASK_\w+)\s+"(\w+)"', text, re.M):
            table = "trtmc_" + task + "_api_v1"
            public[task] = dict(
                macro=macro,
                cHeader=path.relative_to(ROOT).as_posix(),
                table=table
                if table in text or f"TRTMC_TRACK_FACTORY_API({task}," in text
                else None,
            )
    all_names = {}
    for path in sorted(root.glob("*.hpp")):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(
            r"(?:^(?:class|using)\s+|^TRTMC_[A-Z_]+\(\s*)([A-Z][a-zA-Z0-9]+)\b", text, re.M
        ):
            name = m[1]
            key = name.lower()
            all_names[key] = (
                name,
                path.relative_to(ROOT).as_posix() + "#L" + str(text.count("\n", 0, m.start()) + 1),
            )
    for task, record in public.items():
        code = all_names.get(task.replace("_", ""))
        if code:
            record.update(name=code[0], header=code[1])
    return {k: v for k, v in public.items() if "name" in v}


def legacy_methods(path: Path):
    text = path.read_text(encoding="utf-8")
    namespace = re.search(r"^namespace trtmc::([\w:]+)\s*\{", text, re.M)
    prefix = namespace[1] + "::" if namespace else ""
    records = {}
    for m in re.finditer(r"^class (I\w+)\s*:[^{]+\{(.*?)^};", text, re.M | re.S):
        task = re.search(r'\bkTask\s*=\s*"(\w+)"', m[2])
        if not task:
            continue
        body = re.sub(r"//[^\n]*|/\*.*?\*/", "", m[2], flags=re.S)
        methods = [
            " ".join(t.split())
            for t in re.findall(
                r"\bvirtual\s+([^;{}~]*?\([^;]*?\)(?:\s*const)?)\s*=\s*0\s*;", body, re.S
            )
        ]
        records[task[1]] = dict(
            name=prefix + m[1],
            methods=methods,
            header=path.relative_to(ROOT).as_posix()
            + "#L"
            + str(text.count("\n", 0, m.start()) + 1),
        )
    return records


def families(sdk, common):
    result = {}
    for path in sorted((ROOT / "families").iterdir()):
        if not path.is_dir() or not (path / "support.py").exists():
            continue
        source = path / "cli.json"
        declared = (
            json.loads(source.read_text(encoding="utf-8"))["commands"] if source.is_file() else []
        )
        fields, cohorts, bindings = runtime_info(path, ROOT, sdk)
        args = next((c["arguments"] for c in declared if c["name"] == "build"), common)
        checks = build_checks(path / "model.py", args, ROOT)
        interfaces = {}
        for header in sorted((path / "include/trtmc" / path.name).glob("*.h")):
            interfaces.update(legacy_methods(header))
        result[path.name] = dict(
            hasReadme=(path / "README.md").exists(),
            hasRequirements=(path / "requirements.txt").exists(),
            declarations=declared,
            bindings=bindings,
            fields=fields,
            checks=checks,
            cohorts=cohorts,
            interfaces=interfaces,
        )
    return result


def main():
    sdk = sdk_types()
    legacy = legacy_methods(ROOT / "core/runtime/include/trtmc/task.h")
    builder, tools = shared_commands(ROOT)
    native, common = cli_options()
    directory = families(sdk, builder["build"])
    print(
        json.dumps(
            dict(
                families=directory,
                sdk=sdk,
                legacy=legacy,
                native=native,
                common=common,
                builder=builder,
                tools=tools,
            )
        )
    )


if __name__ == "__main__":
    main()

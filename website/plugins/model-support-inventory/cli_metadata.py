# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the argument declarations used by the Python entry points without importing them."""

import ast
from pathlib import Path


def value(node):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "Path":
        return ast.literal_eval(node.args[0])
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult):
            return value(node.left) * value(node.right)
        if isinstance(node.op, ast.Pow):
            return value(node.left) ** value(node.right)
    return ast.literal_eval(node)


def argument(call):
    names = [ast.literal_eval(option) for option in call.args]
    options = {item.arg: item.value for item in call.keywords}
    if "help" in options and ast.unparse(options["help"]) == "argparse.SUPPRESS":
        return None
    flags = names if names[0].startswith("-") else []
    dest = next((name for name in names if name.startswith("--")), names[0])
    kind = ast.unparse(options["type"]) if "type" in options else "string"
    data = {"name": dest.lstrip("-").replace("-", "_"), "type": kind.lower()}
    if flags:
        data["flags"] = flags
    elif "nargs" not in options or value(options["nargs"]) == "+":
        data["required"] = True
    for key in ("help", "required", "action", "default", "choices"):
        if key in options:
            data[key] = value(options[key])
    if data.get("action") == "store_true":
        data.update(type="bool", default=False)
    return data


def command_tree(path: Path, factory: str, command: str):
    """Preserve nested subcommand names and shared performance profile arguments."""
    module = ast.parse(path.read_text(encoding="utf-8"))
    functions = {fn.name: fn for fn in module.body if isinstance(fn, ast.FunctionDef)}
    parents = {}
    commands = {}
    for statement in functions[factory].body:
        call = getattr(statement, "value", None)
        if not isinstance(call, ast.Call):
            continue
        if isinstance(call.func, ast.Name) and call.func.id == "_profile_arguments":
            name = parents[call.args[0].id]
            for entry in functions["_profile_arguments"].body:
                if (
                    isinstance(entry, ast.Expr)
                    and isinstance(entry.value, ast.Call)
                    and getattr(entry.value.func, "attr", None) == "add_argument"
                ):
                    commands[name].append(argument(entry.value))
            continue
        if not isinstance(call.func, ast.Attribute):
            continue
        target = statement.targets[0].id if isinstance(statement, ast.Assign) else None
        method = call.func.attr
        owner = ast.unparse(call.func.value)
        if method == "ArgumentParser":
            parents[target] = command
            commands[command] = []
        elif method == "add_subparsers":
            parents[target] = parents[owner]
            commands.pop(parents[owner])
        elif method == "add_parser":
            name = (parents[owner] + " " + ast.literal_eval(call.args[0])).strip()
            commands[name] = []
            if target:
                parents[target] = name
        elif method == "add_argument" and owner in parents:
            commands[parents[owner]].append(argument(call))
    return {name: [argument for argument in args if argument] for name, args in commands.items()}


def shared_commands(root: Path):
    builder = command_tree(root / "core/builder/tensorrt_model_connect/build_cli.py", "_parser", "")
    tools = {}
    for executable, source, factory in (
        ("trtmc-bench", "apps/benchmark/trtmc_benchmark/cli.py", "build_parser"),
        ("trtmc-perf-serve", "apps/perf_serving/trtmc_perf_serving/cli.py", "build_parser"),
        ("trtmc-server", "apps/server/python/trtmc_server/cli.py", "parser"),
    ):
        tools.update(command_tree(root / source, factory, executable))
    return builder, tools

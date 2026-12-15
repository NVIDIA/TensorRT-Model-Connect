# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read direct owner checks without importing family builders, TensorRT or plugins."""

import ast
import collections
import re

NAMES = {
    "task",
    "precision",
    "backend",
    "max_sequence_length",
    "max_batch_size",
    "tensor_parallel_size",
    "context_parallel_size",
    "image_height",
    "image_width",
    "video_num_frames",
    "quantization",
    "fp32_layers",
    "dynamic_kv_cache",
}


def field_name(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "request"
    ):
        return node.attr if node.attr in NAMES else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "lower"
        and not node.args
    ):
        return field_name(node.func.value, aliases)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "str"
        and len(node.args) == 1
    ):
        return field_name(node.args[0], aliases)
    return None


def rejected_values(node, aliases):
    # A disjunction of rejection conditions yields independent necessary conditions.
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        for child in node.values:
            yield from rejected_values(child, aliases)
        return
    name = field_name(node, aliases)
    if name in ("fp32_layers", "dynamic_kv_cache"):
        yield name, []
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return
    left = node.left
    op = node.ops[0]
    try:
        value = ast.literal_eval(node.comparators[0])
    except (ValueError, TypeError, SyntaxError):
        return
    if isinstance(left, ast.Tuple) and isinstance(op, ast.NotEq) and isinstance(value, tuple):
        for item, expected in zip(left.elts, value):
            if name := field_name(item, aliases):
                yield name, [expected]
        return
    name = field_name(left, aliases)
    if not name:
        return
    if isinstance(op, (ast.NotEq, ast.IsNot)) and isinstance(value, (str, int, type(None))):
        yield name, [value]
    if (
        isinstance(op, ast.NotIn)
        and isinstance(value, (list, tuple, set))
        and all(isinstance(x, (str, int, type(None))) for x in value)
    ):
        yield name, sorted(value, key=str)


def build_checks(path, specs, root):
    module = ast.parse(path.read_text(encoding="utf-8"))
    spec_by_name = {arg["name"]: arg for arg in specs}
    aliases = {}
    checks = {}
    for func in module.body:
        if not isinstance(func, ast.FunctionDef) or func.name != "build":
            continue
        for statement in func.body:
            # After an early return, later checks can apply to only one pipeline.
            if isinstance(statement, ast.If) and any(
                isinstance(n, ast.Return) for n in ast.walk(statement)
            ):
                break
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = field_name(statement.value, aliases)
            if not isinstance(statement, ast.If) or not isinstance(statement.body[0], ast.Raise):
                continue
            for name, values in rejected_values(statement.test, aliases):
                arg = spec_by_name.get(
                    "fp32_layer" if name == "fp32_layers" and "fp32_layer" in spec_by_name else name
                )
                if not arg or not arg.get("flags"):
                    continue
                flag = arg["flags"][-1]
                if flag in checks:
                    continue
                optional = None in values
                listed = [str(x) for x in values if x is not None]
                if not listed:
                    meaning = "Omit this option for this family."
                else:
                    meaning = (
                        ("If supplied, use " if optional else "Use ") + " or ".join(listed) + "."
                    )
                default = arg.get("default")
                if isinstance(default, list):
                    default = "empty" if not default else ", ".join(map(str, default))
                if default is None:
                    default = "—"
                checks[flag] = dict(
                    name=flag,
                    scope="Build",
                    type=arg["type"],
                    default=str(default).lower() if isinstance(default, bool) else str(default),
                    accepted=meaning,
                    source=f"{path.relative_to(root).as_posix()}#L{statement.lineno}-L{statement.end_lineno}",
                    field=name,
                    allowed=values,
                )
    return list(checks.values())


def config_literal(value):
    value = value.strip()
    for _ in range(3):
        wrap = re.fullmatch(
            r"(?:(?:std|internal|trtmc)::)*(?:ConfigValue|int64_t|string_view|uint64_t)\{(.*)\}",
            value,
        )
        if not wrap:
            break
        value = wrap[1].strip()
    if value in ("std::nullopt", "{}"):
        return "Task dependent"
    if value in ("true", "false") or re.fullmatch(r"-?\d+(?:\.\d+)?", value):
        return value
    if value in ("", '""'):
        return "empty"
    if re.fullmatch(r'"[a-zA-Z0-9_ +-]*"', value):
        return value[1:-1]
    return None


def runtime_info(path, root, sdk):
    rows = collections.defaultdict(list)
    groups = []
    bindings = {}
    by_name = {meta["name"]: task for task, meta in sdk.items()}
    field = re.compile(
        r'\{\s*"([a-z][a-z_0-9]*)"\s*,\s*(?:\w+::)*ConfigKind::(\w+)\s*,\s*([^,]{0,120}),\s*"([^"]{1,220})"\s*\}'
    )
    binding = re.compile(r"\bbind\s*<\s*(?:[\w:]+::)?I(\w+)\s*>")
    for file in sorted((path / "runtime").rglob("*")):
        if file.suffix not in {".h", ".cc", ".hpp", ".cpp"}:
            continue
        text = file.read_text(encoding="utf-8", errors="replace")
        for hit in binding.finditer(text):
            if task := by_name.get(hit[1]):
                line = text.count("\n", 0, hit.start()) + 1
                bindings.setdefault(task, f"{file.relative_to(root).as_posix()}#L{line}")
        for match in field.finditer(text):
            key, kind, default, description = match.groups()
            value = config_literal(default)
            if value is None:
                continue
            line = text.count("\n", 0, match.start()) + 1
            rows[key].append(
                dict(
                    name=key,
                    type={
                        "I64": "integer",
                        "F64": "number",
                        "Bool": "boolean",
                        "String": "string",
                    }.get(kind, kind),
                    default=value,
                    help=description,
                    source=f"{file.relative_to(root).as_posix()}#L{line}",
                )
            )
        for item in re.finditer(r"\breturn\s*\{([^;]{1,3000})\}\s*;", text):
            group = [by_name[key] for key in binding.findall(item[1]) if key in by_name]
            if len(group) > 1 and group not in groups:
                groups.append(group)
    unique = [
        entries[0]
        for entries in rows.values()
        if len({(v["type"], v["default"], v["help"]) for v in entries}) == 1
    ]
    return unique, groups, bindings

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Qwen4-MoE engines with the installed Edge SDK."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

REVISIONS = {
    "0.12.1": "23aa9e4da4a549f15cf0357e0ab1b1d26071132e",
}


class Sdk(NamedTuple):
    python: Path
    plugin: Path
    release: str
    revision: str | None
    llm_build: Path | None = None
    visual_build: Path | None = None


def sdk(target, explicit_python, *, route="checkpoint", visual=False):
    from importlib.util import find_spec

    from tensorrt_model_connect.build import cmake_prefixes

    spec = find_spec("tensorrt_model_connect")
    active = Path(spec.origin).resolve().parent if spec and spec.origin else None
    # A packaged runner can only consume bundles for its own installed SDK.
    prefixes = (
        [active] if active is not None and (active / "bin/trtmc").is_file() else cmake_prefixes()
    )
    failures = []
    for prefix in prefixes:
        receipt = prefix / "share/trtmc/edge-llm.json"
        if not receipt.is_file():
            continue
        try:
            return _sdk_at(prefix, receipt, target, explicit_python, route, visual)
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
            failures.append(f"{receipt}: {error}")
    if failures:
        raise ValueError("No compatible Qwen4-MoE Edge SDK: " + "; ".join(failures))
    raise FileNotFoundError("No installed Edge 0.12.1 SDK receipt")


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for Qwen4-MoE {label}")
    return value


def _relative_path(info, key):
    value = info.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing Qwen4-MoE SDK path: {key}")
    return Path(value)


def _sdk_at(prefix, receipt, target, explicit_python, route, visual):
    info = _object(json.loads(receipt.read_text()), "SDK receipt")
    release = info.get("version")
    if not (
        isinstance(release, str)
        and release in REVISIONS
        and info.get("schema_version") == 2
        and "release_revision" in info
        and info["release_revision"] in (None, REVISIONS[release])
        and info.get("arch") == target["arch"]
        and isinstance(info.get("architectures"), list)
        and target["sm"] in info["architectures"]
        and info.get("tensorrt_version") == target["tensorrt_version"]
        and isinstance(info.get("cuda_version"), str)
        and ".".join(info["cuda_version"].split(".")[:2]) == target["cuda_version"]
    ):
        raise ValueError("Qwen4-MoE needs a matching Edge 0.12.1 SDK")
    relative = _relative_path(info, "plugin")
    plugin = (prefix / relative).resolve()
    if (
        relative.is_absolute()
        or not plugin.is_relative_to(prefix.resolve())
        or not plugin.is_file()
    ):
        raise ValueError("Qwen4-MoE Edge SDK plugin is absent or outside its install prefix")
    python = Path(sys.executable if explicit_python is None else explicit_python)
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Pass an absolute --edge-builder-python interpreter")
    result = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            "import ctypes,json,sys,tensorrt,tensorrt_edgellm; "
            "from importlib.metadata import version; "
            "ctypes.CDLL(sys.argv[1],mode=ctypes.RTLD_GLOBAL); "
            "names={c.name for c in tensorrt.get_plugin_registry().all_creators}; "
            "print(json.dumps([tensorrt_edgellm.__version__,tensorrt.__version__,version('transformers'),"
            "'QsaAttentionPlugin' in names]))",
            str(plugin),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if json.loads(result.stdout) != [release, target["tensorrt_version"], "5.17.0", True]:
        raise ValueError(
            "Qwen4-MoE builder must match the native SDK and use isolated Transformers 5.17"
        )

    def tool(key):
        relative = _relative_path(info, key)
        path = (prefix / relative).resolve()
        if (
            relative.is_absolute()
            or not path.is_relative_to(prefix.resolve())
            or not path.is_file()
            or not os.access(path, os.X_OK)
        ):
            raise ValueError(f"Invalid Qwen4-MoE SDK executable: {key}")
        return path

    if route == "checkpoint":
        return Sdk(python, plugin, release, info["release_revision"])
    if route != "onnx" or info.get("onnx") is not True:
        raise ValueError("Qwen4-MoE requires an ONNX-enabled Edge SDK")
    return Sdk(
        python,
        plugin,
        release,
        info["release_revision"],
        tool("onnx_builder"),
        tool("visual_builder") if visual else None,
    )


def prepare(
    model_dir,
    staging,
    package,
    task,
    input_limit,
    capacity,
    eos_ids,
    log,
    *,
    mtp_length=None,
    draft=None,
    verify_policy=(1, 8),
):
    """Build the entire requested network before mutating the bundle writer."""
    components = "llm" if task == "text_continuation" else "llm,visual"
    command = [
        str(package.python),
        "-I",
        "-m",
        "tensorrt_edgellm.builder.cli",
        "--model-dir",
        str(model_dir),
        "--engine-dir",
        str(staging),
        "--plugin-path",
        str(package.plugin),
        "--components",
        components,
        "--max-batch-size",
        "1",
        "--max-input-len",
        str(input_limit),
        "--max-kv-cache-capacity",
        str(capacity),
    ]
    if draft is not None:
        command.extend(
            [
                "--spec-type",
                "dflash",
                "--draft-model-dir",
                str(draft),
                "--max-spec-verify-tokens",
                str(verify_policy[1]),
            ]
        )
    elif mtp_length is not None:
        command.extend(
            [
                "--spec-type",
                "mtp",
                "--max-spec-verify-tokens",
                str(mtp_length),
                "--max-spec-draft-tokens",
                str(mtp_length),
            ]
        )
    log.write(json.dumps(command) + "\n")
    log.flush()
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    return _collect(
        model_dir,
        staging,
        task,
        input_limit,
        capacity,
        eos_ids,
        mtp_length,
        draft,
        verify_policy,
        onnx=False,
    )


def _external_files(config):
    entries = config.get("external_weight_files", [])
    if not isinstance(entries, list):
        raise ValueError("Invalid Edge external weight manifest")
    for entry in entries:
        name = entry.get("file") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or "\\" in name
            or not name.endswith(".safetensors")
        ):
            raise ValueError("Invalid Edge external weight filename")
        yield name


def _collect(
    model_dir,
    staging,
    task,
    input_limit,
    capacity,
    eos_ids,
    mtp_length,
    draft,
    verify_policy,
    *,
    onnx,
):
    assets = _checkpoint_assets(model_dir)
    method = "dflash" if draft is not None else ("mtp" if mtp_length is not None else "none")
    width = 8 if draft is not None else mtp_length
    if draft is not None:
        assets.update(
            {
                f"edge_llm/checkpoint/draft/{name}": Path(draft) / name
                for name in ("model.safetensors", "config.json")
            }
        )
    required = [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ]
    language = (
        {"config.json": "llm"}
        if method == "none"
        else {"base_config.json": "base", "draft_config.json": "draft"}
    )
    if not onnx:
        required.append("multistage_config.json")
    required.extend(language)
    required.extend(
        ["llm.engine"] if method == "none" else ["spec_base.engine", "spec_draft.engine"]
    )
    if draft is not None:
        required.append("dflash2_selector.safetensors")
    if task != "text_continuation":
        if not onnx:
            required.append("visual/processor_config.json")
        required.extend(
            "visual/" + name
            for name in (
                "config.json",
                "visual.engine",
                "preprocessor_config.json",
            )
        )
    if onnx or (staging / "embedding.safetensors").is_file():
        required.append("embedding.safetensors")
    assets.update({f"edge_llm/engine/{name}": staging / name for name in required})
    for name, path in assets.items():
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing Qwen4-MoE Edge artifact: {name}")
    for name in (*language, "visual/config.json"):
        key = f"edge_llm/engine/{name}"
        if key not in assets:
            continue
        if onnx:
            config = _object(json.loads(assets[key].read_text()), name)
            config.pop("checkpoint_dir", None)  # Resolved by the runtime from the bundle.
        else:
            config = _relocate(assets[key])
        if name in language:
            limits = _object(config.get("builder_config"), "builder_config")
            if onnx:
                if (
                    config["edgellm_version"] != "0.12.1"
                    or limits["max_batch_size"] != 1
                    or limits["spec_base"] != (language[name] == "base")
                    or limits["spec_draft"] != (language[name] == "draft")
                ):
                    raise ValueError("Invalid Qwen4 ONNX builder profile")
                for sidecar in _external_files(config):
                    sidepath = staging / sidecar
                    if not sidepath.is_file() or not sidepath.stat().st_size:
                        raise ValueError(f"Missing Qwen4 ONNX engine sidecar: {sidecar}")
                    assets[f"edge_llm/engine/{sidecar}"] = sidepath
            if (
                config["engine_role"] != language[name]
                or config["spec_decode_type"] != method
                or limits["max_input_len"] != input_limit
                or limits["max_kv_cache_capacity"] != capacity
                or (
                    language[name] != "draft"
                    and (
                        not isinstance(config.get("eos_token_id"), list)
                        or not all(type(i) is int for i in config["eos_token_id"])
                        or set(config["eos_token_id"]) != set(eos_ids)
                    )
                )
                or (language[name] == "draft" and limits["max_spec_draft_tokens"] != width)
                or (
                    language[name] == "base"
                    and limits["max_spec_verify_tokens"]
                    != (verify_policy[1] if draft is not None else width)
                )
            ):
                raise ValueError(
                    "Qwen4 Edge language engine does not preserve the requested profile"
                )
        assets[key] = config
    if onnx:
        _retain_onnx_checkpoint(assets, language)
    return assets


def _retain_onnx_checkpoint(assets, language):
    """ONNX stores model weights in its engines/sidecars; keep the original PLE shards and hash constants."""
    prefix = "edge_llm/checkpoint/"
    keys = set()
    explicit_files = {}
    for name in (*language, "visual/config.json"):
        cfg = assets.get(f"edge_llm/engine/{name}", {})
        if cfg.get("checkpoint_weight_bindings"):
            raise ValueError("Unexpected checkpoint weight bindings in Qwen4 ONNX output")
        if pool := cfg.get("ple_pool"):
            pool = _object(pool, "ONNX lexical pool")
            constants = _object(pool.get("hash_constants"), "ONNX lexical hash constants")
            if not all(isinstance(k, str) and k for k in constants.values()):
                raise ValueError("Invalid Qwen4 ONNX lexical hash constant names")
            keys.update(constants.values())
            src = _object(pool.get("source"), "ONNX lexical source")
            shards = src.get("shards", [src])
            if not isinstance(shards, list) or not shards:
                raise ValueError("Invalid Qwen4 ONNX lexical source shards")
            for shard in shards:
                key = _object(shard, "ONNX lexical shard").get("tensor_key")
                if not isinstance(key, str) or not key:
                    raise ValueError("Invalid Qwen4 ONNX lexical tensor name")
                keys.add(key)
                if "file" in shard:
                    explicit_files[key] = shard["file"]
    if not keys:
        raise ValueError("Qwen4 ONNX lexical source metadata is absent")
    index = prefix + "model.safetensors.index.json"
    mapping = _shard_mapping(assets[index])
    if any(not isinstance(k, str) or not k or k not in mapping for k in keys):
        raise ValueError("Qwen4 ONNX lexical tensors are missing from the checkpoint index")
    if any(file != mapping[key] for key, file in explicit_files.items()):
        raise ValueError("Qwen4 ONNX lexical tensor location disagrees with its checkpoint index")
    keep = {mapping[k] for k in keys}
    for name in set(mapping.values()) - keep:
        del assets[prefix + name]
    assets[index] = {"weight_map": {k: mapping[k] for k in sorted(keys)}}


def _shard_mapping(index):
    contents = _object(json.loads(index.read_text()), "checkpoint index")
    mapping = _object(contents.get("weight_map"), "checkpoint weight map")
    if not mapping or any(
        not isinstance(s, str) or Path(s).name != s or "\\" in s or not s.endswith(".safetensors")
        for s in mapping.values()
    ):
        raise ValueError("Invalid Qwen4-MoE checkpoint shard map")
    return mapping


def _checkpoint_assets(root):
    index = root / "model.safetensors.index.json"
    shards = set(_shard_mapping(index).values())
    required = shards | {"config.json", index.name}
    required.update(
        name
        for name in (
            "generation_config.json",
            "hf_quant_config.json",
            "processor_config.json",
            "preprocessor_config.json",
        )
        if (root / name).is_file()
    )
    return {f"edge_llm/checkpoint/{name}": root / name for name in sorted(required)}


def _relocate(path):
    config = _object(json.loads(path.read_text()), path.name)
    identity = _object(config.get("checkpoint_identity"), "checkpoint_identity")
    sources = _object(identity.get("sources"), "checkpoint sources")
    if not sources or any(
        not _object(src, "checkpoint source").get("tensors") for src in sources.values()
    ):
        raise ValueError("Released Qwen4-MoE checkpoint verification metadata is missing")
    config.pop("checkpoint_dir", None)
    for identity in sources.values():
        # Edge verifies the original tensor samples against the extracted weights.
        identity.pop("build_source", None)
    return config


def publish(
    writer,
    assets,
    task,
    target,
    package,
    input_limit,
    capacity,
    vocab_size,
    weight_format,
    *,
    mtp_length=None,
    draft=None,
    verify_policy=(1, 8),
    route="checkpoint",
):
    for name, value in assets.items():
        if isinstance(value, dict):
            writer.add_json(name, value)
        else:
            with value.open("rb") as src, writer.open_section(name) as dst:
                shutil.copyfileobj(src, dst, length=4 << 20)
    writer.add_json(
        "edge_llm.json",
        {
            "version": 1,
            "edge_release": package.release,
            "builder_route": route,
            "edge_revision": package.revision,
            "task": task,
            "weight_format": weight_format,
            "execution_variant": "dflash"
            if draft is not None
            else ("mtp" if mtp_length is not None else "autoregressive"),
            **({"mtp_seq_len": mtp_length} if mtp_length is not None else {}),
            **(
                {"draft_top_k": verify_policy[0], "verify_nodes": verify_policy[1]}
                if draft is not None
                else {}
            ),
            "target": target,
            "max_batch_size": 1,
            "engine_max_input_length": input_limit,
            "max_input_length": min(
                input_limit,
                capacity
                - (max(8, verify_policy[1]) if draft is not None else (mtp_length or 1))
                - 1,
            ),
            "max_sequence_length": capacity,
            "vocab_size": vocab_size,
            "artifacts": sorted(assets),
        },
    )

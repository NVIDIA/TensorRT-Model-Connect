# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the ordinary Flash-Next NVFP4 engines with the installed Edge SDK."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

REVISIONS = {
    "0.12.0": "513dcd18291e587c80928911a480761352f3c2d8",
    "0.12.1": "23aa9e4da4a549f15cf0357e0ab1b1d26071132e",
}


class Sdk(NamedTuple):
    python: Path
    plugin: Path
    release: str
    revision: str | None


def sdk(target, explicit_python, speculative=False):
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
            return _sdk_at(prefix, receipt, target, explicit_python, speculative)
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
            failures.append(f"{receipt}: {exc}")
    if failures:
        raise ValueError("No compatible Flash-Next Edge SDK: " + "; ".join(failures))
    raise FileNotFoundError("No installed Edge 0.12 SDK receipt")


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for Flash-Next {label}")
    return value


def _sdk_at(prefix, receipt, target, explicit_python, speculative):
    info = _object(json.loads(receipt.read_text()), "SDK receipt")
    release = info.get("version")
    if not (
        isinstance(release, str)
        and release in REVISIONS
        and (not speculative or release == "0.12.1")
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
        raise ValueError("Flash-Next needs a matching Edge 0.12 SDK")
    if not isinstance(info.get("plugin"), str) or not info["plugin"]:
        raise ValueError("Missing Flash-Next Edge SDK plugin path")
    relative = Path(info["plugin"])
    plugin = (prefix / relative).resolve()
    if (
        relative.is_absolute()
        or not plugin.is_relative_to(prefix.resolve())
        or not plugin.is_file()
    ):
        raise ValueError("Flash-Next Edge SDK plugin is absent or outside its install prefix")
    python = Path(sys.executable if explicit_python is None else explicit_python)
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Pass an absolute --edge-builder-python interpreter")
    result = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            "import ctypes,json,sys,tensorrt,tensorrt_edgellm; "
            "from importlib.metadata import version; from importlib.util import find_spec; "
            "ctypes.CDLL(sys.argv[1],mode=ctypes.RTLD_GLOBAL); "
            "names={c.name for c in tensorrt.get_plugin_registry().all_creators}; "
            "print(json.dumps([tensorrt_edgellm.__version__,tensorrt.__version__,version('transformers'),"
            "find_spec('tensorrt_edgellm.builder.cli') is not None and 'QsaAttentionPlugin' in names "
            "and bool({'Nvfp4MoePlugin','NvFP4MoEPluginGeforce'} & names)]))",
            str(plugin),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if json.loads(result.stdout) != [release, target["tensorrt_version"], "5.17.0", True]:
        raise ValueError(
            "Flash-Next builder must match the native SDK and use isolated Transformers 5.17"
        )
    return Sdk(python, plugin, release, info["release_revision"])


def run_build(
    target, staging, package, input_limit, capacity, vision, log, mtp_length=None, draft=None
):
    cmd = [
        str(package.python),
        "-I",
        "-m",
        "tensorrt_edgellm.builder.cli",
        "--model-dir",
        str(target),
        "--engine-dir",
        str(staging),
        "--plugin-path",
        str(package.plugin),
        "--max-batch-size",
        "1",
    ]
    llm = cmd + [
        "--components",
        "llm",
        "--max-input-len",
        str(input_limit),
        "--max-kv-cache-capacity",
        str(capacity),
    ]
    calls = [llm, cmd + ["--components", "visual"]] if vision else [llm]
    if mtp_length is not None or draft is not None:
        if package.release != "0.12.1":
            raise ValueError("Flash-Next Edge speculative decoding requires Edge 0.12.1")
        # Build the whole selected topology together so the final multistage manifest
        # describes speculative decoding, rather than an ordinary visual-only invocation.
        llm[llm.index("--components") + 1] = "llm,visual" if vision else "llm"
        calls = (
            [llm + ["--spec-type", "dflash", "--draft-model-dir", str(draft)]]
            if draft is not None
            else [
                llm
                + [
                    "--spec-type",
                    "mtp",
                    "--max-spec-verify-tokens",
                    str(mtp_length),
                    "--max-spec-draft-tokens",
                    str(mtp_length),
                ]
            ]
        )
    for call in calls:
        log.write(json.dumps(call) + "\n")
        log.flush()
        subprocess.run(call, stdout=log, stderr=subprocess.STDOUT, check=True)


def _checkpoint_assets(root):
    index = root / "model.safetensors.index.json"
    mapping = _object(json.loads(index.read_text()), "checkpoint index")
    entries = _object(mapping.get("weight_map"), "checkpoint weight map").values()
    if not entries or any(
        not isinstance(s, str) or Path(s).name != s or "\\" in s or not s.endswith(".safetensors")
        for s in entries
    ):
        raise ValueError("Invalid Flash-Next checkpoint shard map")
    required = set(entries) | {"config.json", index.name}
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
    config = _object(json.loads(path.read_text()), "engine config")
    checkpoint = _object(config.get("checkpoint_identity"), "checkpoint identity")
    sources = _object(checkpoint.get("sources"), "checkpoint sources")
    if not sources or any(
        not _object(identity, "source identity").get("tensors") for identity in sources.values()
    ):
        raise ValueError("Released Flash-Next checkpoint verification metadata is missing")
    config.pop("checkpoint_dir", None)
    for identity in sources.values():
        # Edge verifies the original tensor samples against the extracted weights.
        identity.pop("build_source", None)
    return config


def prepare_assets(engines, checkpoint, task, input_limit, capacity, mtp_length=None, draft=None):
    """Check every artifact before the first bundle write so admission can still fall back."""
    assets = _checkpoint_assets(checkpoint)
    method = "dflash" if draft is not None else ("mtp" if mtp_length else "none")
    width = 8 if draft is not None else mtp_length
    if draft is not None:
        assets.update(
            {
                f"edge_llm/checkpoint/draft/{key}": draft / key
                for key in ("model.safetensors", "config.json")
            }
        )
    names = [
        "multistage_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ]
    language = (
        {"config.json": "llm"}
        if method == "none"
        else {"base_config.json": "base", "draft_config.json": "draft"}
    )
    names += list(language)
    names += ["llm.engine"] if method == "none" else ["spec_base.engine", "spec_draft.engine"]
    if method == "dflash":
        names.append("dflash2_selector.safetensors")
    if (engines / "embedding.safetensors").is_file():
        names.append("embedding.safetensors")
    if task == "vision_language_generation":
        names += [
            "visual/visual.engine",
            "visual/config.json",
            "visual/preprocessor_config.json",
            "visual/processor_config.json",
        ]
    elif task != "text_generation":
        raise ValueError(f"Unsupported Flash-Next task: {task}")
    assets.update({f"edge_llm/engine/{name}": engines / name for name in names})
    for path in assets.values():
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing Flash-Next engine or checkpoint asset: {path.name}")
    for name in (*language, "visual/config.json"):
        key = f"edge_llm/engine/{name}"
        if key not in assets:
            continue
        config = _relocate(assets[key])
        if name in language:
            limits = _object(config.get("builder_config"), "builder config")
            eos = config.get("eos_token_id")
            if (
                config["engine_role"] != language[name]
                or config["spec_decode_type"] != method
                or limits["max_input_len"] != input_limit
                or limits["max_kv_cache_capacity"] != capacity
                or (
                    language[name] != "draft"
                    and (
                        not isinstance(eos, list)
                        or any(not isinstance(token, int) for token in eos)
                        or set(eos) != {248046, 248044}
                    )
                )
                or (language[name] == "draft" and limits["max_spec_draft_tokens"] != width)
                or (language[name] == "base" and limits["max_spec_verify_tokens"] != width)
            ):
                raise ValueError(
                    "Released Flash-Next engine does not preserve the selected language profile"
                )
        assets[key] = config
    return assets


def publish(
    writer,
    assets,
    task,
    target,
    package,
    input_limit,
    capacity,
    residency="resident",
    mtp_length=None,
    draft=None,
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
            "edge_revision": package.revision,
            "task": task,
            "weight_format": "prepared_flash_next_nvfp4",
            "execution_variant": "dflash"
            if draft is not None
            else ("mtp" if mtp_length else "autoregressive"),
            **({"mtp_seq_len": mtp_length} if mtp_length else {}),
            "ple_residency": residency,
            "target": target,
            "max_batch_size": 1,
            "max_input_length": input_limit,
            "max_sequence_length": capacity,
            "artifacts": sorted(assets),
        },
    )

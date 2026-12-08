# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map the dense LFM2 FP16 request to the ordinary 0.12 checkpoint-direct build."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, distribution
import json
import logging
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from tensorrt_model_connect.build import (
    cmake_prefixes,
    detect_local_platform,
    subprocess_environment,
)


_RELEASE = "0.12.1"
_REVISION = "23aa9e4da4a549f15cf0357e0ab1b1d26071132e"
_LOG = logging.getLogger(__name__)


def _sdk_prefix() -> Path | None:
    try:
        package = distribution("tensorrt-model-connect")
    except PackageNotFoundError:
        pass
    else:
        installed = Path(package.locate_file("tensorrt_model_connect"))
        if (installed / "bin/trtmc").is_file() and (
            installed / "share/trtmc/edge-llm.json"
        ).is_file():
            return installed
    return next((p for p in cmake_prefixes() if (p / "share/trtmc/edge-llm.json").is_file()), None)


def _sdk_file(prefix, receipt, name):
    relative = Path(receipt[name])
    path = (prefix / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(prefix.resolve()) or not path.is_file():
        raise ValueError(f"Missing or invalid {name} in LFM2 Edge SDK manifest")
    return path


def _tools(prefix, receipt, target, requested, flow):
    if (
        receipt.get("schema_version") != 2
        or "release_revision" not in receipt
        or receipt["release_revision"] not in (None, _REVISION)
        or receipt.get("arch") != target["arch"]
        or target["sm"] not in receipt.get("architectures", ())
        or ".".join(str(receipt.get("cuda_version", "")).split(".")[:2]) != target["cuda_version"]
        or receipt.get("tensorrt_version") != target["tensorrt_version"]
    ):
        raise ValueError("LFM2 Edge SDK manifest does not match the local CUDA/TensorRT target")
    plugin = _sdk_file(prefix, receipt, "plugin")
    python = Path(sys.executable if requested is None else requested)
    if not python.is_absolute() or not python.is_file():
        raise ValueError("--edge-builder-python must identify an existing absolute interpreter")
    # Export consumes PyTorch, not TensorRT-Python: the compiled SDK tool builds
    # the ONNX engine. Only the checkpoint-direct interpreter needs TRT itself.
    imports = "import json,tensorrt_edgellm,transformers;"
    versions = ["tensorrt_edgellm.__version__", "transformers.__version__"]
    expected = [_RELEASE, "5.17.0"]
    if flow != "onnx":
        imports += "import tensorrt;"
        versions.append("tensorrt.__version__")
        expected.append(target["tensorrt_version"])
    probe = subprocess.run(
        [str(python), "-I", "-c", imports + "print(json.dumps([" + ",".join(versions) + "]))"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    if json.loads(probe.stdout) != expected:
        raise ValueError(
            "Select an Edge 0.12.1 builder matching the local SDK with --edge-builder-python"
        )
    return python, plugin


def _prepare(request, source, prefix, receipt, engine, limit, log):
    target = detect_local_platform()
    flow = getattr(request, "edge_build_flow", "checkpoint-direct")
    if flow not in ("checkpoint-direct", "onnx", "weightless"):
        raise ValueError(f"Unknown LFM2 Edge build flow: {flow}")
    if flow == "weightless" and receipt.get("weightless_refit") is not True:
        raise ValueError("LFM2 weightless builds require an Edge SDK with native refit support")
    python, plugin = _tools(
        prefix, receipt, target, getattr(request, "edge_builder_python", None), flow
    )
    profile = [
        "--max-input-len",
        str(limit),
        "--max-kv-cache-capacity",
        str(limit),
        "--max-batch-size",
        "1",
    ]
    environment = subprocess_environment(
        {"EDGELLM_PLUGIN_PATH": str(plugin)}, prepend_paths={"LD_LIBRARY_PATH": str(plugin.parent)}
    )

    def run(args):
        print("$ " + shlex.join(args), file=log, flush=True)
        subprocess.run(
            args,
            cwd=engine.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env=environment,
        )

    if flow == "onnx":
        if receipt.get("onnx") is not True:
            raise ValueError("The installed Edge SDK was built without ONNX tools")
        builder = _sdk_file(prefix, receipt, "onnx_builder")
        output = engine.parent / "onnx"
        run(
            [
                str(python),
                "-I",
                "-c",
                "from tensorrt_edgellm.cli import main; main()",
                "export",
                str(source),
                str(output),
                "--dtype",
                "float16",
            ]
        )
        run(
            [
                str(builder),
                "--onnx-dir",
                str(output / "llm"),
                "--engine-dir",
                str(engine),
                *profile,
                *(["--debug"] if request.verbose else []),
            ]
        )
    else:
        run(
            [
                str(python),
                "-I",
                "-c",
                "from tensorrt_edgellm.builder.cli import main; main()",
                "--model-dir",
                str(source),
                "--engine-dir",
                str(engine),
                "--components",
                "llm",
                "--plugin-path",
                str(plugin),
                "--dense",
                "fp16",
                *profile,
                *(["--weightless-engine"] if flow == "weightless" else []),
                *(["--verbose"] if request.verbose else []),
            ]
        )
    for name in (
        "llm.engine",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        *(("embedding.safetensors",) if flow == "onnx" else ()),
    ):
        if not (engine / name).is_file() or not (engine / name).stat().st_size:
            raise ValueError(f"LFM2 Edge build omitted {name}")
    files = {}
    for path in sorted(engine.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Invalid symbolic link in Edge output: {path.name}")
        if path.is_file():
            files["edge_llm/engine/" + path.relative_to(engine).as_posix()] = path
    # ONNX plans carry their own weights and an exported embedding table.
    # Direct plans bind the checkpoint at runtime. Stream it only for those plans.
    if flow != "onnx":
        for name in (
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ):
            path = source / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Missing LFM2 checkpoint artifact: {name}")
            files["edge_llm/checkpoint/" + name] = path
    marker = dict(
        version=1,
        build_flow=flow,
        edge_release=_RELEASE,
        edge_revision=receipt["release_revision"],
        target=target,
        precision="fp16",
        max_batch_size=1,
        max_input_length=limit,
        max_sequence_length=limit,
        artifacts=list(files),
    )
    return files, marker


def try_build(request, writer, source: Path, limit: int) -> bool:
    """Return False before touching the writer if the unchanged native graph should run."""
    if (
        getattr(request, "native_only", False)
        or sys.platform != "linux"
        or request.backend != "trt"
        or getattr(request, "graph_transform", None) is not None
    ):
        return False
    if limit < 2 or request.precision != "fp16" or request.quantization not in (None, "none"):
        return False
    # The release documents the dense 2.6B topology, not every LFM2 checkpoint.
    config = json.loads((source / "config.json").read_text())
    if (
        config.get("model_type"),
        config.get("hidden_size"),
        config.get("num_hidden_layers"),
        config.get("vocab_size"),
    ) != ("lfm2", 2048, 30, 128000) or config.get("quantization_config"):
        return False
    prefix = _sdk_prefix()
    if prefix is None:
        return False
    with tempfile.TemporaryDirectory(prefix=".lfm2-edge-", dir=request.output_path.parent) as name:
        staging = Path(name)
        log_path = prefix / "share/trtmc/edge-llm.json"
        try:
            receipt = json.loads(log_path.read_text())
            if receipt.get("version") != _RELEASE:
                return False
            with tempfile.NamedTemporaryFile(
                mode="w",
                prefix=".lfm2-edge-",
                suffix=".log",
                dir=request.output_path.parent,
                delete=False,
            ) as log:
                log_path = Path(log.name)
                files, marker = _prepare(
                    request, source.resolve(), prefix, receipt, staging / "engine", limit, log
                )
        except Exception as error:
            _LOG.warning(
                "LFM2 Edge build failed: %s. Retrying the native FP16 graph with the same request. Log: %s",
                error,
                log_path,
            )
            return False
        # An I/O error during publication is not a backend failure: never append
        # a second backend to a partially written bundle.
        writer.set_header(family="lfm2", task=request.task, backend=request.backend)
        for section, path in files.items():
            with path.open("rb") as src, writer.open_section(section) as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        writer.add_json("edge_llm.json", marker)
        log_path.unlink()
        return True

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export Qwen4 components and compile them with the native tools in the installed SDK."""

import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

from tensorrt_model_connect.build import subprocess_environment

from .builder import _collect, _external_files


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
    mixed,
    sm,
):
    overrides = {}
    if mixed:
        target = {100: "sm100", 103: "sm103", 110: "sm110", 120: "sm12x", 121: "sm12x"}.get(sm)
        if target is None:
            raise ValueError("No released NVFP4 ONNX expert plugin for the local Qwen4 target")
        overrides["EDGELLM_NVFP4_MOE_TARGET"] = target
    env = subprocess_environment(
        overrides, prepend_paths={"LD_LIBRARY_PATH": str(package.plugin.parent)}
    )

    def run(*args):
        command = list(map(str, args))
        log.write(json.dumps(command) + "\n")
        log.flush()
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with TemporaryDirectory(dir=staging, prefix="export-") as temp:
        out = Path(temp)
        export = [package.python, "-I", "-m", "tensorrt_edgellm.onnx.cli", model_dir, out]
        components = ["thinker"]
        spec = []
        if mtp_length is not None:
            components.append("mtp_draft")
            spec = ["--mtp"]
        elif draft is not None:
            spec = ["--dflash-base", "--dflash-draft-dir", draft]
        visual = task != "text_continuation"
        if visual:
            components.append("visual")
        run(
            *export,
            "--components",
            ",".join(components),
            *spec,
            *(["--externalize-weights", "nvfp4_moe", "--fp8-ple"] if mixed else []),
        )
        if draft is not None:
            run(*export, "--dflash-draft", "--dflash-draft-dir", draft)

        def language(component, *flags):
            directory = out / component
            config = json.loads((directory / "config.json").read_text())
            for name in _external_files(config):
                if not (directory / name).is_file():
                    raise ValueError(f"Missing exported Qwen4 sidecar: {name}")
            run(
                package.llm_build,
                "--onnx-dir",
                directory,
                "--engine-dir",
                staging,
                "--max-batch-size",
                1,
                "--max-input-len",
                input_limit,
                "--max-kv-cache-capacity",
                capacity,
                *flags,
            )

        if spec:
            language(
                "llm",
                "--spec-base",
                "--max-spec-verify-tokens",
                verify_policy[1] if draft is not None else mtp_length,
            )
            language(
                "dflash_draft" if draft is not None else "mtp_draft",
                "--spec-draft",
                "--max-spec-draft-tokens",
                8 if draft is not None else mtp_length,
            )
        else:
            language("llm")
        if visual:
            run(
                package.visual_build,
                "--onnx-dir",
                out / "visual",
                "--engine-dir",
                staging / "visual",
            )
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
        onnx=True,
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete text-to-waveform oracle with explicit identical initial conditions."""
import json
import math
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
# One manifest per precision; they share the checkpoint and its pinned revision.
MANIFESTS = {item["precision"]: item for item in (json.loads(path.read_text())
    for path in sorted((ROOT / "manifests").glob("*.json")))}
MANIFEST = MANIFESTS["fp32"]
CASES = {case["name"]: (item, case) for item in MANIFESTS.values() for case in item["testcases"]}


def selected(config, manifest, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(line.strip() for line in Path(models_file).read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {manifest["family"], manifest["name"], case["name"]})


def initial_noise(seed):
    # Portable family seed contract: SplitMix64 uniforms, scalar Box-Muller.
    mask = (1 << 64) - 1
    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        value = seed
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        return ((value >> 11) + 0.5) * 2**-53
    values = []
    for _ in range(11 * 64):
        u, v = uniform(), uniform()
        values.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
    return np.asarray(values, dtype=np.float32).reshape(1, 11, 64)


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_LONGCAT_AUDIO_DIT_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def bundle(manifest):
        if manifest["precision"] not in built:
            target = tmp_path_factory.mktemp("longcat_audio") / manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(model_dir=checkpoint, output_path=target, family=manifest["family"],
                    task=manifest["task"], precision=manifest["precision"],
                    tensor_parallel_size=manifest["tensor_parallel_size"]))
            built[manifest["precision"]] = target
        return built[manifest["precision"]]
    return bundle


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from diffusers import LongCatAudioDiTPipeline, FlowMatchEulerDiscreteScheduler
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    pipeline = LongCatAudioDiTPipeline.from_pretrained(checkpoint, local_files_only=True,
        torch_dtype=torch.float32, scheduler=FlowMatchEulerDiscreteScheduler(shift=1.0, invert_sigmas=True)).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    if not selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")
    assert (manifest["hf_id"], manifest["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    directory = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundles")(manifest)
    pipeline = request.getfixturevalue("reference")
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(directory), "hf_id": MANIFEST["hf_id"],
        "hf_revision": MANIFEST["hf_revision"]})
    data = {key: case[key] for key in ("prompt", "num_steps", "guidance_scale", "seed")}
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(data))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_longcat_audio_dit_sdk_cpp"), str(target), str(runtime), str(source), str(destination)]
    with evidence_stage("native"):
        subprocess.run(command, capture_output=True, text=True, check=True, timeout=300)
        metadata = json.loads(destination.read_text())
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32)
    import torch
    with evidence_stage("reference"), torch.inference_mode():
        expected = pipeline(case["prompt"], latents=torch.from_numpy(initial_noise(case["seed"])).cuda(),
            num_inference_steps=case["num_steps"], guidance_scale=case["guidance_scale"], output_type="np").audios[0]
        expected = np.asarray(expected, dtype=np.float32).reshape(-1)
    # The FP32 build matches the FP32 reference to rounding; fp16 cases state their own bounds.
    atol, min_snr = case.get("max_absolute_error", 0.002), case.get("min_signal_to_noise_db", 40.0)
    record_evidence("thresholds", {"absolute_error": atol, "signal_to_noise_db": min_snr})
    with evidence_stage("compare"):
        assert metadata == {"sample_rate": 24000, "channels": 1, "frames": 22528}
        assert actual.shape == expected.shape == (22528,)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        signal = np.square(expected.astype(np.float64)).mean()
        error = np.square(actual.astype(np.float64) - expected.astype(np.float64)).mean()
        snr = 10 * np.log10(signal / max(error, 1e-30))
        record_evidence("comparison", {"max_absolute_error": float(np.abs(actual - expected).max()),
            "signal_to_noise_db": float(snr)})
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
        assert signal > 1e-10
        assert snr >= min_snr
    record_evidence("native", {"samples": str(destination) + ".f32", "metadata": metadata})
    record_evidence("reference", {"shape": list(expected.shape), "signal_to_noise_db": float(snr)})

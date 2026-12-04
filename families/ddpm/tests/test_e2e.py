# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned UNet + DDPM sampler parity through the native image generation Task."""

import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/ddpm-cifar10.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(Path(models_file).read_text().splitlines())
    cases = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    parameters = []
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"ddpm", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if models or cases else [pytest.mark.skip(reason="select DDPM E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    explicit = os.environ.get("TRTMC_DDPM_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _gaussian_draws(seed):
    """Independent NumPy realization of the bundle's portable noise-input protocol."""
    random = np.random.RandomState(seed)
    def draw(shape, *, device, dtype, **_):
        import torch
        count = int(np.prod(shape))
        assert count % 2 == 0
        integers = random.randint(0, 2**32, size=(count // 2, 2), dtype=np.uint32).astype(np.float64)
        uniform = (integers + 0.5) / 2**32
        radius = np.sqrt(-2 * np.log(uniform[:, 0]))
        angle = 2 * np.pi * uniform[:, 1]
        values = np.column_stack((radius * np.cos(angle), radius * np.sin(angle))).astype(np.float32)
        return torch.from_numpy(values.reshape(shape)).to(device=device, dtype=dtype)
    return draw


def _native_denoiser(plan, sample, timestep):
    import tensorrt as trt
    import torch
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    image = torch.from_numpy(sample).cuda()
    time = torch.tensor([timestep], dtype=torch.int32, device="cuda")
    output = torch.empty_like(image)
    for name, tensor in (("sample", image), ("timestep", time), ("noise", output)):
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return output.cpu().numpy()


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    import torch
    from diffusers import DDPMScheduler, UNet2DModel

    assert case["reference_precision"] == "fp32"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = _checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "ddpm_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert (runtime / "libtrtmc_model_ddpm.so").is_file()
    consumer = native_build / "ddpm_e2e"
    assert consumer.is_file()
    sample = np.random.default_rng(2026).standard_normal((1, 3, 32, 32), dtype=np.float32)
    record_evidence("inputs", {"manifest": MANIFEST, "case": case, "initial_latents": sample})
    record_evidence("checkpoint", {"model_dir": str(root), "hf_id": MANIFEST["hf_id"],
                                    "hf_revision": MANIFEST["hf_revision"]})
    with evidence_stage("reference"):
        model = UNet2DModel.from_pretrained(root, use_safetensors=True, local_files_only=True).cuda().eval()
        denoiser_reference = {}
        with torch.inference_mode():
            for timestep in case["denoiser_timesteps"]:
                denoiser_reference[timestep] = model(torch.from_numpy(sample).cuda(), timestep).sample.cpu().numpy()
        reference = []
        for seed in case["seeds"]:
            scheduler = DDPMScheduler.from_pretrained(root, local_files_only=True)
            scheduler.set_timesteps(case["num_steps"])
            image = torch.from_numpy(sample.copy()).cuda()
            # Freeze only the random inputs. The independent upstream UNet,
            # fixed-large variance, clipping, and step implementation stay intact.
            with patch("diffusers.schedulers.scheduling_ddpm.randn_tensor", _gaussian_draws(seed)), torch.inference_mode():
                for timestep in scheduler.timesteps:
                    noise = model(image, timestep).sample
                    image = scheduler.step(noise, timestep, image).prev_sample
            reference.append((image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()[0])
        assert np.isfinite(reference).all()
        assert not np.array_equal(reference[0], reference[1])
    record_evidence("reference", reference)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(root, bundle, MANIFEST["family"], MANIFEST["task"], MANIFEST["precision"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    binary = Path(os.environ["TRTMC_BINARY"])
    inspected = subprocess.run([str(binary), "inspect", str(bundle)], check=True, text=True, capture_output=True)
    info = json.loads(inspected.stdout.strip().splitlines()[-1])
    assert info["family"] == "ddpm"
    plan_path = tmp_path / "unet.plan"
    seeds = [*case["seeds"], case["seeds"][0]]
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"seed": seed, "num_steps": case["num_steps"],
                                    "initial_latents": sample.reshape(-1).tolist()} for seed in seeds]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests), str(plan_path)]
        completed = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        results = json.loads(completed.stdout.strip().splitlines()[-1])
    record_evidence("native", results)
    with evidence_stage("compare"):
        plan = plan_path.read_bytes()
        for timestep, expected in denoiser_reference.items():
            actual = _native_denoiser(plan, sample, timestep)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=case["max_denoiser_abs_error"])
    with evidence_stage("compare"):
        assert len(results) == 3
        for result, expected in zip(results, [*reference, reference[0]]):
            assert (result["height"], result["width"], result["channels"], result["num_frames"]) == (32, 32, 3, 1)
            actual = np.asarray(result["pixels"], dtype=np.float32).reshape(32, 32, 3)
            assert np.isfinite(actual).all() and actual.min() >= 0 and actual.max() <= 1
            assert np.sqrt(np.mean((actual - expected)**2)) <= case["max_image_rmse"]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=case["max_image_abs_error"])
        assert results[0] == results[2]

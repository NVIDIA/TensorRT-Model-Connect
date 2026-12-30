# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

from .reference_nltk import guardrail_corpus


_FAMILY = "cosmos2_5"
_MANIFEST_ROOT = Path(__file__).parent / "manifests"
_MANIFEST = json.loads((_MANIFEST_ROOT / "cosmos-transfer25-edge.json").read_text(encoding="utf-8"))
_CASE = _MANIFEST["testcases"][0]
_MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8")) for path in sorted(_MANIFEST_ROOT.glob("*.json"))
]


def _index_cases(manifests):
    profiles = set()
    cases = {}
    for manifest in manifests:
        profile = manifest["name"]
        if profile in profiles:
            raise ValueError(f"Duplicate Cosmos E2E manifest name: {profile}")
        profiles.add(profile)
        for case in manifest["testcases"]:
            name = case["name"]
            if name in cases:
                raise ValueError(f"Duplicate Cosmos E2E testcase name: {name}")
            cases[name] = (manifest, case)
    return cases


_CASES = _index_cases(_MANIFESTS)


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = {
        item.strip()
        for value in config.getoption("--e2e-model") or []
        for item in value.split(",")
        if item.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    tests = {
        item.strip()
        for value in config.getoption("--e2e-testcase") or []
        for item in value.split(",")
        if item.strip()
    }
    selected = [
        name
        for name, (manifest, _) in _CASES.items()
        if (not models or models & {_FAMILY, manifest["name"], name})
        and (not tests or name in tests)
    ]
    owned_names = {_FAMILY, *_CASES, *(manifest["name"] for manifest in _MANIFESTS)}
    if not selected and models & owned_names:
        raise pytest.UsageError(f"no {_FAMILY} testcase matches the explicit selection")
    parameters = (
        selected
        if models or tests
        else [
            pytest.param(name, marks=pytest.mark.skip(reason="select the direct E2E case"))
            for name in selected
        ]
    )
    metafunc.parametrize("case_name", parameters, ids=selected)


def _required_path(name):
    path = os.environ.get(name)
    assert path and Path(path).exists(), f"{_FAMILY} E2E requires {name}"
    return Path(path)


def _write_video(frames, path, *, fps=16):
    from PIL import Image

    images = [Image.fromarray(frame, "RGB") for frame in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=False,
    )


def _prepare_input(source, destination, shape, *, frame_stride=3, fps=16):
    import cv2
    from PIL import Image, ImageSequence

    count, height, width, _ = shape
    clip = cv2.VideoCapture(str(source))
    try:
        assert clip.isOpened(), "official robot source must decode"
        frames = []
        for index in range((count - 1) * frame_stride + 1):
            ok, frame = clip.read()
            assert ok, f"robot source ended before frame {index}"
            if index % frame_stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA))
    finally:
        clip.release()
    _write_video(frames, destination, fps=fps)
    with Image.open(destination) as image:
        result = np.stack(
            [np.array(frame.convert("RGB")) for frame in ImageSequence.Iterator(image)]
        )
    assert result.shape == shape, "retained input GIF must contain the exact requested clip"
    return result


def _noise(seed, shape):
    """Independent NumPy replay of the native seed and Box–Muller convention."""
    prng = np.random.RandomState(seed)
    elements = int(np.prod(shape))

    def draw():
        raw = prng.randint(0, 1 << 32, size=(elements + 1) // 2 * 2, dtype=np.uint32)
        pairs = ((raw.astype(np.float64) + 0.5) / (1 << 32)).reshape(-1, 2)
        radius = np.sqrt(-2 * np.log(pairs[:, 0]))
        phase = 2 * np.pi * pairs[:, 1]
        values = np.stack((radius * np.cos(phase), radius * np.sin(phase)), axis=1)
        return values.reshape(-1)[:elements].astype(np.float32).reshape(shape)

    return draw(), draw()


def _reference(
    checkpoint, input_frames, case, monkeypatch, *, manifest=_MANIFEST, fp32_compute=False
):
    import cv2
    import torch
    from PIL import Image
    from cosmos_guardrail import cosmos_guardrail as checker_module
    from diffusers import AutoencoderKLWan, Cosmos2_5_TransferPipeline, CosmosControlNetModel
    from diffusers.pipelines.cosmos import pipeline_cosmos2_5_transfer
    from huggingface_hub import snapshot_download

    compute_dtype = torch.float32 if fp32_compute else torch.bfloat16
    control = manifest["hf_dependencies"][0]
    control_path = snapshot_download(
        repo_id=control["repo_id"], revision=control["revision"], local_files_only=True
    )
    controlnet = CosmosControlNetModel.from_pretrained(
        control_path, local_files_only=True, torch_dtype=compute_dtype
    )
    pinned = {entry["repo_id"]: entry["revision"] for entry in manifest["hf_dependencies"]}

    def pinned_load(loader):
        def load(repo_id, *args, **kwargs):
            if repo_id in pinned:
                kwargs.update(revision=pinned[repo_id], local_files_only=True)
            return loader(repo_id, *args, **kwargs)

        return load

    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", local_files_only=True, torch_dtype=torch.float32
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            checker_module, "snapshot_download", pinned_load(checker_module.snapshot_download)
        )
        for loader in (checker_module.AutoTokenizer, checker_module.AutoModelForCausalLM):
            patch.setattr(loader, "from_pretrained", pinned_load(loader.from_pretrained))
        pipe = Cosmos2_5_TransferPipeline.from_pretrained(
            checkpoint,
            controlnet=controlnet,
            vae=vae,
            local_files_only=True,
            torch_dtype=compute_dtype,
        )
    assert pipe.safety_checker is not None
    pipe.to("cuda")
    frames, height, width, _ = input_frames.shape
    shape = (1, 16, 1 + (frames - 1) // 4, height // 8, width // 8)
    latents, posterior_noise = (torch.from_numpy(x).to("cuda") for x in _noise(case["seed"], shape))
    controls = []
    for frame in input_frames:
        edge = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 100, 200)
        controls.append(Image.fromarray(edge).convert("RGB"))

    def replay_posterior(output, *args, **kwargs):
        distribution = output.latent_dist
        assert tuple(distribution.mean.shape) == shape
        return distribution.mean + distribution.std * posterior_noise

    def normalized_control_precision(_module, args, kwargs):
        # Diffusers normalizes BF16 controls with the FP32 VAE statistics. The
        # result must return to BF16 before the ControlNet patch projection.
        kwargs["controls_latents"] = kwargs["controls_latents"].to(dtype=controlnet.dtype)
        return args, kwargs

    hook = controlnet.register_forward_pre_hook(normalized_control_precision, with_kwargs=True)
    old_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        if fp32_compute:
            torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode(), monkeypatch.context() as patch:
            patch.setattr(pipeline_cosmos2_5_transfer, "retrieve_latents", replay_posterior)
            result = pipe(
                controls=controls,
                prompt=case["prompt"],
                num_frames=frames,
                num_frames_per_chunk=frames,
                num_ar_conditional_frames=0,
                num_inference_steps=case["num_steps"],
                guidance_scale=case["guidance_scale"],
                height=height,
                width=width,
                latents=latents,
                output_type="np",
            )
        return np.asarray(result.frames[0], dtype=np.float32)
    finally:
        hook.remove()
        torch.backends.cudnn.allow_tf32 = old_tf32
        if fp32_compute:
            torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32


def _reference_for_request(checkpoint, input_frames, case, monkeypatch, manifest):
    import cv2

    frames, height, width, channels = input_frames.shape
    model_height = case.get("model_height", height)
    model_width = case.get("model_width", width)
    if (model_height, model_width) == (height, width):
        return _reference(checkpoint, input_frames, case, monkeypatch, manifest=manifest)

    model_input = np.stack(
        [
            cv2.resize(frame, (model_width, model_height), interpolation=cv2.INTER_LINEAR_EXACT)
            for frame in input_frames
        ]
    )
    model_output = _reference(
        checkpoint, model_input, case, monkeypatch, manifest=manifest, fp32_compute=True
    )
    assert model_output.shape == (frames, model_height, model_width, channels)
    restored = np.stack(
        [cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) for frame in model_output]
    )
    return np.clip(restored, 0.0, 1.0)


@pytest.mark.e2e
def test_e2e(case_name, tmp_path, monkeypatch):
    from huggingface_hub import snapshot_download

    manifest, case = _CASES[case_name]
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    stage = _required_path("TRTMC_COSMOS2_5_MODEL_DIR")
    runner = native_build / "test_cosmos2_5_sdk_cpp"
    assert runner.is_file(), "Cosmos Transfer2.5 C++ SDK consumer must be built"
    shape = tuple(manifest[key] for key in ("video_num_frames", "image_height", "image_width")) + (
        3,
    )
    source = tmp_path / "source.gif"
    fps = case.get("fps", 16)
    input_frames = _prepare_input(
        stage / manifest["external_files"][0]["path"],
        source,
        shape,
        frame_stride=case.get("frame_stride", 3),
        fps=fps,
    )
    record_evidence("inputs", {"prompt": case["prompt"], "video": source, "seed": case["seed"]})
    checkpoint = Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                family=_FAMILY,
                task=manifest["task"],
                model_dir=checkpoint,
                output_path=bundle,
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=shape[1],
                image_width=shape[2],
                video_num_frames=shape[0],
            )
        )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(runtime), env.get("LD_LIBRARY_PATH")))
    )
    pixels = tmp_path / "native.f32"
    with evidence_stage("native"):
        subprocess.run(
            [
                str(runner),
                str(bundle),
                str(runtime),
                str(source),
                case["prompt"],
                str(case["seed"]),
                str(case["num_steps"]),
                str(case["guidance_scale"]),
                str(fps),
                str(pixels),
            ],
            env=env,
            check=True,
            timeout=3600,
        )
    native = np.fromfile(pixels, dtype=np.float32).reshape(shape)
    assert np.isfinite(native).all()
    assert native.min() >= 0.0 and native.max() <= 1.0
    with evidence_stage("reference"):
        from cosmos_guardrail import cosmos_guardrail as checker_module

        gc.collect()
        guardrail = next(
            dep
            for dep in manifest["hf_dependencies"]
            if dep["repo_id"] == checker_module.COSMOS_GUARDRAIL_CHECKPOINT
        )
        snapshot = snapshot_download(**guardrail, local_files_only=True)
        corpus = Path(snapshot) / "blocklist" / "nltk_data"
        with guardrail_corpus(checker_module, corpus, monkeypatch):
            reference = _reference_for_request(
                checkpoint, input_frames, case, monkeypatch, manifest
            )
    assert reference.shape == shape
    assert np.isfinite(reference).all()
    native_path = tmp_path / "native.gif"
    reference_path = tmp_path / "reference.gif"
    _write_video(np.rint(native * 255).astype(np.uint8), native_path, fps=fps)
    _write_video(np.rint(reference * 255).astype(np.uint8), reference_path, fps=fps)
    record_evidence("native", {"video": native_path})
    record_evidence("reference", {"video": reference_path})

    mse = np.mean(np.square(native.astype(np.float64) - reference), axis=(1, 2, 3))
    frame_psnr = float(np.min(-10 * np.log10(np.maximum(mse, 1e-12))))
    # One B300/TensorRT 11.4 run per profile gave 66.52 dB (9 frames) and
    # 45.87 dB (93 frames). The 9-frame run with the missing provider default
    # negative prompt gave 15.95 dB on the same input. A quantized case sets its own bound:
    # the 93-frame FP8 case (30 dB) gave 36.0 dB on B200 with TensorRT 11.5, and 23.7 dB and
    # 9.8 dB with every activation scale multiplied by 0.3 and 0.1.
    limit = float(case.get("minimum_psnr_db", 24.0))
    record_evidence(
        "reference_comparison",
        {
            "label": "Guarded output against Diffusers",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "min_frame_psnr",
                    "label": "Minimum frame PSNR (dB)",
                    "scope": "independent_reference",
                    "actual": frame_psnr,
                    "operator": ">=",
                    "expected": limit,
                    "passed": frame_psnr >= limit,
                }
            ],
        },
    )
    assert frame_psnr >= limit

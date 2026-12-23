# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent waveform reconstruction parity through the public C++ SDK."""

from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import mark_loaded, record_evidence

ROOT = Path(__file__).resolve().parent
# One manifest per precision; they share the checkpoint and its pinned revision.
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
MANIFEST = next(item for item in MANIFESTS if item["precision"] == "fp32")
MANIFEST_OF = {case["name"]: item for item in MANIFESTS for case in item["testcases"]}
CASES = {case["name"]: case for item in MANIFESTS for case in item["testcases"]}
FAMILY = MANIFEST["family"]
SAMPLE_RATE = 24000
HOP = 3200


def _filters(config, option):
    return {
        item.strip()
        for raw in config.getoption(option) or []
        for item in raw.split(",")
        if item.strip()
    }


@pytest.fixture
def selected_case(request, case_name):
    models = _filters(request.config, "--e2e-model")
    if file := request.config.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _filters(request.config, "--e2e-testcase")
    if not models and not cases:
        pytest.skip("direct E2E requires an explicit selection")
    aliases = {FAMILY, *(item["name"] for item in MANIFESTS)}
    if models and not models & (aliases | set(CASES)):
        pytest.skip("selected a different model family")
    eligible = set(CASES) if not models or models & aliases else models & set(CASES)
    if cases:
        eligible &= cases
    if case_name not in eligible:
        if not eligible:
            found_elsewhere = any(
                getattr(item, "callspec", None)
                and fnmatchcase(getattr(item, "originalname", "") or "", "test_*e2e")
                and item.path != Path(__file__)
                and (other_case := item.callspec.params.get("case_name")) in cases
                and (not models or models & {item.path.parent.parent.name, other_case})
                for item in request.session.items
            )
            if not found_elsewhere:
                pytest.fail(f"requested E2E selection matches no {FAMILY} testcase")
        pytest.skip("selected a different testcase")
    return CASES[case_name]


def _read_waveform(path, rate):
    with wave.open(str(path), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, rate)
        count = stream.getnframes()
        samples = np.frombuffer(stream.readframes(count), dtype="<i2")
    assert count > 0 and len(samples) == count
    return samples.astype(np.float32) / 32768.0


def _write_wav(path, samples):
    assert samples.ndim == 1 and np.isfinite(samples).all()
    bounded = np.clip(samples, -1.0, 32767.0 / 32768.0)
    pcm = np.rint(bounded * 32768.0).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())


def _input(case, path):
    if "test_input_audio" in case:
        source = _read_waveform(ROOT / case["test_input_audio"], 16000)
        count = case["source_frames"]
        assert len(source) >= count
        # Resample this excerpt once, before storing the very WAV both paths read.
        target = np.arange(count * 3 // 2) * (2.0 / 3.0)
        samples = np.interp(target, np.arange(count), source[:count])
    else:
        time = np.arange(case["sweep_frames"]) / SAMPLE_RATE
        envelope = np.sin(np.pi * time / time[-1]) ** 2
        samples = 0.3 * envelope * np.sin(2 * np.pi * (200.0 * time + 5000.0 * time**2))
    _write_wav(path, samples)
    return _read_waveform(path, SAMPLE_RATE)


def _snapshot():
    from huggingface_hub import hf_hub_download

    snapshot = Path(hf_hub_download(
        MANIFEST["hf_id"], "config.json", revision=MANIFEST["hf_revision"], local_files_only=True
    )).parent
    for filename in ("model.safetensors", "preprocessor_config.json"):
        assert (snapshot / filename).is_file(), f"cached checkpoint is missing {filename}"
    return snapshot


@pytest.fixture(scope="session")
def prepared_bundles(tmp_path_factory):
    """The bundle of each manifest, built once per session on first use."""
    bundles = {}

    def prepare(manifest):
        if manifest["name"] not in bundles:
            assert (manifest["hf_id"], manifest["hf_revision"]) == (
                MANIFEST["hf_id"], MANIFEST["hf_revision"]
            )
            snapshot = _snapshot()
            bundle = tmp_path_factory.mktemp("vibevoice-acoustic") / manifest["bundle"]
            build(BuildRequest(
                model_dir=snapshot,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            ))
            assert bundle.is_file()
            bundles[manifest["name"]] = snapshot, bundle
        return bundles[manifest["name"]]

    return prepare


@pytest.fixture(scope="session")
def reference_model():
    import torch
    from transformers import AutoFeatureExtractor, VibeVoiceAcousticTokenizerModel

    snapshot = _snapshot()
    assert torch.cuda.is_available(), "selected E2E requires a CUDA GPU"
    extractor = AutoFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    model = VibeVoiceAcousticTokenizerModel.from_pretrained(
        snapshot, dtype=torch.float32, local_files_only=True
    ).to("cuda").eval()
    return extractor, model


def _reference(extractor, model, waveform, monkeypatch):
    import torch

    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    inputs = extractor(waveform, sampling_rate=SAMPLE_RATE, pad_to_multiple_of=HOP)

    def reconstruct(values):
        encoded = model.encode(values.to(model.device), sample=False, use_cache=False)
        audio = model.decode(encoded.latents, use_cache=False).audio
        assert tuple(audio.shape) == tuple(values.shape)
        return audio[0, 0, :waveform.size].cpu().numpy()

    # Emulate a family regression that pads the clip but bypasses the feature extractor.
    raw = torch.from_numpy(waveform).view(1, 1, -1)
    raw = torch.nn.functional.pad(raw, (0, inputs.input_values.shape[-1] - waveform.size))
    with torch.inference_mode():
        return reconstruct(inputs.input_values), reconstruct(raw)


def _native(bundle, input_path, output_path):
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    consumer = native_build / f"test_{FAMILY}_sdk_cpp"
    assert consumer.is_file(), f"missing built SDK consumer: {consumer}"
    library = runtime / f"libtrtmc_model_{FAMILY}.so"
    assert library.is_file(), f"missing family runtime: {library}"
    process = subprocess.run(
        [consumer, bundle, runtime, input_path, output_path],
        check=False, capture_output=True, text=True, timeout=90,
    )
    assert process.returncode == 0, process.stderr[-4000:]
    payload, = (json.loads(line) for line in process.stdout.splitlines() if line.startswith("{"))
    result = np.fromfile(output_path, dtype="<f4")
    assert payload == {"sample_rate": SAMPLE_RATE, "channels": 1, "frames": result.size}
    return result


def _errors(native, reference):
    assert native.shape == reference.shape and native.ndim == 1 and native.size
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    reference64 = reference.astype(np.float64)
    difference = native.astype(np.float64) - reference64
    scale = np.linalg.norm(reference64)
    assert scale > 0, "the reference must reconstruct audible nonzero PCM"
    return float(np.linalg.norm(difference) / scale), float(np.max(np.abs(difference)))


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(tmp_path, case_name, selected_case, request, monkeypatch):
    input_path = tmp_path / f"{case_name}.wav"
    waveform = _input(selected_case, input_path)
    record_evidence("inputs", {"audio": input_path, "sample_count": waveform.size})
    _, bundle = request.getfixturevalue("prepared_bundles")(MANIFEST_OF[case_name])
    native = _native(bundle, input_path, tmp_path / "native.f32")
    mark_loaded()
    extractor, model = request.getfixturevalue("reference_model")
    reference, unnormalized = _reference(extractor, model, waveform, monkeypatch)
    assert native.size == reference.size == waveform.size
    error = _errors(native, reference)
    # FP32 calibration on GB300 with TensorRT 11.5 and Transformers 5.2:
    # 2 independent builds x 2 input clips, worst relative L2 8.82e-6 and
    # worst absolute error 1.74e-5. Across the same clips, bypassing
    # normalization or shifting alignment gave relative L2 >= 0.466.
    # The fp16 bounds are in the fp16 manifest: over two runs on B200 and B300 the
    # speech case measured relative L2 <= 8.5e-3 and absolute error <= 0.032, the
    # sweep <= 5.1e-3 and <= 1.1e-3 (16 held-out LibriSpeech clips:
    # worst relative L2 3.8e-3, absolute error 8.2e-3).
    print(f"{case_name}: relative L2 {error[0]:.3g}, max absolute error {error[1]:.3g}")
    assert error[0] <= selected_case["relative_l2_max"], error
    assert error[1] <= selected_case["max_abs_max"], error
    controls = {
        "missing_normalization": _errors(unnormalized, reference),
        "wrong_alignment": _errors(np.roll(reference, 80), reference),
    }
    record_evidence("negative_controls", {
        key: {"relative_l2": relative, "max_abs": maximum}
        for key, (relative, maximum) in controls.items()
    })
    assert all(
        relative > selected_case["relative_l2_max"] or maximum > selected_case["max_abs_max"]
        for relative, maximum in controls.values()
    ), controls

    native_wav, reference_wav = tmp_path / "native.wav", tmp_path / "reference.wav"
    _write_wav(native_wav, native)
    _write_wav(reference_wav, reference)
    record_evidence("native", {"audio": native_wav, "samples": native.size})
    record_evidence("reference", {"audio": reference_wav, "samples": reference.size})
    metrics = (("relative_l2", "Relative L2", error[0]), ("max_abs", "Maximum absolute error", error[1]))
    record_evidence("reference_comparison", {
        "label": "Waveform against Transformers FP32",
        "scope": "independent_reference",
        "enforced": True,
        "native": native_wav,
        "reference": reference_wav,
        "checks": [
            {
                "name": name, "label": label, "scope": "independent_reference",
                "actual": value, "operator": "<=", "expected": selected_case[f"{name}_max"],
                "passed": value <= selected_case[f"{name}_max"],
            }
            for name, label, value in metrics
        ],
    })


def test_fixture_inputs_are_nonempty_canonical_wavs(tmp_path):
    lengths = set()
    for name, case in CASES.items():
        path = tmp_path / f"{name}.wav"
        waveform = _input(case, path)
        assert 0 < waveform.size <= 224000 and waveform.size % HOP
        lengths.add(waveform.size)
        assert np.max(np.abs(waveform)) > 0.01
        assert path.read_bytes()[36:40] == b"data"
    assert lengths == {HOP - 1, 224000 - 1}


def test_every_manifest_shares_the_checkpoint_and_names_its_cases():
    assert sorted(item["precision"] for item in MANIFESTS) == ["fp16", "fp32"]
    for item in MANIFESTS:
        assert (item["hf_id"], item["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
        for case in item["testcases"]:
            assert case["premerge"] is True
            assert case["name"].startswith(item["name"] + "-")


def test_wav_preview_saturates_finite_values_before_scaling(tmp_path):
    path = tmp_path / "preview.wav"
    value = np.finfo(np.float32).max
    with np.errstate(over="raise"):
        _write_wav(path, np.array([-value, value], dtype=np.float32))
    np.testing.assert_array_equal(
        _read_waveform(path, SAMPLE_RATE), np.array([-1.0, 32767.0 / 32768.0], dtype=np.float32)
    )


def test_waveform_metrics_detect_scale_shift_and_invalid_shapes():
    samples = np.array([0.125, 0.25, -0.125, -0.25], dtype=np.float32)
    assert _errors(samples, samples) == (0.0, 0.0)
    assert _errors(samples * 0.5, samples) == (0.5, 0.125)
    assert _errors(np.roll(samples, 1), samples)[0] > 0.005
    with pytest.raises(AssertionError):
        _errors(samples[:-1], samples)
    with pytest.raises(AssertionError):
        _errors(np.full_like(samples, np.inf), samples)


@pytest.mark.parametrize(
    ("models", "testcase", "exception"),
    [
        ([FAMILY, "seggpt"], "seggpt-case", pytest.skip.Exception),
        ([FAMILY, "seggpt-case"], "seggpt-case", pytest.skip.Exception),
        ([FAMILY], "seggpt-case", pytest.fail.Exception),
        ([FAMILY, "other"], "seggpt-case", pytest.fail.Exception),
        ([FAMILY, "seggpt"], "missing-case", pytest.fail.Exception),
    ],
)
def test_mixed_family_testcase_selection(models, testcase, exception):
    cases = {"--e2e-model": models, "--e2e-testcase": [testcase]}
    other = SimpleNamespace(
        path=ROOT.parents[1] / "seggpt/tests/test_e2e.py",
        originalname="test_e2e",
        callspec=SimpleNamespace(params={"case_name": "seggpt-case"}),
    )
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=cases.get),
        session=SimpleNamespace(items=[other]),
    )
    with pytest.raises(exception):
        selected_case.__wrapped__(request, next(iter(CASES)))

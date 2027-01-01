# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned modular image pipeline through native TensorRT and command-line PNG."""

import gc
import types
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for case_name, (manifest, case) in CASES.items():
        if models and not models.intersection({"audioldm2", manifest["name"], case_name}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select AudioLDM2 E2E explicitly")]
        parameters.append(pytest.param(case_name, id=case_name, marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint(manifest):
    if path := os.environ.get("TRTMC_AUDIOLDM2_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


def check_tokenizers(manifest, root, native_build, tmp_path):
    from transformers import AutoTokenizer
    from families.audioldm2.tokenizers import t5_model

    texts = [
        "A dog is barking.",
        "",
        "  hello   world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "a <extra_id_0> red house",
        "<pad> </s> <unk>",
        "<s>Hello</s>",
        "▁ hello",
        "1234567?!  (blue)",
        "a   <mask> dog",
        "<mask><mask>",
        "we're I'M can't he'll",
        "a\u00a0<mask>b",
        "emoji 🐕🎵",
        "\u2003 hello\u202fworld\u2003",
        "\r\t\n",
        "hello\u0000world",
    ]
    descriptions = []
    paths = []
    expected = {}
    for name, folder in (("clap", "tokenizer"), ("t5", "tokenizer_2")):
        tokenizer = AutoTokenizer.from_pretrained(
            root / folder, local_files_only=True, trust_remote_code=manifest["trust_remote_code"]
        )
        description = json.loads(tokenizer.backend_tokenizer.to_str())
        path = tmp_path / (name + "-tokenizer.json")
        path.write_text(json.dumps(description))
        descriptions.append(description)
        paths.append(str(path))
        expected[name] = [tokenizer.encode(text) for text in texts]
    model, inputs = tmp_path / "t5.model", tmp_path / "tokenizer-inputs.json"
    model.write_bytes(t5_model(descriptions[1]))
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "audioldm2_tokenizer"), *paths, str(model), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert json.loads(result.stdout) == expected


def reference(manifest, root, case, initial, tmp_path):
    import torch
    import diffusers
    import transformers
    from diffusers import AudioLDM2Pipeline
    from transformers.generation.utils import GenerationMixin
    from torch.nn.attention import sdpa_kernel, SDPBackend

    assert diffusers.__version__ == manifest["diffusers_version"]
    assert transformers.__version__ == manifest["transformers_version"]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = AudioLDM2Pipeline.from_pretrained(root, torch_dtype=torch.float32, local_files_only=True)
    # GPT2Model's generic generation bookkeeping moved out of PreTrainedModel in v5.
    # Restore that callback only; the checkpoint modules and pipeline math stay upstream.
    assert not hasattr(pipe.language_model, "_update_model_kwargs_for_generation")
    pipe.language_model._update_model_kwargs_for_generation = types.MethodType(
        GenerationMixin._update_model_kwargs_for_generation, pipe.language_model
    )
    # The first DDIM step amplifies FP32 UNet rounding differences between GPUs.
    # Evaluate the upstream UNet in FP64 and return FP32 noise to the pipeline.
    pipe.unet.double()

    def promote_unet_inputs(_module, args, kwargs):
        sample, timestep = args
        return (sample.double(), timestep), kwargs | {
            "encoder_hidden_states": kwargs["encoder_hidden_states"].double(),
            "encoder_hidden_states_1": kwargs["encoder_hidden_states_1"].double(),
            "encoder_attention_mask_1": kwargs["encoder_attention_mask_1"].double(),
        }

    def restore_unet_output(_module, _args, output):
        (noise,) = output
        return (noise.float(),)

    pipe.unet.register_forward_pre_hook(promote_unet_inputs, with_kwargs=True)
    pipe.unet.register_forward_hook(restore_unet_output)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    assert all(p.dtype == torch.float64 for p in pipe.unet.parameters())
    for name in (
        "text_encoder",
        "text_encoder_2",
        "projection_model",
        "language_model",
        "vae",
        "vocoder",
    ):
        assert all(p.dtype == torch.float32 for p in getattr(pipe, name).parameters())
    results = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for i, prompt in enumerate(case["prompts"]):
            output = pipe(
                prompt,
                negative_prompt=case["negative_prompts"][i],
                num_inference_steps=case["steps"][i],
                audio_length_in_s=2.56,
                guidance_scale=case["guidance_scales"][i],
                num_waveforms_per_prompt=1,
                latents=torch.from_numpy(initial[i]).cuda(),
                output_type="np",
            )
            wave = np.asarray(output.audios, dtype=np.float32)
            assert wave.shape == (1, 40960) and np.isfinite(wave).all()
            path = tmp_path / f"reference-{i}.f32"
            wave.tofile(path)
            results.append(str(path))
    del pipe, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def log_spectrum(wave):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, 512), 1024)[::256]
    power = np.abs(np.fft.rfft(frames * np.hanning(1024), axis=-1)) ** 2
    return 10 * np.log10(power + 1e-8)


def compare_waveform(wave, ref, case):
    """Sample bounds for FP32 cases; spectral distance and SNR bounds for 16-bit cases."""
    if "waveform_atol" in case:
        np.testing.assert_allclose(
            wave, ref, atol=case["waveform_atol"], rtol=case["waveform_rtol"]
        )
        return {}
    error = wave.astype(np.float64) - ref
    snr = float(10 * np.log10((ref.astype(np.float64) ** 2).sum() / (error**2).sum()))
    distance = float(np.sqrt(((log_spectrum(wave) - log_spectrum(ref)) ** 2).mean(-1)).mean())
    assert distance <= case["max_log_spectral_distance_db"], distance
    assert snr >= case["min_snr_db"], snr
    return dict(log_spectral_distance_db=distance, snr_db=snr)


def check_small_math(precision):
    from families.audioldm2.tests.text_check import check_text
    from families.audioldm2.tests.audio_check import check_audio

    check_text(precision)
    check_audio(precision)


def test_official_checkpoint_e2e(case_name, tmp_path):
    import soundfile as sf

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32_with_fp64_unet"
    root, runtime = checkpoint(manifest), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "audioldm2"
    assert (runtime / "libtrtmc_model_audioldm2.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = ["cmake", "--build", str(native_build), "--target", "audioldm2_tokenizer", "audioldm2_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    with evidence_stage("reference_math"):
        check_small_math(manifest["precision"])
    with evidence_stage("tokenizer"):
        check_tokenizers(manifest, root, native_build, tmp_path)
    initial = [
        np.random.default_rng(seed).standard_normal((1, 8, 64, 16)).astype(np.float32)
        for seed in case["seeds"]
    ]
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(manifest, root, case, initial, tmp_path)
    np.testing.assert_array_equal(
        np.fromfile(expected[0], np.float32), np.fromfile(expected[-1], np.float32)
    )
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
    requests = []
    for i, prompt in enumerate(case["prompts"]):
        path = tmp_path / f"initial-{i}.f32"
        initial[i].tofile(path)
        requests.append(
            dict(
                prompt=prompt,
                negative_prompt=case["negative_prompts"][i],
                steps=case["steps"][i],
                guidance_scale=case["guidance_scales"][i],
                initial_file=str(path),
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [
            str(native_build / "audioldm2_e2e"),
            str(bundle),
            str(runtime),
            str(inputs),
            str(tmp_path),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected)
    observed, quality = [], []
    for item, path in zip(actual, expected):
        assert item["sample_rate"] == 16000 and item["channels"] == 1 and item["samples"] == 40960
        wave, ref = np.fromfile(tmp_path / item["file"], np.float32), np.fromfile(path, np.float32)
        assert wave.shape == ref.shape == (40960,) and np.isfinite(wave).all()
        quality.append(compare_waveform(wave, ref, case))
        observed.append(wave)
    record_evidence("quality", quality)
    np.testing.assert_array_equal(observed[0], observed[-1])
    with evidence_stage("cli"):
        output = tmp_path / "audio.wav"
        command = [
            os.environ["TRTMC_BINARY"],
            "generate-audio-diffusion",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompts"][0],
            "--negative-prompt",
            case["negative_prompts"][0],
            "--initial-latents-raw",
            requests[0]["initial_file"],
            "--num-steps",
            str(case["steps"][0]),
            "--guidance-scale",
            str(case["guidance_scales"][0]),
            "--duration-seconds",
            "2.56",
            "--seed",
            "437",
            "--output",
            str(output),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        metadata = json.loads(result.stdout.strip().splitlines()[-1])
        assert (
            metadata["sample_rate"] == 16000
            and metadata["num_channels"] == 1
            and metadata["num_samples"] == 40960
        )
        wave, rate = sf.read(output, dtype="float32")
        assert rate == 16000 and wave.shape == (40960,)
        np.testing.assert_array_equal(wave, observed[0])
        compare_waveform(wave, np.fromfile(expected[0], np.float32), case)
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)

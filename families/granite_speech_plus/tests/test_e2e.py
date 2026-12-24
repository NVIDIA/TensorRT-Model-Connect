# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned GraniteSpeechPlus checkpoint through the native abstract multimodal Task.

Oracles: a case without ``logit_margin`` (FP32 bundle) must generate exactly the FP32
Transformers model's greedy tokens and text. A case with ``logit_margin`` (bf16 bundle, whose
rounding can flip a near tie) passes when every generated token is within that margin of the
FP32 model's largest logit given the same audio and the bundle's own earlier tokens, and
generation stops at the token cap or at EOS.
"""

import gc
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text())
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
# Every manifest builds the same pinned checkpoint, at its own precision.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS.values()}) == 1
MANIFEST = MANIFESTS["granite-speech-4.1-2b-plus"]
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}
EOS = 100257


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
    for name, manifest in OWNER.items():
        case = next(c for c in manifest["testcases"] if c["name"] == name)
        if models and not models.intersection(
            {"granite_speech_plus", manifest["name"], case["name"]}
        ):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = (
            [] if selected else [pytest.mark.skip(reason="select GraniteSpeechPlus E2E explicitly")]
        )
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_GRANITE_SPEECH_PLUS_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures(audio_path):
    import wave

    with wave.open(str(Path(__file__).parent / audio_path)) as f:
        assert f.getframerate() == 16000 and f.getnchannels() == 1 and f.getsampwidth() == 2
        speech = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / np.float32(
            32768
        )
    assert len(speech) == 66560
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(66560, dtype=np.float64) / 16000)).astype(
        np.float32
    )
    return [speech, speech[::-1].copy(), tone, speech.copy()]


def prompt(processor):
    return processor.apply_chat_template(
        [
            dict(
                role="user", content="<|audio|>can you transcribe the speech into a written format?"
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def check_inputs(processor, native_build, tmp_path, signals, case):
    import torch

    mel = processor.audio_processor.mel_filters
    config = tmp_path / "frontend.json"
    config.write_text(
        json.dumps(
            dict(
                window=mel.spectrogram.window.tolist(),
                mel_filters=mel.mel_scale.fb.T.contiguous().reshape(-1).tolist(),
            )
        )
    )
    for i, samples in enumerate(signals[:3]):
        source = tmp_path / f"frontend-input-{i}.f32"
        destination = tmp_path / f"frontend-output-{i}.f32"
        samples.tofile(source)
        subprocess.run(
            [
                str(native_build / "granite_speech_plus_frontend"),
                str(config),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        expected = processor.audio_processor(torch.from_numpy(samples.copy()))[
            "input_features"
        ].numpy()
        actual = np.fromfile(destination, np.float32).reshape(1, 208, 160)
        print("frontend", i, float(np.max(np.abs(actual - expected))), flush=True)
        np.testing.assert_allclose(actual, expected, atol=case["frontend_atol"], rtol=0)


def reference(root, processor, signals, case):
    import torch
    from transformers import GraniteSpeechPlusForConditionalGeneration
    from families.granite_speech_plus.model import load_weights

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = GraniteSpeechPlusForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert (
        not info["missing_keys"]
        and not info["mismatched_keys"]
        and not info["error_msgs"]
        and not info["unexpected_keys"]
    )
    raw = load_weights(root)
    state = model.state_dict()
    assert set(raw) == set(state) - {"lm_head.weight"}
    for name, value in raw.items():
        np.testing.assert_array_equal(
            value.astype(np.float32) if value.dtype.kind == "V" else value,
            state[name].detach().numpy(),
        )
    np.testing.assert_array_equal(
        state["lm_head.weight"].detach().numpy(),
        state["model.language_model.embed_tokens.weight"].detach().numpy(),
    )
    del raw, state
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for samples in signals:
            inputs = processor(
                text=prompt(processor),
                audio=torch.from_numpy(samples.copy()),
                sampling_rate=case["sample_rate"],
                return_tensors="pt",
            ).to("cuda")
            output = model.generate(
                **inputs, use_cache=False, do_sample=False, max_new_tokens=case["max_new_tokens"]
            )
            ids = output[0, inputs.input_ids.shape[1] :].tolist()
            results.append(
                dict(token_ids=ids, text=processor.tokenizer.decode(ids, skip_special_tokens=True))
            )
    del model, inputs, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def greedy_gaps(root, processor, signals, case, outputs):
    """Per request, the FP32 model's largest logit minus the logit of each native token, with
    the same audio and the native tokens before it (one teacher-forced pass per request)."""
    import torch
    from transformers import GraniteSpeechPlusForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GraniteSpeechPlusForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
    )
    model = model.cuda().eval()
    gaps = []
    with torch.inference_mode():
        for samples, output in zip(signals, outputs):
            inputs = processor(
                text=prompt(processor),
                audio=torch.from_numpy(samples.copy()),
                sampling_rate=case["sample_rate"],
                return_tensors="pt",
            ).to("cuda")
            ids = output["token_ids"]
            start = inputs.input_ids.shape[1]
            tail = torch.tensor([ids[:-1]], dtype=inputs.input_ids.dtype, device="cuda")
            full = torch.cat([inputs.input_ids, tail], 1)
            extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
            logits = model(input_ids=full, attention_mask=torch.ones_like(full), **extra).logits
            logits = logits[0, start - 1 :]
            chosen = logits[torch.arange(len(ids)), torch.tensor(ids)]
            gaps.append((logits.max(-1).values - chosen).cpu().tolist())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return gaps


def check_near_greedy(root, processor, signals, case, actual, expected):
    """A bf16 or FP8 bundle: every native token near the FP32 reference's greedy choice."""
    assert len(actual) == len(expected)
    assert actual[0] == actual[-1] and actual[0]["text"]
    with evidence_stage("reference_gaps"):
        gaps = greedy_gaps(root, processor, signals, case, actual)
    largest = max(max(g) for g in gaps)
    same = sum(a == e for a, e in zip(actual, expected))
    print(
        f"largest greedy logit gap {largest:.4g} (bound {case['logit_margin']}), "
        f"{same}/{len(actual)} outputs equal to the FP32 reference",
        flush=True,
    )
    record_evidence(
        "reference_comparison",
        dict(largest_greedy_logit_gap=largest, bound=case["logit_margin"], equal_outputs=same),
    )
    assert largest <= case["logit_margin"], (
        f"greedy logit gap {largest:.4g} > {case['logit_margin']}"
    )
    for output in actual:
        ids = output["token_ids"]
        assert len(ids) == case["max_new_tokens"] or ids[-1] == EOS
        assert output["text"] == processor.tokenizer.decode(ids, skip_special_tokens=True)


def test_official_checkpoint_e2e(case_name, tmp_path):
    import wave
    from transformers import GraniteSpeechProcessor
    from families.granite_speech_plus.tests.math_check import check_stages

    manifest = OWNER[case_name]
    case = next(c for c in manifest["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    check_stages()
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert os.environ.get("TRTMC_NATIVE_BUILD_DIR"), (
        "set TRTMC_NATIVE_BUILD_DIR to a CMake build tree with tests enabled"
    )
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "test_granite_speech_plus_sdk_cpp",
        "granite_speech_plus_frontend",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert (
        resolve_family(load_model_metadata(root))[0] == "granite_speech_plus"
        and (runtime / "libtrtmc_model_granite_speech_plus.so").is_file()
    )
    processor = GraniteSpeechProcessor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    signals = fixtures(case["test_input_audio"])
    assert all(s.shape == (case["num_samples"],) for s in signals)
    check_inputs(processor, native_build, tmp_path, signals, case)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    source = {"model_dir": str(root), "source": "local_override"}
    if not os.environ.get("TRTMC_GRANITE_SPEECH_PLUS_MODEL_DIR"):
        source.update(
            source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]
        )
    record_evidence("checkpoint", source)
    with evidence_stage("reference"):
        expected = reference(root, processor, signals, case)
    assert (
        expected[0] == expected[-1]
        and expected[0]["text"]
        and expected[0]["token_ids"] != expected[2]["token_ids"]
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
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
    requests = []
    for i, samples in enumerate(signals):
        path = tmp_path / f"audio-{i}.f32"
        samples.tofile(path)
        requests.append(dict(file=str(path), max_output_tokens=case["max_new_tokens"]))
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [
            str(native_build / "test_granite_speech_plus_sdk_cpp"),
            str(bundle),
            str(runtime),
            str(inputs),
        ]
        p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(p.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
        record_evidence("native", actual)
    if "logit_margin" in case:
        check_near_greedy(root, processor, signals, case, actual, expected)
        expected = actual
    else:
        assert actual == expected
    wav = tmp_path / "audio.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(case["sample_rate"])
        f.writeframes(np.rint(signals[0] * 32768).astype("<i2").tobytes())
    with evidence_stage("cli"):
        command = [
            str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
            "transcribe",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--input",
            str(wav),
            "--max-output-tokens",
            str(case["max_new_tokens"]),
        ]
        p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        cli = json.loads(p.stdout.strip().splitlines()[-1])
        assert cli["text"] == expected[0]["text"] and cli["token_ids"] == expected[0]["token_ids"]
        record_evidence("commands", dict(argv=command))

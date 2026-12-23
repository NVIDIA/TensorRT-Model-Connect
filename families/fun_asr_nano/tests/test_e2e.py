# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned FunASR Nano through native PCM preprocessing, transcription and CLI.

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
import wave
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
MANIFEST = MANIFESTS["fun-asr-nano-2512"]
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}
EOS = 151645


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
        if models and not models.intersection({"fun_asr_nano", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select FUN_ASR_NANO E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_FUN_ASR_NANO_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures():
    with wave.open(str(Path(__file__).parent / "data/speech_16k_mono.wav")) as f:
        assert f.getframerate() == 16000 and f.getnchannels() == 1 and f.getsampwidth() == 2
        voice = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    tone = (np.sin(np.arange(64000, dtype=np.float64) * 2 * np.pi * 220 / 16000) * 0.2).astype(
        np.float32
    )
    values = [
        voice[24000:56000],
        voice[32000:48000],
        voice[24000:56000],
        np.zeros(400, np.float32),
        tone,
        voice[32000:48000],
        voice[24000:56000],
    ]
    languages = ["", "", "en", "", "zh", "ja", ""]
    audio = [
        np.rint(np.clip(x, -1, 1) * 32767).astype("<i2").astype(np.float32) / np.float32(32768)
        for x in values
    ]
    assert audio[0].std() > 0.005
    return audio, languages


def reference(root, audio, languages, case, tmp_path):
    import torch
    from transformers import FunAsrNanoForConditionalGeneration, FunAsrNanoProcessor
    from families.fun_asr_nano.model import tokenizer_contract

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = FunAsrNanoProcessor.from_pretrained(root, local_files_only=True)
    model, info = FunAsrNanoForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    contract = tokenizer_contract(root, model.config.text_config.vocab_size)
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for i, (values, language) in enumerate(zip(audio, languages)):
            inputs = processor.apply_transcription_request(
                values,
                language=language or None,
                audio_kwargs={"padding": "max_length", "max_length": case["feature_capacity"]},
                return_tensors="pt",
            )
            inputs.pop("num_audio_tokens", None)
            assert inputs["input_features"].shape == (1, case["feature_capacity"], 560)
            frames = int(inputs["input_features_mask"].sum())
            prompt = contract["prefixes"][language] + [151646] * frames + contract["suffix"]
            assert inputs["input_ids"][0].tolist() == prompt
            np.savez(
                tmp_path / f"reference-{i}.npz",
                features=inputs["input_features"].numpy(),
                mask=inputs["input_features_mask"].numpy(),
                prompt=inputs["input_ids"].numpy(),
            )
            generated = model.generate(
                **{k: v.cuda() for k, v in inputs.items()},
                do_sample=False,
                max_new_tokens=case["max_new_tokens"],
                use_cache=False,
            )
            ids = generated[0, len(prompt) :].cpu().tolist()
            results.append(
                dict(token_ids=ids, text=processor.decode(ids, skip_special_tokens=True))
            )
            print("reference", i, language, results[-1], flush=True)
    assert results[0] == results[-1] and results[0] != results[3]
    del model, inputs, generated
    gc.collect()
    torch.cuda.empty_cache()
    return results


def greedy_gaps(root, tmp_path, outputs):
    """Per request, the FP32 model's largest logit minus the logit of each native token, with
    the same audio and the native tokens before it (one teacher-forced pass per request)."""
    import torch
    from transformers import FunAsrNanoForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = FunAsrNanoForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
    )
    model = model.cuda().eval()
    gaps = []
    with torch.inference_mode():
        for i, output in enumerate(outputs):
            saved = np.load(tmp_path / f"reference-{i}.npz")
            prompt = saved["prompt"][0].tolist()
            ids = output["token_ids"]
            logits = model(
                input_ids=torch.tensor([prompt + ids[:-1]]).cuda(),
                input_features=torch.from_numpy(saved["features"]).cuda(),
                input_features_mask=torch.from_numpy(saved["mask"]).cuda(),
            ).logits[0, len(prompt) - 1 :]
            chosen = logits[torch.arange(len(ids)), torch.tensor(ids)]
            gaps.append((logits.max(-1).values - chosen).cpu().tolist())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return gaps


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.fun_asr_nano.tests.math_check import check_stages
    from families.fun_asr_nano.fbank import hamming_window, mel_filters

    manifest = OWNER[case_name]
    case = next(c for c in manifest["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    check_stages()
    root = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "fun_asr_nano_e2e",
        "fun_asr_nano_frontend",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    assert (runtime / "libtrtmc_model_fun_asr_nano.so").is_file()
    audio, languages = fixtures()
    record_evidence(
        "inputs",
        dict(
            manifest=manifest,
            case=case,
            sample_lengths=[len(a) for a in audio],
            languages=languages,
        ),
    )
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, audio, languages, case, tmp_path)
    record_evidence("reference", expected)
    frontend = tmp_path / "frontend.json"
    frontend.write_text(
        json.dumps(
            dict(
                window=hamming_window(400).tolist(),
                mel_filters=mel_filters(80, 512, 16000).reshape(-1).tolist(),
            )
        )
    )
    requests = []
    for i, (values, language) in enumerate(zip(audio, languages)):
        path = tmp_path / f"input-{i}.f32"
        values.tofile(path)
        out = tmp_path / f"features-{i}.f32"
        subprocess.run(
            [str(native_build / "fun_asr_nano_frontend"), str(frontend), str(path), str(out)],
            check=True,
            timeout=30,
        )
        reference_features = np.load(tmp_path / f"reference-{i}.npz")
        count = int(reference_features["mask"].sum())
        actual = np.fromfile(out, dtype=np.float32).reshape(1, count, 560)
        np.testing.assert_allclose(
            actual, reference_features["features"][:, :count], atol=case["frontend_atol"], rtol=0
        )
        requests.append(
            dict(
                file=str(path),
                samples=len(values),
                language=language,
                max_new_tokens=case["max_new_tokens"],
            )
        )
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
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "fun_asr_nano_e2e"), str(bundle), str(runtime), str(inputs)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    if "logit_margin" in case:
        check_near_greedy(root, tmp_path, case, actual, expected)
        expected = actual
    else:
        assert actual == expected
    wav = tmp_path / "input.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(np.rint(audio[0] * 32768).astype("<i2").tobytes())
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
            "--source-language",
            "auto",
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        actual_cli = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
        assert (
            actual_cli["token_ids"] == expected[0]["token_ids"]
            and actual_cli["text"] == expected[0]["text"]
        )
    record_evidence("native", actual)


def check_near_greedy(root, tmp_path, case, actual, expected):
    """A bf16 bundle: every native token near the FP32 reference's greedy choice."""
    from transformers import FunAsrNanoProcessor

    processor = FunAsrNanoProcessor.from_pretrained(root, local_files_only=True)
    assert len(actual) == len(expected)
    assert actual[0] == actual[-1] and actual[0] != actual[3]
    with evidence_stage("reference_gaps"):
        gaps = greedy_gaps(root, tmp_path, actual)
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
        assert output["text"] == processor.decode(ids, skip_special_tokens=True)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the public C++ Task with a real WAV and compare Transformers generation."""

import json
import os
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "musicflamingo"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((TEST_ROOT / "manifests/music-flamingo-2601.json").read_text(encoding="utf-8"))
CASES = {case["name"]: (None, MANIFEST, case) for case in MANIFEST["testcases"]}


def _csv_values(values) -> set[str]:
    return {item.strip() for value in values or [] for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    """Names selected by --e2e-model or --e2e-models-file, and the cases selected by --e2e-testcase."""
    models = _csv_values(config.getoption("--e2e-model"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return models, _csv_values(config.getoption("--e2e-testcase"))


def _collected_cases(items) -> set[str]:
    """The E2E cases of every family collected in this session: the ``case_name`` parameter of each
    ``test_*e2e`` item."""
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "") and "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name: str, config, collected: set[str]) -> None:
    """Skip a case that is not selected; fail a selection that names this family but none of its cases."""
    models, testcases = _selection(config)
    if not (models or testcases):
        pytest.skip("direct E2E requires --e2e-model, --e2e-models-file or --e2e-testcase")
    owned = {name for name, (_, manifest, _) in CASES.items() if {FAMILY, manifest["name"], name} & models}
    if models and case_name not in owned:
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        # A selection that shares no case with this family's selected cases, or, without --e2e-model, with the E2E
        # cases collected in this session, is wrong and must not pass by running none.
        if models and not owned & testcases:
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches none of the selected {FAMILY} cases: "
                        f"{sorted(owned)}")
        if not models and not testcases & collected:
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session")
        pytest.skip(f"{case_name} was not selected")


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    """The manifest's pinned snapshot, from the local Hugging Face cache only (the pre-merge runs offline)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    hf_id, revision = manifest["hf_id"], manifest["hf_revision"]
    try:
        snapshot = Path(snapshot_download(
            repo_id=hf_id, revision=revision, local_files_only=True,
            allow_patterns=["*.json", "*.jinja", "*.safetensors"],
        ))
    except LocalEntryNotFoundError as error:
        raise AssertionError(f"{hf_id} at {revision} is not in the Hugging Face cache; download it first "
                             f"(hf download {hf_id} --revision {revision})") from error
    assert (snapshot / "config.json").is_file(), snapshot
    return snapshot


def _run_json(command):
    process = subprocess.run(command, check=False, text=True, capture_output=True, timeout=600)
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


def _reference(model_dir, wav, prompt, token_limit):
    import torch
    from transformers import AutoProcessor, MusicFlamingoForConditionalGeneration

    with wave.open(str(wav)) as reader:
        assert (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) == (1, 2, 16000)
        waveform = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(np.float32) / 32768
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": wav.name}, {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=[waveform], sampling_rate=16000, return_tensors="pt").to("cuda")
    inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
    model = MusicFlamingoForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager",
    ).eval().to("cuda")
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, repetition_penalty=1.0, max_new_tokens=token_limit, use_cache=True)
    reference_ids = generated[0, inputs["input_ids"].shape[1]:].tolist()
    stops = model.generation_config.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]
    if reference_ids and reference_ids[-1] in stops:
        reference_ids.pop()
    reference_text = processor.tokenizer.decode(reference_ids, skip_special_tokens=True)
    del generated, inputs, model
    torch.cuda.empty_cache()
    return reference_text, reference_ids


def write_melody(path: Path, seconds: int) -> None:
    """Create a pitched, pulsed melody with bass and upper partials."""
    rate = 16_000
    samples_per_note = rate // 2
    time = np.arange(samples_per_note, dtype=np.float64) / rate
    envelope = np.minimum(time * 50.0, 1.0) * np.exp(-4.5 * time)
    notes = []
    for semitone in (0, 4, 7, 12, 7, 4, 2, 0):
        frequency = 261.625565 * 2 ** (semitone / 12)
        phase = (2 * np.pi * frequency) * time
        notes.append(
            envelope * (0.42 * np.sin(phase) + 0.16 * np.sin(2 * phase) +
                        0.19 * np.sin(phase / 2))
        )
    pcm = np.resize(np.concatenate(notes), rate * seconds)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(np.rint(pcm * 32767).astype("<i2").tobytes())


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    return tmp_path_factory.mktemp(f"{FAMILY}-bundle")


def _bundle(bundle_dir, manifest, model_dir):
    bundle = bundle_dir / manifest["bundle"]
    if not bundle.is_file():
        build(BuildRequest(model_dir=model_dir, output_path=bundle, family=FAMILY,
                           task=manifest["task"], precision=manifest["precision"],
                           max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"]))
    return bundle


@covers_variant(precision="bf16")
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name, request, tmp_path, bundle_dir):
    _require_selected(case_name, request.config, _collected_cases(request.session.items))
    _, manifest, case = CASES[case_name]
    native_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    runtime = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    consumer = _required_path(str(native_dir / "test_musicflamingo_sdk_cpp"), "native SDK consumer")
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    model_dir = _model_dir(manifest)
    wav = tmp_path / f"{case_name}.wav"
    write_melody(wav, case["seconds"])
    prompt = case["prompt"]
    limit = case["max_new_tokens"]
    record_evidence("inputs", {"audio": wav, "prompt": prompt, "max_new_tokens": limit})
    bundle = _bundle(bundle_dir, manifest, model_dir)
    native = _run_json([str(consumer), str(bundle), str(runtime), str(wav), prompt, str(limit)])
    cli = _run_json([
        str(binary), FAMILY, "run", str(bundle), "--runtime-root", str(runtime),
        "--audio", str(wav), "--prompt", prompt, "--max-new-tokens", str(limit),
    ])
    native_text, native_ids = native["text"], native["token_ids"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    reference_text, reference_ids = _reference(model_dir, wav, prompt, limit)
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    expected_matches = native_text.strip().casefold() == case["expected_answer"]
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps({"text": reference_text, "token_ids": reference_ids}), encoding="utf-8")
    checks = [
        ("tokens_equal", "Generated tokens match", "independent_reference", native_ids == reference_ids),
        ("text_equal", "Decoded text matches", "independent_reference", native_text == reference_text),
        ("answer_matches", "Answer matches the recording", "contract", expected_matches),
        ("cli_matches_sdk", "CLI matches C++ Task", "contract", cli == native),
    ]
    record_evidence("reference_comparison", {
        "label": "Answer from the original WAV",
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            {"name": name, "label": label, "scope": scope, "actual": int(passed),
             "operator": "==", "expected": 1, "passed": passed}
            for name, label, scope, passed in checks
        ],
    })
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert expected_matches
    assert cli == native

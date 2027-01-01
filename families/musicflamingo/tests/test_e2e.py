# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the public C++ Task with a real WAV and compare Transformers generation.

The BF16 bundle must reproduce the Transformers BF16 greedy tokens exactly. The
FP8 bundle (``quantization`` in its manifest) must give the expected answer;
Transformers, forced through the native tokens, must rank each of them within
``near_tie_logit_tolerance`` of its top logit; and the bundle's decoder,
teacher-forced along the Transformers answer to ``teacher_forced_prompt``, must
stay within ``teacher_forced_kl_mean`` (``thresholds/<case>.json``).
"""

import json
import os
import re
import struct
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
MANIFESTS = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((TEST_ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (None, manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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


def _reference(model_dir, wav, prompt, token_limit, case=None, forced=None):
    """Transformers BF16 greedy text and ids, and for FP8 cases the reference data.

    With ``forced`` ids the result has their logit gaps (top logit minus the
    logit of each forced token, the model forced through the preceding ones).
    A case with ``teacher_forced_prompt`` also gets the greedy answer to it, its
    log-probabilities and the decoder input rows (audio rows included), for
    ``_engine_kl``.
    """
    import torch
    from transformers import AutoProcessor, MusicFlamingoForConditionalGeneration

    with wave.open(str(wav)) as reader:
        assert (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) == (1, 2, 16000)
        waveform = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(np.float32) / 32768
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = MusicFlamingoForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager",
    ).eval().to("cuda")
    stops = model.generation_config.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]

    def inputs_for(text_prompt):
        messages = [{"role": "user", "content": [
            {"type": "audio", "audio": wav.name}, {"type": "text", "text": text_prompt},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, audio=[waveform], sampling_rate=16000, return_tensors="pt").to("cuda")
        inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
        return inputs

    def answer(inputs, limit):
        generated = model.generate(**inputs, do_sample=False, repetition_penalty=1.0, max_new_tokens=limit,
                                   use_cache=True)
        ids = generated[0, inputs["input_ids"].shape[1]:].tolist()
        if ids and ids[-1] in stops:
            ids.pop()
        return ids

    captured = {}
    language_model = getattr(getattr(model, "model", model), "language_model", None) or model.language_model
    hook = language_model.register_forward_pre_hook(
        lambda module, args, kwargs: captured.update(rows=kwargs.get("inputs_embeds")), with_kwargs=True)

    def forced_logits(inputs, tokens):
        length = inputs["input_ids"].shape[1]
        sequence = torch.cat([inputs["input_ids"], torch.tensor([tokens], device="cuda")], 1)
        batch = {**inputs, "input_ids": sequence, "attention_mask": torch.ones_like(sequence)}
        return model(**batch).logits[0, length - 1 : length - 1 + len(tokens)].float()

    try:
        with torch.inference_mode():
            inputs = inputs_for(prompt)
            reference_ids = answer(inputs, token_limit)
            result = {"ids": reference_ids, "text": processor.tokenizer.decode(reference_ids, skip_special_tokens=True)}
            if forced:
                logits = forced_logits(inputs, forced)
                chosen = logits.gather(1, torch.tensor(forced, device="cuda")[:, None])[:, 0]
                result["gaps"] = (logits.max(-1).values - chosen).tolist()
            if case and case.get("teacher_forced_prompt"):
                inputs = inputs_for(case["teacher_forced_prompt"])
                tokens = answer(inputs, case["teacher_forced_tokens"])
                logits = forced_logits(inputs, tokens)
                result["teacher_forced"] = {
                    "rows": captured["rows"][0].float().cpu(),
                    "prompt_rows": inputs["input_ids"].shape[1],
                    "log_probs": torch.log_softmax(logits, -1).cpu(),
                }
    finally:
        hook.remove()
        model = None
        torch.cuda.empty_cache()
    return result


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, reference):
    """Mean KL(Transformers BF16 || decoder engine) along the teacher-forced answer.

    The bundle's decoder runs like the native runtime (prompt in chunks on
    profile 0, one row per step on profile 1, new rows copied behind the cache)
    on the Transformers decoder input rows, so only the language model is compared.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(_read_section(bundle, "decoder.plan"))
    stream = torch.cuda.Stream()
    contexts = []
    for profile in (0, 1):
        context = engine.create_execution_context()
        context.set_optimization_profile_async(profile, stream.cuda_stream)
        contexts.append(context)
    capacity, width, chunk = config["max_cache_length"], config["kv_width"], config["prefill_max_rows"]
    caches = {f"cache_{kind}_{layer}": torch.zeros(capacity, width, dtype=torch.bfloat16, device="cuda")
              for layer in range(config["num_hidden_layers"]) for kind in ("k", "v")}
    position = 0

    def step(rows):
        nonlocal position
        count = rows.shape[0]
        context = contexts[0 if count > 1 else 1]
        keys = torch.arange(capacity, device="cuda")[None]
        queries = torch.arange(position, position + count, device="cuda")[:, None]
        tensors = {"inputs_embeds": rows.to(torch.bfloat16).contiguous(),
                   "position_id": torch.arange(position, position + count, dtype=torch.int32, device="cuda"),
                   "attention_mask": (keys <= queries).to(torch.int32), **caches}
        for name, tensor in tensors.items():
            context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                dtype = torch.float32 if name == "logits" else torch.bfloat16
                outputs[name] = torch.empty(tuple(context.get_tensor_shape(name)), dtype=dtype, device="cuda")
                context.set_tensor_address(name, outputs[name].data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        for name in caches:
            caches[name][position : position + count] = outputs[name.replace("cache_", "present_")]
        position += count
        return torch.log_softmax(outputs["logits"].reshape(-1).float(), -1)

    rows = reference["rows"].cuda()
    prompt = reference["prompt_rows"]
    for start in range(0, prompt, chunk):
        log_probs = [step(rows[start : min(start + chunk, prompt)])]
    for index in range(prompt, prompt + reference["log_probs"].shape[0] - 1):
        log_probs.append(step(rows[index : index + 1]))
    actual = torch.stack(log_probs)
    expected = reference["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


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
                           quantization=manifest.get("quantization"),
                           max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"]))
    return bundle


@covers_variant(precision="bf16")
@covers_variant(precision="bf16", quantization="fp8")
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
    quantized = manifest.get("quantization") not in (None, "none")
    reference = _reference(model_dir, wav, prompt, limit, case, forced=native_ids if quantized else None)
    reference_text, reference_ids = reference["text"], reference["ids"]
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    expected_matches = native_text.strip().casefold() == case["expected_answer"]
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps({"text": reference_text, "token_ids": reference_ids}), encoding="utf-8")
    scope = "independent_reference"
    if quantized:
        thresholds = json.loads((TEST_ROOT / "thresholds" / f"{case_name}.json").read_text())["threshold_overrides"]
        gaps = reference["gaps"]
        largest_gap = max(gaps) if gaps else float("inf")
        kl = _engine_kl(bundle, reference["teacher_forced"])
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        checks = [
            ("answer_matches", "Answer matches the recording", "contract", int(expected_matches), "==", 1),
            ("cli_matches_sdk", "CLI matches C++ Task", "contract", int(cli == native), "==", 1),
            ("largest_gap", "Largest BF16 logit gap of a native token", scope, largest_gap, "<=",
             thresholds["near_tie_logit_tolerance"]),
            ("teacher_forced_kl", "Decoder KL to BF16 on a teacher-forced answer", scope, kl, "<=",
             thresholds["teacher_forced_kl_mean"]),
        ]
    else:
        checks = [
            ("tokens_equal", "Generated tokens match", scope, int(native_ids == reference_ids), "==", 1),
            ("text_equal", "Decoded text matches", scope, int(native_text == reference_text), "==", 1),
            ("answer_matches", "Answer matches the recording", "contract", int(expected_matches), "==", 1),
            ("cli_matches_sdk", "CLI matches C++ Task", "contract", int(cli == native), "==", 1),
        ]
    record_evidence("reference_comparison", {
        "label": "Answer from the original WAV",
        "scope": scope,
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            {"name": name, "label": label, "scope": check_scope, "actual": actual,
             "operator": operator, "expected": expected,
             "passed": actual == expected if operator == "==" else actual <= expected}
            for name, label, check_scope, actual, operator, expected in checks
        ],
    })
    if quantized:
        assert gaps and largest_gap <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
        assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
    else:
        assert native_ids == reference_ids
        assert native_text == reference_text
    assert expected_matches, {"native": native_text, "expected": case["expected_answer"]}
    assert cli == native

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint-to-native-runtime proof for Audio Flamingo 3.

Every case builds the manifest bundle, runs the family's native CLI command (and, for premerge cases, the public C
and C++ SDK consumers) on a synthesized song (``inputs.py``) and checks the generated tokens against the official
Transformers model run in FP32 with TF32 disabled:

* ``token_exact``: the native greedy tokens equal the reference greedy tokens (FP32 bundles).
* ``teacher_forced_near_tie``: the FP32 reference, fed the prompt plus the native tokens, ranks every native token
  within ``near_tie_logit_tolerance`` of its top logit (BF16 bundles). The tolerance (``thresholds/``) is 0.5,
  about three times the largest departure of the official model run in BF16 from its own FP32 argmax: its greedy
  tokens teacher-forced through the FP32 reference depart by at most 0.152 logits over seven song / prompt pairs of
  7 s to 600 s (0.082 on the 12 s case below, 0 on the 40 s case). Tokens decoded for another clip and prompt depart
  by 4.8 to 17.5 logits.
* ``teacher_forced_kl`` (FP8 bundles, ``quantization`` in the manifest): the near-tie check with the case's
  tolerance, and the bundle's audio and decoder plans, fed the prompt and the reference's greedy tokens as the
  runtime feeds them, must keep the mean KL(reference || bundle) of the next-token distributions at most
  ``max_guided_kl``. On B200 and B300 the FP8 bundle measured KL 0.0038 to 0.0043 (12 s case) and 0.0006 to
  0.0022 (40 s case), and its native tokens were at most 0.56 logits below the FP32 argmax; the bounds are 0.025
  and 0.015 and the tolerance 1.5 logits. Builds with activation scales x0.3 and x0.1 fail them.

In every case the native text must equal the official processor's decoding of the native tokens.
"""

from __future__ import annotations

import gc
import json
import math
import os
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence, record_reference_comparison

from families.audioflamingo3.tests.inputs import SAMPLE_RATE, float32_wav, synthetic_song

_TEST_DIR = Path(__file__).resolve().parent
_FAMILY = _TEST_DIR.parent.name
_ORACLES = {"token_exact", "teacher_forced_near_tie", "teacher_forced_kl"}
_AUDIO = {"synthetic_song": synthetic_song}
_SECTIONS = {"audio.plan", "decoder.plan", "mel_filters.bin", "runtime.json", "tokenizer.json"}


def _load_cases() -> dict[str, tuple[dict, dict]]:
    cases: dict[str, tuple[dict, dict]] = {}
    for path in sorted((_TEST_DIR / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == _FAMILY, path
        assert manifest["task"] == "audio_text_to_text", path
        assert manifest["precision"] in {"bf16", "fp32"}, path
        assert manifest.get("quantization", "none") in {"none", "fp8"}, path
        assert isinstance(manifest["hf_id"], str) and isinstance(manifest["hf_revision"], str), path
        assert isinstance(manifest["bundle"], str), path
        assert isinstance(manifest["max_sequence_length"], int), path
        assert manifest["tensor_parallel_size"] == 1, path
        for case in manifest["testcases"]:
            name = case["name"]
            assert name not in cases, name
            assert case["oracle"] in _ORACLES, name
            assert case["audio"] in _AUDIO, name
            assert isinstance(case["audio_seconds"], (int, float)) and case["audio_seconds"] > 0, name
            assert isinstance(case["prompt"], str) and case["prompt"], name
            assert isinstance(case["max_new_tokens"], int) and case["max_new_tokens"] > 0, name
            cases[name] = (manifest, case)
    assert cases, f"{_FAMILY} has no E2E cases"
    return cases


_CASES = _load_cases()
_BUNDLES: dict[str, Path] = {}
_REFERENCE: dict[str, object] = {}


def _csv_values(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    selected = _csv_values(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        selected |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return selected, _csv_values(config.getoption("--e2e-testcase", default=[]) or [])


def _require_selected(case_name: str, request) -> None:
    models, testcases = _selection(request.config)
    if not (models or testcases) and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    owned = {name for name, (manifest, _) in _CASES.items() if {_FAMILY, name, manifest["name"]} & models}
    if models and case_name not in owned:
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        if models:
            assert owned & testcases, f"--e2e-testcase {sorted(testcases)} matches none of {sorted(owned)}"
        else:
            collected = {item.callspec.params.get("case_name") for item in request.session.items
                         if hasattr(item, "callspec")}
            assert collected & testcases, f"--e2e-testcase {sorted(testcases)} matches no collected testcase"
        pytest.skip(f"{case_name} was not selected")


def _environment():
    binary = Path(os.environ.get("TRTMC_BINARY", ""))
    runtime_root = Path(os.environ.get("TRTMC_RUNTIME_ROOT", ""))
    assert binary.is_file() and os.access(binary, os.X_OK), "selected E2E requires TRTMC_BINARY"
    assert runtime_root.is_dir(), "selected E2E requires TRTMC_RUNTIME_ROOT"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file(), runtime_root
    assert (runtime_root / f"libtrtmc_model_{_FAMILY}.so").is_file(), runtime_root
    assert (runtime_root / f"libtrtmc_cli_{_FAMILY}.so").is_file(), runtime_root
    import torch

    assert torch.cuda.is_available(), "selected E2E requires CUDA"
    return binary, runtime_root, torch


def _checkpoint(manifest: dict) -> Path:
    """The pinned snapshot from the Hugging Face cache that ``HF_HUB_CACHE`` / ``HF_HOME`` select; a run with
    ``HF_HUB_OFFLINE=1`` uses only a pre-populated cache."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    match = {"repo_id": manifest["hf_id"], "revision": manifest["hf_revision"]}
    try:
        path = Path(snapshot_download(**match, local_files_only=True))
    except LocalEntryNotFoundError:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise
        path = Path(snapshot_download(**match))
    assert (path / "config.json").is_file(), path
    return path


def _bundle(manifest: dict, model_dir: Path, request) -> Path:
    """Build each manifest bundle once per session; its cases share it."""
    name = manifest["name"]
    if name not in _BUNDLES:
        root = request.getfixturevalue("tmp_path_factory").mktemp(name)
        bundle = root / manifest["bundle"]
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=_FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
        gc.collect()  # release the builder's device memory before the native runs
        assert bundle.is_file() and bundle.stat().st_size > 0, bundle
        _BUNDLES[name] = bundle
    return _BUNDLES[name]


def _inspect(binary: Path, bundle: Path) -> None:
    inspected = subprocess.run([str(binary), "inspect", str(bundle)], check=False, capture_output=True, text=True,
                               timeout=120)
    assert inspected.returncode == 0, inspected.stderr
    record_evidence("commands", {"argv": inspected.args})
    payload = json.loads(inspected.stdout)
    assert payload["family"] == _FAMILY
    assert payload["task"] == "audio_text_to_text"
    assert _SECTIONS <= set(payload["sections"])


def _thresholds(case_name: str) -> dict[str, float]:
    path = _TEST_DIR / "thresholds" / f"{case_name}.json"
    if not path.is_file():
        return {}
    thresholds = json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]
    assert isinstance(thresholds, dict) and thresholds, path
    return thresholds


def _audio(case: dict):
    samples = _AUDIO[case["audio"]](float(case["audio_seconds"]))
    record_evidence("inputs", {"audio": case["audio"], "audio_seconds": case["audio_seconds"],
                               "samples": int(samples.size), "sample_rate": SAMPLE_RATE})
    return samples


def _run_native(binary: Path, runtime_root: Path, bundle: Path, case: dict, wav: Path, tmp_path: Path) -> dict:
    command = [
        str(binary), _FAMILY, "run", str(bundle), "--runtime-root", str(runtime_root),
        "--audio", str(wav), "--prompt", case["prompt"], "--max-new-tokens", str(case["max_new_tokens"]),
    ]
    record_evidence("commands", {"argv": command})
    completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=1800)
    (tmp_path / "native.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (tmp_path / "native.stderr.log").write_text(completed.stderr, encoding="utf-8")
    record_evidence("native_command", {"stdout": completed.stdout, "stderr": completed.stderr})
    assert completed.returncode == 0, completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 1, "the native CLI must print one result"
    return json.loads(lines[0])


def _run_sdk_consumers(runtime_root: Path, bundle: Path, case: dict, raw: Path) -> list[dict]:
    """Run the public C and C++ SDK consumers on the same request."""
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", ""))
    assert native_build.is_dir(), "premerge E2E requires TRTMC_NATIVE_BUILD_DIR for the SDK consumers"
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), environment.get("LD_LIBRARY_PATH", "")) if value)
    outputs = []
    for language in ("c", "cpp"):
        consumer = native_build / f"test_{_FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [str(consumer), str(bundle), str(runtime_root), str(case["max_new_tokens"]), case["prompt"], str(raw)],
            check=False, capture_output=True, text=True, env=environment, timeout=1800)
        assert completed.returncode == 0, completed.stderr
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(lines) == 1, f"SDK {language} consumer must print one result"
        result = json.loads(lines[0])
        record_evidence(f"sdk_{language}", result)
        assert result["task"] == "audio_text_to_text"
        outputs.append(result)
    return outputs


@contextmanager
def _no_tf32(torch):
    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(precision)


def _reference_model(model_dir: Path, torch):
    """The official model in FP32 with TF32 disabled, loaded once per session."""
    key = str(model_dir)
    if key not in _REFERENCE:
        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = AudioFlamingo3ForConditionalGeneration.from_pretrained(model_dir, local_files_only=True,
                                                                       dtype=torch.float32)
        _REFERENCE.clear()
        gc.collect()
        _REFERENCE[key] = (processor, model.to("cuda").eval())
    return _REFERENCE[key]


def _reference_inputs(processor, case: dict, samples):
    conversation = [{"role": "user", "content": [{"type": "text", "text": case["prompt"]},
                                                 {"type": "audio", "audio": samples}]}]
    inputs = processor.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True,
                                           return_dict=True)
    record_evidence("reference_input_shape", {"prompt_tokens": int(inputs["input_ids"].shape[1]),
                                             "audio_windows": int(inputs["input_features"].shape[0])})
    return inputs


def _reference_greedy(model, inputs, case: dict, torch) -> list[int]:
    with torch.inference_mode():
        generated = model.generate(**inputs.to("cuda"), max_new_tokens=int(case["max_new_tokens"]),
                                   do_sample=False)
    return generated[0, inputs["input_ids"].shape[1]:].tolist()


def _teacher_forced_gaps(model, inputs, native_ids: list[int], torch) -> list[float]:
    """FP32 top logit minus the logit of each native token, given the native prefix."""
    prompt = inputs["input_ids"].to("cuda")
    continuation = torch.tensor([native_ids], dtype=prompt.dtype, device="cuda")
    ids = torch.cat([prompt, continuation], dim=1)
    feed = {key: value.to("cuda") for key, value in inputs.items() if key not in {"input_ids", "attention_mask"}}
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), **feed).logits[0].float()
    rows = logits[prompt.shape[1] - 1: ids.shape[1] - 1]
    chosen = rows.gather(1, continuation[0][:, None])[:, 0]
    return (rows.max(dim=1).values - chosen).tolist()


def _reference_log_probs(model, inputs, reference_ids: list[int], torch):
    """FP32 log-probabilities of the next token at the prompt's last row and after each reference token."""
    prompt = inputs["input_ids"].to("cuda")
    ids = torch.cat([prompt, torch.tensor([reference_ids], dtype=prompt.dtype, device="cuda")], dim=1)
    feed = {key: value.to("cuda") for key, value in inputs.items() if key not in {"input_ids", "attention_mask"}}
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), **feed).logits[0].float()
    return torch.log_softmax(logits[prompt.shape[1] - 1: ids.shape[1] - 1], dim=-1)


def _bundle_sections(bundle: Path, names) -> dict[str, bytes]:
    """Raw bytes of named bundle sections (magic, u64 header size, JSON section table)."""
    from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC

    with bundle.open("rb") as handle:
        assert handle.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        (size,) = struct.unpack("<Q", handle.read(8))
        table = json.loads(handle.read(size))["sections"]
        start = len(BUNDLE_MAGIC) + 8 + size
        sections = {}
        for name in names:
            handle.seek(start + table[name]["offset"])
            sections[name] = handle.read(table[name]["length"])
    return sections


def _guided_log_probs(bundle: Path, inputs, reference_ids: list[int], torch):
    """The bundle's plans fed the prompt, then the reference tokens one at a time, as the runtime feeds them: one
    audio-engine run per 30 s window (its valid rows), prefill chunks, then one-row decoder calls. Returns the
    log-probabilities of the next token after the prompt and after each reference token."""
    import tensorrt as trt

    sections = _bundle_sections(bundle, ("audio.plan", "decoder.plan", "runtime.json"))
    rt = json.loads(sections["runtime.json"])
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    audio_engine = runtime.deserialize_cuda_engine(sections["audio.plan"])
    decoder_engine = runtime.deserialize_cuda_engine(sections["decoder.plan"])
    del sections
    stream = torch.cuda.current_stream()
    hidden, kv, layers = rt["hidden_size"], rt["kv_dim"], rt["num_layers"]
    dtype = torch.bfloat16 if rt["precision"] == "bf16" else torch.float32
    audio_context = audio_engine.create_execution_context()
    contexts = []
    for profile in range(2):
        context = decoder_engine.create_execution_context()
        context.set_optimization_profile_async(profile, stream.cuda_stream)
        contexts.append(context)
    rows_per_window = rt["audio_rows_per_window"]
    embeds = torch.empty((1, rows_per_window, hidden), dtype=dtype, device="cuda")
    windows = []
    for window in range(inputs["input_features"].shape[0]):
        frames = int(inputs["input_features_mask"][window].sum())
        features = inputs["input_features"][window: window + 1].float().contiguous().cuda()
        frame_count = torch.tensor([frames], dtype=torch.int32, device="cuda")
        for name, tensor in (("input_features", features), ("frame_count", frame_count), ("audio_embeds", embeds)):
            assert audio_context.set_tensor_address(name, tensor.data_ptr())
        assert audio_context.execute_async_v3(stream.cuda_stream)
        valid = ((frames - 1) // 2 + 1 - 2) // 2 + 1  # the processor's audio tokens of the window
        windows.append(embeds[0, :valid].clone())
    prompt = inputs["input_ids"][0].to(torch.int32).cuda()
    use_audio = (prompt == rt["audio_token_id"]).to(torch.int32)
    audio_rows = torch.zeros((prompt.shape[0], hidden), dtype=dtype, device="cuda")
    audio_rows[use_audio.bool()] = torch.cat(windows)
    capacity = rt["max_cache_length"]
    caches = [torch.zeros((capacity, kv), dtype=dtype, device="cuda") for _ in range(2 * layers)]
    logits = torch.empty((1, rt["vocab_size"]), dtype=torch.float32, device="cuda")

    def call(profile, ids, use, rows, cached):
        context = contexts[profile]
        count = ids.shape[0]
        for name, tensor in (("input_ids", ids), ("use_audio", use), ("audio_embeds", rows)):
            assert context.set_input_shape(name, tuple(tensor.shape))
            assert context.set_tensor_address(name, tensor.data_ptr())
        for layer in range(layers):
            for kind, cache in (("k", caches[2 * layer]), ("v", caches[2 * layer + 1])):
                assert context.set_input_shape(f"cache_{kind}_{layer}", (1 + cached, kv))
                assert context.set_tensor_address(f"cache_{kind}_{layer}", cache.data_ptr())
                assert context.set_tensor_address(f"present_{kind}_{layer}", cache[1 + cached].data_ptr())
        assert context.set_tensor_address("logits", logits.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        return cached + count

    cached = 0
    while cached < prompt.shape[0]:
        end = min(prompt.shape[0], cached + rt["prefill_chunk"])
        cached = call(0, prompt[cached:end].contiguous(), use_audio[cached:end].contiguous(),
                      audio_rows[cached:end].contiguous(), cached)
    assert cached + len(reference_ids) <= capacity
    steps = [logits.clone()]
    no_audio = torch.zeros((1,), dtype=torch.int32, device="cuda")
    zero_row = torch.zeros((1, hidden), dtype=dtype, device="cuda")
    for token in reference_ids[:-1]:
        cached = call(1, torch.tensor([token], dtype=torch.int32, device="cuda"), no_audio, zero_row, cached)
        steps.append(logits.clone())
    torch.cuda.synchronize()
    return torch.log_softmax(torch.cat(steps), dim=-1)


def _record_diagnostics(native_ids: list[int], reference_ids: list[int]) -> None:
    common = min(len(native_ids), len(reference_ids))
    prefix = next((i for i in range(common) if native_ids[i] != reference_ids[i]), common)
    record_evidence("diagnostics", {
        "matching_prefix_tokens": prefix,
        "native_token_count": len(native_ids),
        "reference_token_count": len(reference_ids),
    })


def _reference_check(name: str, label: str, actual, operator: str, expected, passed: bool) -> dict:
    return {
        "name": name, "label": label, "scope": "independent_reference",
        "actual": actual, "operator": operator, "expected": expected, "passed": passed,
    }


@pytest.mark.gpu
@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    manifest, case = _CASES[case_name]
    _require_selected(case_name, request)
    binary, runtime_root, torch = _environment()
    model_dir = _checkpoint(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"],
                                   "hf_revision": manifest["hf_revision"]})
    samples = _audio(case)
    wav = tmp_path / "input.wav"
    wav.write_bytes(float32_wav(samples))
    record_evidence("inputs", {"audio": wav, "prompt": case["prompt"], "manifest": manifest, "case": case})
    raw = tmp_path / "input.f32"
    raw.write_bytes(samples.astype("<f4").tobytes())
    with evidence_stage("build"):
        bundle = _bundle(manifest, model_dir, request)
    with evidence_stage("compare"):
        _inspect(binary, bundle)
    with evidence_stage("native"):
        payload = _run_native(binary, runtime_root, bundle, case, wav, tmp_path)
    native_ids = payload["token_ids"]
    native_text = payload["text"]
    native = {"text": native_text, "token_ids": native_ids}
    record_evidence("native", native)
    assert isinstance(native_ids, list) and native_ids and all(isinstance(i, int) for i in native_ids)
    assert len(native_ids) <= case["max_new_tokens"]
    assert str(payload["text"]).strip(), "the native run produced no text"
    if case.get("premerge"):
        with evidence_stage("native"):
            for result in _run_sdk_consumers(runtime_root, bundle, case, raw):
                assert result["token_ids"] == native_ids
                assert result["text"] == payload["text"]

    with evidence_stage("reference"), _no_tf32(torch):
        processor, model = _reference_model(model_dir, torch)
        inputs = _reference_inputs(processor, case, samples)
        reference_ids = _reference_greedy(model, inputs, case, torch)
        reference_text = processor.batch_decode([reference_ids], skip_special_tokens=True)[0]
        decoded_native_text = processor.batch_decode([native_ids], skip_special_tokens=True)[0]
    reference = {"text": reference_text, "token_ids": reference_ids}
    record_evidence("reference", reference)
    _record_diagnostics(native_ids, reference_ids)

    with evidence_stage("compare"):
        assert payload["text"] == decoded_native_text, "the native text is not the official decoding of its tokens"
        eos = json.loads((model_dir / "generation_config.json").read_text(encoding="utf-8"))["eos_token_id"]
        eos = set(eos if isinstance(eos, list) else [eos])
        assert not eos.intersection(native_ids[:-1]), "the native run continued after an EOS token"
        assert native_ids[-1] in eos or len(native_ids) == case["max_new_tokens"]
        checks = [_reference_check(
            "official_decode", "Official decoding of native tokens", native_text, "==", decoded_native_text,
            native_text == decoded_native_text,
        )]
        if case["oracle"] == "token_exact":
            assert native_ids == reference_ids
            assert native_text == reference_text
            checks.extend([
                _reference_check("token_match", "Greedy tokens match", int(native_ids == reference_ids), "==", 1,
                                 native_ids == reference_ids),
                _reference_check("text_match", "Greedy text matches", native_text, "==", reference_text,
                                 native_text == reference_text),
            ])
        else:
            thresholds = _thresholds(case_name)
            tolerance = float(thresholds["near_tie_logit_tolerance"])
            record_evidence("thresholds", {"near_tie_logit_tolerance": tolerance})
            with _no_tf32(torch):
                gaps = _teacher_forced_gaps(model, inputs, native_ids, torch)
            assert all(math.isfinite(gap) for gap in gaps), "the FP32 reference produced non-finite logits"
            max_gap = max(gaps)
            record_evidence("diagnostics", {"max_teacher_forced_gap": max_gap,
                                            "near_tie_positions": sum(gap > 0 for gap in gaps)})
            assert max_gap <= tolerance, f"a native token is {max_gap:.4f} logits below the FP32 argmax"
            reference["teacher_forced_logit_gaps"] = gaps
            checks.append(_reference_check("max_logit_gap", "Maximum teacher-forced FP32 logit gap",
                                           max_gap, "<=", tolerance, max_gap <= tolerance))
            if case["oracle"] == "teacher_forced_kl":
                bound = float(thresholds["max_guided_kl"])
                with _no_tf32(torch):
                    reference_log_probs = _reference_log_probs(model, inputs, reference_ids, torch)
                bundle_log_probs = _guided_log_probs(bundle, inputs, reference_ids, torch)
                assert torch.isfinite(bundle_log_probs).all(), "the bundle produced non-finite logits"
                kl = float((reference_log_probs.exp() * (reference_log_probs - bundle_log_probs)).sum(-1).mean())
                agreement = float((bundle_log_probs.argmax(-1) == reference_log_probs.argmax(-1)).float().mean())
                record_evidence("thresholds", {"max_guided_kl": bound})
                record_evidence("diagnostics", {"guided_kl": kl, "guided_top1_agreement": agreement})
                reference["guided_kl"] = kl
                checks.append(_reference_check("guided_kl", "Teacher-forced KL(reference || bundle)", kl, "<=",
                                               bound, kl <= bound))
                assert kl <= bound, f"teacher-forced KL {kl:.4f} exceeds {bound}"
        record_reference_comparison("Answer from the original WAV", native, reference, checks)

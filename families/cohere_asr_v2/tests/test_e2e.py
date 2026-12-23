# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native Cohere ASR v2 speech_transcription pipeline against Transformers."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import wave
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "cohere_asr_v2"
ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}
# The default (unquantized) manifest; every manifest pins the same checkpoint revision.
MANIFEST = MANIFESTS["cohere-transcribe-2.0"]
CASES = {case["name"]: case for manifest in MANIFESTS.values() for case in manifest["testcases"]}
CASE_MANIFEST = {
    case["name"]: manifest for manifest in MANIFESTS.values() for case in manifest["testcases"]
}


def _filters(config, option: str) -> set[str]:
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in value.split(",")
        if item.strip()
    }


def _select(request, case_name: str) -> None:
    models = _filters(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line
            for line in map(str.strip, Path(models_file).read_text(encoding="utf-8").splitlines())
            if line and not line.startswith("#")
        )
    testcases = _filters(request.config, "--e2e-testcase")
    if not models and not testcases:
        pytest.skip("select an E2E model or testcase explicitly")
    model_cases = set(CASES)
    if models and FAMILY not in models:
        model_cases = {
            name for name in CASES if name in models or CASE_MANIFEST[name]["name"] in models
        }
        if not model_cases:
            pytest.skip("another family was selected")
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if hasattr(item, "callspec")
        and fnmatchcase(getattr(item, "originalname", item.name), "test_*e2e")
    }
    if testcases and not testcases.intersection(model_cases):
        if models:
            pytest.fail(f"{FAMILY} does not own any selected testcase: {sorted(testcases)}")
        if not testcases.intersection(collected):
            pytest.fail(f"selected testcases were not collected: {sorted(testcases)}")
        pytest.skip("another family's testcase was selected")
    target_cases = model_cases.intersection(testcases) if testcases else model_cases
    if collected and not target_cases.intersection(collected):
        pytest.fail(
            f"selected {FAMILY} cases were deselected during collection: {sorted(target_cases)}"
        )
    if case_name not in target_cases:
        pytest.skip("another testcase was selected")


def _checkpoint() -> Path:
    from huggingface_hub import hf_hub_download

    needed = (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "processor_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "tokenizer_config.json",
        "tokenizer.json",
        "alignment_tokenizer/tokenizer.json",
        "alignment_tokenizer/tokenizer_config.json",
    )
    files = [
        Path(
            hf_hub_download(
                repo_id=MANIFEST["hf_id"],
                filename=name,
                revision=MANIFEST["hf_revision"],
                local_files_only=True,
            )
        )
        for name in needed
    ]
    return files[0].parent


def _read_wav_pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as infile:
        assert infile.getnchannels() == 1
        assert infile.getsampwidth() == 2
        assert infile.getframerate() == 16000
        pcm = np.frombuffer(infile.readframes(infile.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def _run_json(command: list[str | Path]) -> dict:
    result = subprocess.run(
        [str(part) for part in command],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 1, result.stdout
    return json.loads(lines[0])


def _word_error_rate(hypothesis: str, reference: str) -> float:
    hyp = re.findall(r"\w+", hypothesis.lower())
    ref = re.findall(r"\w+", reference.lower())
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for r_idx, r_word in enumerate(ref, start=1):
        curr = [r_idx]
        for h_idx, h_word in enumerate(hyp, start=1):
            cost = 0 if r_word == h_word else 1
            curr.append(min(curr[-1] + 1, prev[h_idx] + 1, prev[h_idx - 1] + cost))
        prev = curr
    return prev[-1] / len(ref)


def _reference(
    checkpoint: Path,
    waveform: np.ndarray,
    *,
    source_language: str | None,
    transcript_mode: str,
    max_output_tokens: int,
) -> dict:
    import torch
    from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

    processor = CohereAsrV2Processor.from_pretrained(checkpoint, local_files_only=True)
    model = (
        CohereAsrV2ForConditionalGeneration.from_pretrained(
            checkpoint,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    inputs = processor.apply_transcription_request(
        audio=waveform,
        language=source_language,
        transcript_mode=transcript_mode,
        sampling_rate=16000,
    )
    prompt_len = int(inputs["decoder_input_ids"].shape[1])
    inputs_cuda = {
        k: (
            v.to(device="cuda", dtype=torch.bfloat16)
            if hasattr(v, "is_floating_point") and v.is_floating_point()
            else (v.to("cuda") if hasattr(v, "to") else v)
        )
        for k, v in inputs.items()
        if k != "audio_chunk_index"
    }
    with torch.inference_mode():
        generated = model.generate(
            **inputs_cuda,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_output_tokens,
        )
    eos_id = int(model.config.eos_token_id)
    new_ids: list[int] = []
    for row in generated.tolist():
        chunk_ids = row[prompt_len:]
        for tok in chunk_ids:
            if tok == eos_id:
                break
            new_ids.append(tok)
    text = processor.decode(
        generated, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
    )[0]
    del model, generated, inputs_cuda
    torch.cuda.empty_cache()
    return {"text": text, "token_ids": new_ids}


def _bundle_sections(bundle: Path) -> dict[str, bytes]:
    data = Path(bundle).read_bytes()
    (header_length,) = struct.unpack("<Q", data[8:16])
    header = json.loads(data[16 : 16 + header_length])
    base = 16 + header_length
    return {
        name: data[base + item["offset"] : base + item["offset"] + item["length"]]
        for name, item in header["sections"].items()
    }


def teacher_forced_kl(
    bundle: Path,
    checkpoint: Path,
    waveform: np.ndarray,
    reference_ids: list[int],
    *,
    source_language: str | None,
    transcript_mode: str,
) -> tuple[float, float]:
    """Mean KL(Transformers || engine) of the next-token distributions along ``reference_ids``.

    The bundle's encoder runs from Python on the Transformers features of one chunk; the decoder
    runs the 6-token prompt and then one reference token per step, with its new K/V rows written
    into the time-major cache as the runtime does. Transformers (bf16, the E2E reference) scores
    the same tokens in one teacher-forced pass. Returns the mean KL and the share of steps with
    the same top token.
    """
    import tensorrt as trt
    import torch
    from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

    processor = CohereAsrV2Processor.from_pretrained(checkpoint, local_files_only=True)
    model = (
        CohereAsrV2ForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda")
    )
    inputs = processor.apply_transcription_request(
        audio=waveform,
        language=source_language,
        transcript_mode=transcript_mode,
        sampling_rate=16000,
    )
    features = inputs["input_features"].float()
    assert features.shape[0] == 1, "teacher-forced KL covers single-chunk audio"
    prompt = inputs["decoder_input_ids"][0].tolist()
    tokens = prompt + list(reference_ids[:-1])
    with torch.inference_mode():
        expected = (
            model(
                input_features=features.to("cuda", torch.bfloat16),
                attention_mask=inputs["attention_mask"].to("cuda")
                if "attention_mask" in inputs
                else None,
                decoder_input_ids=torch.tensor([tokens], device="cuda"),
            )
            .logits[0, len(prompt) - 1 :]
            .float()
        )
    del model
    torch.cuda.empty_cache()

    if features.shape[1] != 128 or features.shape[2] == 128:
        mel = features
    else:
        mel = features.transpose(1, 2)
    mel = mel.contiguous().cuda()
    valid = int(inputs["attention_mask"].sum()) if "attention_mask" in inputs else mel.shape[1]
    sections = _bundle_sections(bundle)
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    encoder = runtime.deserialize_cuda_engine(sections["encoder.plan"])
    decoder = runtime.deserialize_cuda_engine(sections["decoder.plan"])
    torch_type = {trt.bfloat16: torch.bfloat16, trt.float32: torch.float32, trt.int32: torch.int32}
    stream = torch.cuda.current_stream()

    def bind(engine, context, given: dict) -> dict:
        for name, tensor in given.items():
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                context.set_input_shape(name, tuple(tensor.shape))
        buffers = dict(given)
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if name not in buffers:
                buffers[name] = torch.empty(
                    tuple(context.get_tensor_shape(name)),
                    dtype=torch_type[engine.get_tensor_dtype(name)],
                    device="cuda",
                )
            context.set_tensor_address(name, buffers[name].data_ptr())
        return buffers

    enc_context = encoder.create_execution_context()
    enc = bind(
        encoder,
        enc_context,
        {"input_features": mel, "mel_length": torch.tensor([valid], dtype=torch.int32).cuda()},
    )
    enc_context.execute_async_v3(stream.cuda_stream)
    cache_shape = tuple(decoder.get_tensor_shape("cache_k"))
    cache_dtype = torch_type[decoder.get_tensor_dtype("cache_k")]
    cache_k = torch.zeros(cache_shape, dtype=cache_dtype, device="cuda")
    cache_v = torch.zeros(cache_shape, dtype=cache_dtype, device="cuda")
    dec_context = decoder.create_execution_context()
    actual = []
    steps = [(0, prompt)] + [(len(prompt) + i, [tok]) for i, tok in enumerate(reference_ids[:-1])]
    for past, ids in steps:
        out = bind(
            decoder,
            dec_context,
            {
                "input_ids": torch.tensor([ids], dtype=torch.int32).cuda(),
                "position_ids": torch.arange(past, past + len(ids), dtype=torch.int32)
                .reshape(1, -1)
                .cuda(),
                "cross_k": enc["cross_k"],
                "cross_v": enc["cross_v"],
                "enc_length": enc["enc_length"],
                "cache_k": cache_k,
                "cache_v": cache_v,
                "past_length": torch.tensor([past], dtype=torch.int32).cuda(),
            },
        )
        dec_context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        actual.append(out["logits"].reshape(-1).float().cpu())
        cache_k[past : past + len(ids)] = out["new_k"]
        cache_v[past : past + len(ids)] = out["new_v"]
    actual_logits = torch.stack(actual)
    assert torch.isfinite(actual_logits).all(), "engine logits are not finite"
    reference_log = torch.log_softmax(expected.cpu(), -1)
    kl = (reference_log.exp() * (reference_log - torch.log_softmax(actual_logits, -1))).sum(-1)
    agreement = (expected.cpu().argmax(-1) == actual_logits.argmax(-1)).float().mean()
    return float(kl.mean()), float(agreement)


def _record_comparison(
    tmp_path: Path,
    native: dict,
    reference: dict,
    *,
    wer: float,
    max_wer: float,
    require_exact_token_ids: bool,
    require_exact_transcript: bool,
    sdk_outputs: dict[str, dict],
    label: str,
) -> None:
    scope = "independent_reference"
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    ref_ids_match = native["token_ids"] == reference["token_ids"]
    checks = [
        {
            "name": "word_error_rate",
            "label": "Word error rate against Transformers reference",
            "scope": scope,
            "actual": round(wer, 6),
            "operator": "<=",
            "expected": max_wer,
            "passed": wer <= max_wer,
        },
    ]
    if require_exact_transcript:
        checks.append(
            {
                "name": "exact_transcript",
                "label": "Exact transcript equality",
                "scope": scope,
                "actual": int(native["text"] == reference["text"]),
                "operator": "==",
                "expected": 1,
                "passed": native["text"] == reference["text"],
            }
        )
    if require_exact_token_ids:
        checks.append(
            {
                "name": "exact_token_ids",
                "label": "Exact generated token IDs against Transformers reference",
                "scope": scope,
                "actual": int(ref_ids_match),
                "operator": "==",
                "expected": 1,
                "passed": ref_ids_match,
            }
        )
    for language in ("c", "cpp"):
        sdk = sdk_outputs[language]
        text_ok = sdk["text"] == native["text"]
        ids_ok = sdk["token_ids"] == native["token_ids"]
        checks.append(
            {
                "name": f"sdk_{language}_text_match",
                "label": f"{language.upper()} SDK transcript matches CLI",
                "scope": "contract",
                "actual": int(text_ok),
                "operator": "==",
                "expected": 1,
                "passed": text_ok,
            }
        )
        checks.append(
            {
                "name": f"sdk_{language}_token_ids_match",
                "label": f"{language.upper()} SDK token IDs match CLI",
                "scope": "contract",
                "actual": int(ids_ok),
                "operator": "==",
                "expected": 1,
                "passed": ids_ok,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": scope,
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )


_BUNDLE_CACHE: dict[tuple[Path, str], Path] = {}


def _get_or_build_bundle(
    checkpoint: Path, manifest: dict, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    key = (checkpoint, manifest["name"])
    cached = _BUNDLE_CACHE.get(key)
    if cached is not None and cached.is_file():
        return cached
    bundle = tmp_path_factory.mktemp("cohere_asr_v2_bundle") / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    _BUNDLE_CACHE[key] = bundle
    return bundle


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@pytest.mark.parametrize("case_name", list(CASES))
def test_e2e(
    request, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, case_name: str
) -> None:
    _select(request, case_name)
    checkpoint = _checkpoint()
    case = CASES[case_name]
    audio_path = ROOT / case["test_input_audio"]
    source_language = case.get("source_language")
    transcript_mode = case.get("transcript_mode", "verbatim")
    max_output_tokens = int(case.get("max_output_tokens", 506))
    max_wer = float(case.get("max_word_error_rate", 0.0))
    repeat_audio = int(case.get("repeat_audio", 1))
    silence_gap_s = float(case.get("silence_gap_seconds", 0.0))
    require_exact_token_ids = bool(case.get("require_exact_token_ids", False))
    require_exact_transcript = bool(case.get("require_exact_transcript", True))

    base_waveform = _read_wav_pcm(audio_path)
    if repeat_audio > 1:
        gap = np.zeros(int(round(silence_gap_s * 16000)), dtype=np.float32)
        parts: list[np.ndarray] = []
        for idx in range(repeat_audio):
            if idx > 0 and gap.size > 0:
                parts.append(gap)
            parts.append(base_waveform)
        waveform = np.concatenate(parts)
        audio_path = tmp_path / f"{case_name}.wav"
        pcm_i16 = np.clip(np.rint(waveform * 32768.0), -32768, 32767).astype("<i2")
        with wave.open(str(audio_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(pcm_i16.tobytes())
    else:
        waveform = base_waveform
    pcm_path = tmp_path / "input.pcm"
    waveform.tofile(pcm_path)

    reference = _reference(
        checkpoint,
        waveform,
        source_language=source_language,
        transcript_mode=transcript_mode,
        max_output_tokens=max_output_tokens,
    )
    assert reference["text"], "reference produced empty transcript"

    bundle = _get_or_build_bundle(checkpoint, CASE_MANIFEST[case_name], tmp_path_factory)

    binary = Path(os.environ["TRTMC_BINARY"]).resolve(strict=True)
    root = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve(strict=True)
    cli_cmd: list[str | Path] = [
        binary,
        "transcribe",
        bundle,
        "--runtime-root",
        root,
        "--input",
        audio_path,
        "--max-output-tokens",
        str(max_output_tokens),
        "--set",
        f"transcript_mode={transcript_mode}",
    ]
    if source_language is not None:
        cli_cmd.extend(["--source-language", source_language])
    native = _run_json(cli_cmd)

    native_text, native_ids = native["text"], native["token_ids"]
    reference_text, reference_ids = reference["text"], reference["token_ids"]
    wer = _word_error_rate(native_text, reference_text)

    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve(strict=True)
    sdk_outputs: dict[str, dict] = {}
    for language in ("c", "cpp"):
        consumer = (build_dir / f"test_{FAMILY}_sdk_{language}").resolve(strict=True)
        sdk_cmd: list[str | Path] = [
            consumer,
            bundle,
            root,
            pcm_path,
            str(max_output_tokens),
            transcript_mode,
        ]
        if source_language is not None:
            sdk_cmd.append(source_language)
        sdk_outputs[language] = _run_json(sdk_cmd)

    record_evidence(
        "inputs",
        {
            "audio": audio_path,
            "source_language": source_language or "auto",
            "transcript_mode": transcript_mode,
        },
    )
    record_evidence(
        "native",
        {
            "text": native_text,
            "token_ids": native_ids,
            "sdk_c": sdk_outputs["c"],
            "sdk_cpp": sdk_outputs["cpp"],
        },
    )
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    _record_comparison(
        tmp_path,
        {"text": native_text, "token_ids": native_ids, "sdk": sdk_outputs},
        {"text": reference_text, "token_ids": reference_ids},
        wer=wer,
        max_wer=max_wer,
        require_exact_token_ids=require_exact_token_ids,
        require_exact_transcript=require_exact_transcript,
        sdk_outputs=sdk_outputs,
        label=f"Cohere Transcribe 2.0 ({source_language or 'auto'}, {transcript_mode})",
    )

    assert wer <= max_wer, (
        f"WER {wer:.4f} > {max_wer}: native={native_text!r} vs ref={reference_text!r}"
    )
    if require_exact_transcript:
        assert native_text == reference_text
    if require_exact_token_ids:
        assert native_ids == reference_ids, (
            f"token IDs disagreed with reference: native={native_ids!r} vs ref={reference_ids!r}"
        )
    for language in ("c", "cpp"):
        assert sdk_outputs[language]["text"] == native_text
        assert sdk_outputs[language]["token_ids"] == native_ids
    if "max_teacher_forced_kl" in case:
        kl, agreement = teacher_forced_kl(
            bundle,
            checkpoint,
            waveform,
            reference_ids,
            source_language=source_language,
            transcript_mode=transcript_mode,
        )
        record_evidence("teacher_forced", {"kl": kl, "top_token_agreement": agreement})
        assert kl <= float(case["max_teacher_forced_kl"]), (
            f"teacher-forced KL {kl:.4g} > {case['max_teacher_forced_kl']}"
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native complete-recording task against Transformers and LibriSpeech.

The BF16 bundle must reproduce the BF16 Transformers transcript exactly. The FP8
bundle (``quantization`` in the manifest) must give the same words as the corpus
transcript and the Transformers model, and its decoder, teacher-forced along the
Transformers transcript on the same audio, must stay within the
``teacher_forced_kl_mean`` of ``thresholds/<case>.json``.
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
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _select(config, manifest, case):
    def values(option):
        return {name.strip() for group in config.getoption(option, default=[]) or ()
                for name in group.split(",") if name.strip()}

    models = values("--e2e-model")
    selected = values("--e2e-testcase")
    if model_file := config.getoption("--e2e-models-file", default=None):
        models.update(line.strip() for line in Path(model_file).read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    if models and not models.intersection((manifest["family"], manifest["name"], manifest["hf_id"], case)):
        pytest.skip("Voxtral Realtime is outside the requested model selection")
    if selected and case not in selected:
        pytest.skip("Voxtral Realtime is outside the requested case selection")
    if not models and not selected and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select Voxtral Realtime explicitly")


def _words(text):
    return re.findall(r"[\w']+", text.casefold())


def _read_audio(wav):
    with wave.open(str(wav), "rb") as stream:
        assert (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) == (1, 16000, 2)
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768


def _reference(checkpoint, wav, teacher_forced=False):
    import torch
    from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

    audio = _read_audio(wav)
    settings = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(checkpoint, **settings)
    model, loading = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True, **settings,
    )
    assert not any(loading.values()), loading
    model.eval()
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
    prompt = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False)
        ids = output[0, prompt:].tolist()
        result = {"text": processor.decode(ids, skip_special_tokens=True), "token_ids": ids,
                  "duration_seconds": audio.size / 16000}
        if teacher_forced:
            # The decoder input rows of the runtime: the prompt, then every generated token but the last.
            rows = output[:, :-1]
            frames = rows.shape[1] * model.config.audio_length_per_tok
            logits = model(input_ids=rows, input_features=inputs["input_features"][..., :frames],
                           num_delay_tokens=inputs["num_delay_tokens"]).logits[0, prompt - 1:]
            result["teacher_forced"] = {
                "input_ids": rows[0].tolist(), "prompt_rows": prompt,
                "input_features": inputs["input_features"][0].float().numpy(),
                "log_probs": torch.log_softmax(logits.float(), -1),
            }
    return result


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        section = json.loads(built.read(header_size))["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, teacher):
    """Mean KL(Transformers || bundle decoder) along the teacher-forced Transformers transcript.

    The bundle's encoder runs on the Transformers features and its decoder one row per step like the native
    runtime (audio row plus token, the new key and value rows copied into the cache).
    """
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    tensors = {}

    def engine(name):
        plan = runtime.deserialize_cuda_engine(_read_section(bundle, name))
        context = plan.create_execution_context()
        for index in range(plan.num_io_tensors):
            key = plan.get_tensor_name(index)
            dtype = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16, trt.int32: torch.int32}[
                plan.get_tensor_dtype(key)]
            tensors[key] = torch.zeros(tuple(plan.get_tensor_shape(key)), dtype=dtype, device="cuda")
            context.set_tensor_address(key, tensors[key].data_ptr())
        return plan, context

    stream = torch.cuda.current_stream()
    encoder, encoder_context = engine("encoder.plan")
    features = torch.from_numpy(teacher["input_features"])
    columns = min(features.shape[1], tensors["input_features"].shape[1])
    tensors["input_features"][:, :columns] = features[:, :columns].cuda()
    assert encoder_context.execute_async_v3(stream.cuda_stream)
    audio = tensors["audio_embeds"].clone()
    decoder, context = engine("decoder.plan")
    tensors["attention_mask"].fill_(float("-inf"))
    caches = [name[len("cache_"):] for name in tensors if name.startswith("cache_")]
    rows, prompt = teacher["input_ids"], teacher["prompt_rows"]
    log_probs = []
    for position, token in enumerate(rows):
        tensors["audio_embed"].copy_(audio[position:position + 1])
        tensors["token_id"].fill_(token)
        tensors["position_id"].fill_(position)
        tensors["attention_mask"][position] = 0
        assert context.execute_async_v3(stream.cuda_stream)
        for name in caches:
            tensors["cache_" + name][position] = tensors["present_" + name][0]
        if position >= prompt - 1:
            log_probs.append(torch.log_softmax(tensors["logits"][0].float(), -1))
    actual = torch.stack(log_probs)
    expected = teacher["log_probs"].cuda()
    assert actual.shape == expected.shape and torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(request, tmp_path, case_name):
    manifest, case = CASES[case_name]
    _select(request.config, manifest, case_name)
    from huggingface_hub import snapshot_download

    quantized = manifest.get("quantization") not in (None, "none")
    thresholds = {"word_error_rate": 0.0, "exact_reference_text": not quantized}
    if quantized:
        thresholds.update(json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text(
            encoding="utf-8"))["threshold_overrides"])
    wav = ROOT / "data" / case["audio"]
    transcript = (ROOT / "data" / case["transcript"]).read_text(encoding="utf-8").strip()
    record_evidence("inputs", {"manifest": manifest, "audio": wav, "transcript": transcript})
    checkpoint = Path(snapshot_download(
        manifest["hf_id"], revision=manifest["hf_revision"],
        allow_patterns=["*.json", "model.safetensors"],
    ))
    assert checkpoint.name == manifest["hf_revision"]
    record_evidence("checkpoint", {"hf_revision": checkpoint.name, "hf_id": manifest["hf_id"]})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(checkpoint, bundle, manifest["family"], manifest["task"], manifest["precision"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           max_sequence_length=manifest["max_sequence_length"],
                           quantization=manifest.get("quantization")))
    command = [os.environ["TRTMC_BINARY"], "transcribe", str(bundle), "--runtime-root",
               os.environ["TRTMC_RUNTIME_ROOT"], "--input", str(wav)]
    record_evidence("commands", {"argv": command})
    with evidence_stage("native"):
        result = subprocess.run(command, check=True, timeout=600, capture_output=True, text=True)
        native = json.loads(result.stdout)
    record_evidence("native", {**native, "stderr": result.stderr})
    with evidence_stage("reference"):
        reference = _reference(checkpoint, wav, teacher_forced=quantized)
    teacher = reference.pop("teacher_forced", None)
    record_evidence("reference", reference)
    record_evidence("thresholds", thresholds)
    comparison = {"word_error_rate": 0.0, "word_count": len(_words(transcript)),
                  "exact_reference_text": not quantized}
    with evidence_stage("compare"):
        assert reference["duration_seconds"] > 23.0
        assert native["token_ids"]
        if quantized:
            kl = _engine_kl(bundle, teacher)
            print(f"voxtral_realtime {case_name} teacher-forced decoder KL {kl:.6f}")
            comparison["teacher_forced_kl_mean"] = kl
            assert kl <= thresholds["teacher_forced_kl_mean"], kl
        assert _words(native["text"]) == _words(reference["text"]) == _words(transcript)
        if not quantized:
            assert native["text"].strip() == reference["text"].strip()
    record_evidence("comparison", comparison)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt -> family bundle -> public Task CLI & SDK -> official MusicGen Melody waveform.

The FP32 case reproduces the official FP32 greedy waveform. The FP16 and FP8 cases
score the bundle's text and decoder engines under teacher forcing on the official greedy
tokens (KL and top-1 of guided scores, attached to score artifacts), verifies the
FP16 bundle's EnCodec engine against the official reference on identical greedy
codes, and checks that free-running native audio is finite, audible, and prompt
dependent. Both cases also execute the public C and C++ SDK consumers.
"""

import json
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

from families.musicgen_melody.tests.inputs import checkpoint_dir

ROOT = Path(__file__).parent
_FAMILY = "musicgen_melody"


def _case_index():
    result = {}
    for path in sorted((ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        thresholds = json.loads((ROOT / "thresholds" / path.name).read_text(encoding="utf-8"))
        for case in manifest["testcases"]:
            assert case["name"] not in result
            result[case["name"]] = (manifest, case, thresholds["threshold_overrides"])
    return result


CASES = _case_index()


def _csv_values(values):
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config):
    models = _csv_values(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    testcases = _csv_values(config.getoption("--e2e-testcase", default=[]) or [])
    return models, testcases


def _collected_cases(items):
    """Collect (family_name, case_name) pairs for all test_*e2e items in the session."""
    pairs = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if (
            re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
            and "case_name" in parameters
        ):
            parts = Path(str(getattr(item, "path", getattr(item, "fspath", "")))).parts
            family = ""
            if "families" in parts:
                idx = parts.index("families")
                if idx + 1 < len(parts):
                    family = parts[idx + 1]
            pairs.add((family, str(parameters["case_name"])))
    return pairs


def _session_has_match(models, testcases, collected_pairs):
    for family, cname in collected_pairs:
        model_ok = (not models) or bool({family, cname} & models)
        if not model_ok and family == _FAMILY and cname in CASES:
            model_ok = CASES[cname][0]["name"] in models
        case_ok = (not testcases) or (cname in testcases)
        if model_ok and case_ok:
            return True
    return False


def _require_selected(case_name, manifest, config, collected_pairs):
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("MusicGen Melody E2E requires an explicit family, model, or testcase selector")
    model_match = (not models) or bool({_FAMILY, manifest["name"], case_name} & models)
    case_match = (not testcases) or (case_name in testcases)
    if model_match and case_match:
        return
    if models and not ({_FAMILY, manifest["name"], case_name} & models):
        # Foreign-only --e2e-model selection skips cleanly even when that family is not collected.
        if not ({_FAMILY} | {m["name"] for m, _, _ in CASES.values()} | set(CASES)) & models:
            pytest.skip(f"{case_name} was not selected")
    if (models or testcases) and not _session_has_match(models, testcases, collected_pairs):
        pytest.fail(
            f"E2E selection (--e2e-model {sorted(models)}, --e2e-testcase {sorted(testcases)}) "
            "matches no E2E case collected in this session"
        )
    pytest.skip(f"{case_name} was not selected")


def read_bundle_header(bundle):
    bundle_path = Path(bundle)
    file_size = bundle_path.stat().st_size
    with bundle_path.open("rb") as built:
        assert file_size >= 16 and built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        if header_size == 0 or header_size > min(file_size - 16, 16 * 1024 * 1024):
            raise ValueError(f"Invalid bundle header size: {header_size}")
        return json.loads(built.read(header_size))


def read_section(bundle, name):
    bundle_path = Path(bundle)
    file_size = bundle_path.stat().st_size
    with bundle_path.open("rb") as built:
        assert file_size >= 16 and built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        if header_size == 0 or header_size > min(file_size - 16, 16 * 1024 * 1024):
            raise ValueError(f"Invalid bundle header size: {header_size}")
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        offset = section["offset"]
        length = section["length"]
        data_start = 16 + header_size
        if (
            type(offset) is not int
            or type(length) is not int
            or offset < 0
            or length < 0
            or data_start + offset + length > file_size
        ):
            raise ValueError(f"Bundle section {name!r} bounds exceed file size")
        built.seek(data_start + offset)
        return built.read(length)


def verify_bundle_provenance(bundle, manifest):
    """Verify a bundle matches the requested family, task, precision, and sequence length."""
    bundle_path = Path(bundle)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle does not exist: {bundle_path}")
    header = read_bundle_header(bundle_path)
    if header.get("family") != _FAMILY or header.get("task") != manifest["task"]:
        raise ValueError(
            f"Bundle header ({header.get('family')}, {header.get('task')}) "
            f"does not match ({_FAMILY}, {manifest['task']})"
        )
    sections = header.get("sections") or {}
    if "trtmc.provenance.json" not in sections:
        raise ValueError("Bundle lacks trtmc.provenance.json and cannot verify build.precision")
    provenance = json.loads(read_section(bundle_path, "trtmc.provenance.json"))
    build_info = provenance.get("build") or {}
    actual_precision = build_info.get("precision")
    if actual_precision != manifest["precision"]:
        raise ValueError(
            f"Bundle precision {actual_precision!r} does not match manifest "
            f"precision {manifest['precision']!r}"
        )
    actual_quantization = build_info.get("quantization") or "none"
    if actual_quantization != (manifest.get("quantization") or "none"):
        raise ValueError(
            f"Bundle quantization {actual_quantization!r} does not match manifest "
            f"quantization {manifest.get('quantization')!r}"
        )
    actual_seq = build_info.get("max_sequence_length")
    if actual_seq is not None and actual_seq != manifest["max_sequence_length"]:
        raise ValueError(
            f"Bundle max_sequence_length {actual_seq!r} does not match manifest "
            f"{manifest['max_sequence_length']!r}"
        )
    if "runtime.json" not in sections:
        raise ValueError("Bundle lacks runtime.json")
    runtime_cfg = json.loads(read_section(bundle_path, "runtime.json"))
    if runtime_cfg.get("sequence_length") != manifest["max_sequence_length"]:
        raise ValueError(
            f"Bundle runtime.json sequence_length {runtime_cfg.get('sequence_length')!r} "
            f"does not match manifest {manifest['max_sequence_length']!r}"
        )
    if runtime_cfg.get("audio_frames") != manifest["max_sequence_length"] - 4:
        raise ValueError(
            f"Bundle runtime.json audio_frames {runtime_cfg.get('audio_frames')!r} "
            f"does not match manifest {manifest['max_sequence_length'] - 4!r}"
        )


class Engine:
    """One bundle engine run from Python with CUDA torch tensors (FP32 outputs)."""

    def __init__(self, plan):
        import tensorrt as trt

        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()

    def __call__(self, **inputs):
        import tensorrt as trt
        import torch

        trt_to_torch = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
        }
        outputs = {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            expected_shape = tuple(self.engine.get_tensor_shape(name))
            expected_dtype = self.engine.get_tensor_dtype(name)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                assert expected_dtype == trt.float32
                tensor = outputs[name] = torch.empty(
                    expected_shape, dtype=torch.float32, device="cuda"
                )
            else:
                tensor = inputs[name] = inputs[name].contiguous()
                assert tuple(tensor.shape) == expected_shape, (
                    f"{name}: shape {tuple(tensor.shape)} != {expected_shape}"
                )
                assert tensor.dtype == trt_to_torch[expected_dtype], (
                    f"{name}: dtype {tensor.dtype} != {expected_dtype}"
                )
            self.context.set_tensor_address(name, tensor.data_ptr())
        stream = torch.cuda.current_stream()
        assert self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs


def sampled_codebooks(next_position, length):
    """Codebooks the runtime samples at ``next_position`` under the BOS/EOS delay pattern."""
    return [cb for cb in range(4) if not (next_position <= cb or next_position >= length - 3 + cb)]


def teacher_forced_scores(bundle, reference, tokenizer, prompt, length, guidance):
    """Guided scores of the official FP32 model and of the bundle on official greedy tokens.

    Also decodes the official greedy codes through the bundle's ``codec.plan`` so FP16
    codec parity is verified independently of free-running token drift.
    """
    import torch
    import torch.nn.functional as F

    text, decoder, codec = (
        Engine(read_section(bundle, name)) for name in ("text.plan", "decoder.plan", "codec.plan")
    )
    chroma_length = reference.config.chroma_length
    text_length = 64
    tail_length = text_length + length
    lowest = torch.finfo(torch.float32).min

    tokens = tokenizer(prompt).input_ids
    prompt_len = len(tokens)
    ids = torch.zeros((1, text_length), dtype=torch.int32, device="cuda")
    ids[0, :prompt_len] = torch.tensor(tokens, dtype=torch.int32)
    mask = torch.full((1, 1, 1, text_length), lowest, device="cuda")
    mask[..., :prompt_len] = 0.0
    hidden = text(input_ids=ids, attention_mask=mask)["encoder_hidden_states"]

    text_hidden = torch.zeros((2, text_length, hidden.shape[-1]), device="cuda")
    text_hidden[0, :prompt_len] = hidden[0, :prompt_len]
    audio_mask = torch.zeros((1, tail_length, 1), dtype=torch.int32, device="cuda")
    audio_mask[0, prompt_len : prompt_len + length, 0] = 1

    with torch.inference_mode():
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        text_states = reference.text_encoder(**inputs).last_hidden_state
        text_states = reference.enc_to_dec_proj(text_states)
        text_states = torch.cat([text_states, torch.zeros_like(text_states)], dim=0)
        null_audio = torch.zeros(
            (1, 1, reference.config.num_chroma), device="cuda", dtype=torch.float32
        )
        null_audio[:, :, 0] = 1.0
        audio_states = reference.audio_enc_to_dec_proj(
            torch.cat([null_audio, null_audio], dim=0)
        ).repeat(1, chroma_length, 1)
        enc_states = torch.cat([audio_states, text_states], dim=1)
        prefix_len = enc_states.shape[1]

        def official(sequence):
            logits = reference.decoder(
                input_ids=sequence.reshape(8, -1),
                encoder_hidden_states=enc_states,
                use_cache=False,
            ).logits.reshape(2, 4, prefix_len + sequence.shape[-1], -1)
            audio_logits = logits[:, :, prefix_len:, :]
            return audio_logits[1] + guidance * (audio_logits[0] - audio_logits[1])

        sequence = torch.full((2, 4, length), 2048, dtype=torch.long, device="cuda")
        for step in range(length - 1):
            best = official(sequence[:, :, : step + 1])[:, step].argmax(-1)
            for cb in sampled_codebooks(step + 1, length):
                sequence[:, cb, step + 1] = best[cb]
        expected_all = official(sequence[:, :, : length - 1]).float()

    frames = length - 4
    official_codes = torch.stack(
        [sequence[0, cb, cb + 1 : cb + 1 + frames] for cb in range(4)], dim=0
    )
    with torch.inference_mode():
        codec_ref_waveform = (
            reference.audio_encoder.decode(official_codes[None, None, ...], audio_scales=[None])
            .audio_values[0, 0]
            .float()
            .cpu()
            .numpy()
        )
    codec_waveform = codec(audio_codes=official_codes.int())["waveform"][0, 0].cpu().numpy()

    audio_ids = torch.full((2, 4, tail_length), 2048, dtype=torch.int32, device="cuda")
    audio_ids[:, :, prompt_len : prompt_len + length] = sequence.int()

    expected, actual = [], []
    for step in range(length - 1):
        gather_pos = chroma_length + prompt_len + step
        logits = decoder(
            audio_ids=audio_ids,
            text_hidden_states=text_hidden,
            audio_mask=audio_mask,
            position=torch.tensor([gather_pos], dtype=torch.int32, device="cuda"),
        )["logits"]
        guided = logits[1] + guidance * (logits[0] - logits[1])
        for cb in sampled_codebooks(step + 1, length):
            expected.append(expected_all[cb, step])
            actual.append(guided[cb])
    expected, actual = torch.stack(expected), torch.stack(actual)
    assert torch.isfinite(actual).all()
    reference_log, engine_log = F.log_softmax(expected, -1), F.log_softmax(actual, -1)
    kl = (reference_log.exp() * (reference_log - engine_log)).sum(-1)
    agree = (expected.argmax(-1) == actual.argmax(-1)).float()
    return (
        kl.cpu().numpy(),
        agree.cpu().numpy(),
        expected.cpu().numpy(),
        actual.cpu().numpy(),
        codec_waveform,
        codec_ref_waveform,
    )


def write_float_wav(path, samples, sample_rate=32000):
    pcm = np.asarray(samples, dtype="<f4").tobytes()
    path.write_bytes(
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(pcm),
            b"WAVE",
            b"fmt ",
            16,
            3,
            1,
            sample_rate,
            sample_rate * 4,
            4,
            32,
            b"data",
            len(pcm),
        )
        + pcm
    )


def read_float_wav(path):
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    offset, rate, channels, samples = 12, None, None, None
    while offset + 8 <= len(data):
        name, size = struct.unpack_from("<4sI", data, offset)
        payload = data[offset + 8 : offset + 8 + size]
        if name == b"fmt ":
            kind, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", payload)
            assert kind == 3 and bits == 32
        elif name == b"data":
            samples = np.frombuffer(payload, dtype="<f4").copy()
        offset += 8 + size + (size % 2)
    assert samples is not None
    return samples, rate, channels


@pytest.mark.parametrize("case_name", list(CASES))
def test_musicgen_melody_e2e(case_name, request, tmp_path):
    manifest, case, thresholds = CASES[case_name]
    _require_selected(
        case_name, manifest, request.config, _collected_cases(request.session.items)
    )
    import torch
    from transformers import AutoTokenizer, MusicgenMelodyForConditionalGeneration
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()

    record_evidence(
        "inputs",
        {"prompt": " | ".join(case["prompts"]), "prompts": case["prompts"], "case": case},
    )
    record_evidence(
        "checkpoint",
        {"requested_repo_id": manifest["hf_id"], "requested_revision": manifest["hf_revision"]},
    )
    record_evidence("thresholds", thresholds)
    with evidence_stage("checkpoint"):
        model_dir = checkpoint_dir(manifest["hf_id"], manifest["hf_revision"])
    overridden = "TRTMC_MUSICGEN_MELODY_MODEL_DIR" in os.environ
    record_evidence(
        "checkpoint",
        {
            "resolved_directory": str(model_dir.resolve()),
            "from_override": overridden,
            "resolved_revision": None if overridden else manifest["hf_revision"],
        },
    )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or str(runtime))
    assert torch.cuda.is_available()
    assert resolve_family(load_model_metadata(model_dir))[0] == _FAMILY
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=_FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                quantization=manifest.get("quantization"),
            )
        )
        verify_bundle_provenance(bundle, manifest)
        record_evidence("manifest", manifest)
    record_evidence("bundle", {"path": str(bundle)})

    reference_records, native_records, views = [], [], []
    ref_paths, native_paths = [], []
    per_prompt_tf = []
    expected = []
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        with evidence_stage("reference"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            backend = json.loads(read_section(bundle, "tokenizer.json"))
            assert backend == json.loads(tokenizer.backend_tokenizer.to_str())
            reference = (
                MusicgenMelodyForConditionalGeneration.from_pretrained(
                    model_dir,
                    local_files_only=True,
                    dtype=torch.float32,
                    attn_implementation="eager",
                )
                .to("cuda")
                .eval()
            )
            if "teacher_forced_kl_mean_max" in thresholds:
                kls, agreements = [], []
                for index, prompt in enumerate(case["prompts"]):
                    (
                        kl,
                        agree,
                        ref_scores,
                        nat_scores,
                        codec_wav,
                        codec_ref_wav,
                    ) = teacher_forced_scores(
                        bundle,
                        reference,
                        tokenizer,
                        prompt,
                        manifest["max_sequence_length"],
                        case["guidance_scale"],
                    )
                    assert np.isfinite(kl).all()
                    assert np.isfinite(codec_wav).all()
                    assert np.isfinite(codec_ref_wav).all()
                    ref_scores_path = tmp_path / f"reference-scores-{index}.npy"
                    nat_scores_path = tmp_path / f"native-scores-{index}.npy"
                    codec_wav_path = tmp_path / f"codec-native-{index}.wav"
                    codec_ref_wav_path = tmp_path / f"codec-reference-{index}.wav"
                    np.save(ref_scores_path, ref_scores)
                    np.save(nat_scores_path, nat_scores)
                    write_float_wav(codec_wav_path, codec_wav, 32000)
                    write_float_wav(codec_ref_wav_path, codec_ref_wav, 32000)
                    kls.append(kl)
                    agreements.append(agree)
                    per_prompt_tf.append(
                        {
                            "tokens": int(kl.size),
                            "kl_mean": float(kl.mean()),
                            "kl_p99": float(np.percentile(kl, 99)),
                            "kl_max": float(kl.max()),
                            "top1": float(agree.mean()),
                            "ref_scores_path": ref_scores_path,
                            "nat_scores_path": nat_scores_path,
                            "codec_wav": codec_wav,
                            "codec_wav_path": codec_wav_path,
                            "codec_ref_wav": codec_ref_wav,
                            "codec_ref_wav_path": codec_ref_wav_path,
                        }
                    )
                kl, agree = np.concatenate(kls), np.concatenate(agreements)
                teacher_forced = {
                    "tokens": int(kl.size),
                    "kl_mean": float(kl.mean()),
                    "kl_p99": float(np.percentile(kl, 99)),
                    "kl_max": float(kl.max()),
                    "top1": float(agree.mean()),
                }
                record_evidence("teacher_forced", teacher_forced)
            for index, prompt in enumerate(case["prompts"]):
                inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    # Transformers 5.2.0 pre-initializes past_key_values when use_cache=True,
                    # causing prepare_inputs_for_generation to clear encoder_hidden_states on
                    # step 0 and ignore the prompt; use_cache=False preserves text conditioning.
                    audio = reference.generate(
                        **inputs,
                        do_sample=case["do_sample"],
                        guidance_scale=case["guidance_scale"],
                        max_new_tokens=manifest["max_sequence_length"] - 1,
                        use_cache=False,
                    )
                target = audio[0, 0].float().cpu().numpy()
                expected.append(target)
                ref_wav = tmp_path / f"reference-{index}.wav"
                write_float_wav(ref_wav, target, 32000)
                ref_paths.append(ref_wav)
                reference_records.append(
                    {"prompt": prompt, "sample_rate": 32000, "audio": ref_wav, "waveform": target}
                )
                views.append(
                    {"title": f"Sample {index} / reference", "audio": ref_wav, "caption": prompt}
                )
            record_evidence("reference", {"mode": "hf_transformers", "samples": reference_records})
            record_evidence("views", views)
            del reference
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    actual = []
    with evidence_stage("native"):
        for index, prompt in enumerate(case["prompts"]):
            output = tmp_path / f"native-{index}.wav"
            command = [
                str(binary),
                "generate-audio",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--prompt",
                prompt,
                "--set",
                f"do_sample={str(case['do_sample']).lower()}",
                "--set",
                f"guidance_scale={case['guidance_scale']}",
                "--output",
                str(output),
            ]
            result = subprocess.run(
                command, check=True, capture_output=True, text=True, timeout=600
            )
            record_evidence(f"native_command_{index}", command)
            record_evidence(f"native_result_{index}", result.stdout)
            samples, rate, channels = read_float_wav(output)
            native_paths.append(output)
            native_records.append(
                {
                    "prompt": prompt,
                    "audio": output,
                    "waveform": samples,
                    "sample_rate": rate,
                    "channels": channels,
                }
            )
            views.append({"title": f"Sample {index} / native", "audio": output, "caption": prompt})
            assert rate == 32000 and channels == 1 and samples.shape == (32000,)
            assert np.isfinite(samples).all()
            actual.append(samples)
        record_evidence("native", {"samples": native_records})
        record_evidence("views", views)

        for target_name in ("test_musicgen_melody_sdk_c", "test_musicgen_melody_sdk_cpp"):
            sdk_bin = native_build / target_name
            assert sdk_bin.is_file(), f"missing SDK consumer target: {sdk_bin}"
            sdk_res = subprocess.run(
                [str(sdk_bin), str(bundle), str(runtime)],
                check=True,
                capture_output=True,
                text=True,
                timeout=600,
            )
            record_evidence(target_name, sdk_res.stdout.strip())

    with evidence_stage("compare"):
        difference = float(np.linalg.norm(actual[0] - actual[1]) / np.linalg.norm(actual[0]))
        record_evidence("prompt_relative_difference", difference)
        for index, (samples, target) in enumerate(zip(actual, expected, strict=True)):
            assert samples.shape == target.shape
            observed, expected_pcm = samples.astype(np.float64), target.astype(np.float64)
            native_rms = float(np.sqrt(np.mean(observed**2)))
            ref_rms = float(np.sqrt(np.mean(expected_pcm**2)))
            relative_rmse = float(np.sqrt(np.mean((observed - expected_pcm) ** 2)) / ref_rms)
            cosine = float(
                np.dot(observed, expected_pcm)
                / (np.linalg.norm(observed) * np.linalg.norm(expected_pcm))
            )
            record_evidence(
                f"waveform_metrics_{index}",
                {
                    "native_rms": native_rms,
                    "reference_rms": ref_rms,
                    "cosine": cosine,
                    "relative_rmse": relative_rmse,
                },
            )
            if "waveform_cosine_min" in thresholds:
                record_evidence(
                    "reference_comparison",
                    {
                        "label": f"Sample {index} waveform: {case['prompts'][index]}",
                        "scope": "independent_reference",
                        "enforced": True,
                        "native": native_paths[index],
                        "reference": ref_paths[index],
                        "checks": [
                            {
                                "name": "native_waveform_rms",
                                "label": "Native waveform RMS",
                                "scope": "contract",
                                "actual": native_rms,
                                "operator": ">=",
                                "expected": float(thresholds["waveform_rms_min"]),
                                "passed": native_rms >= thresholds["waveform_rms_min"],
                            },
                            {
                                "name": "reference_waveform_rms",
                                "label": "Reference waveform RMS",
                                "scope": "contract",
                                "actual": ref_rms,
                                "operator": ">=",
                                "expected": float(thresholds["waveform_rms_min"]),
                                "passed": ref_rms >= thresholds["waveform_rms_min"],
                            },
                            {
                                "name": "prompt_relative_difference",
                                "label": "Cross-prompt waveform relative difference",
                                "scope": "contract",
                                "actual": difference,
                                "operator": ">=",
                                "expected": float(
                                    thresholds["prompt_waveform_relative_difference_min"]
                                ),
                                "passed": difference
                                >= thresholds["prompt_waveform_relative_difference_min"],
                            },
                            {
                                "name": "waveform_cosine",
                                "label": "Waveform cosine similarity",
                                "scope": "independent_reference",
                                "actual": cosine,
                                "operator": ">=",
                                "expected": float(thresholds["waveform_cosine_min"]),
                                "passed": cosine >= thresholds["waveform_cosine_min"],
                            },
                            {
                                "name": "waveform_relative_rmse",
                                "label": "Waveform relative RMSE",
                                "scope": "independent_reference",
                                "actual": relative_rmse,
                                "operator": "<=",
                                "expected": float(thresholds["waveform_relative_rmse_max"]),
                                "passed": relative_rmse <= thresholds["waveform_relative_rmse_max"],
                            },
                        ],
                    },
                )
                assert cosine >= thresholds["waveform_cosine_min"]
                assert relative_rmse <= thresholds["waveform_relative_rmse_max"]
            if "teacher_forced_kl_mean_max" in thresholds:
                prompt_tf = per_prompt_tf[index]
                # 1) Decoder teacher-forced score parity attached directly to score artifacts.
                record_evidence(
                    "reference_comparison",
                    {
                        "label": f"Sample {index} decoder scores: {case['prompts'][index]}",
                        "scope": "independent_reference",
                        "enforced": True,
                        "native": prompt_tf["nat_scores_path"],
                        "reference": prompt_tf["ref_scores_path"],
                        "checks": [
                            {
                                "name": "teacher_forced_kl_mean",
                                "label": "Teacher-forced guided KL mean (prompt)",
                                "scope": "independent_reference",
                                "actual": prompt_tf["kl_mean"],
                                "operator": "<=",
                                "expected": float(thresholds["teacher_forced_kl_mean_max"]),
                                "passed": prompt_tf["kl_mean"]
                                <= thresholds["teacher_forced_kl_mean_max"],
                            },
                            {
                                "name": "teacher_forced_kl_max",
                                "label": "Teacher-forced guided KL worst row (prompt)",
                                "scope": "independent_reference",
                                "actual": prompt_tf["kl_max"],
                                "operator": "<=",
                                "expected": float(thresholds["teacher_forced_kl_max_max"]),
                                "passed": prompt_tf["kl_max"]
                                <= thresholds["teacher_forced_kl_max_max"],
                            },
                            {
                                "name": "teacher_forced_top1",
                                "label": "Teacher-forced guided top-1 agreement (prompt)",
                                "scope": "independent_reference",
                                "actual": prompt_tf["top1"],
                                "operator": ">=",
                                "expected": float(thresholds["teacher_forced_top1_min"]),
                                "passed": prompt_tf["top1"]
                                >= thresholds["teacher_forced_top1_min"],
                            },
                        ],
                    },
                )
                # 2) Codec parity on identical official greedy codes decoded by both TRT and PyTorch.
                codec_obs = prompt_tf["codec_wav"].astype(np.float64)
                codec_ref = prompt_tf["codec_ref_wav"].astype(np.float64)
                assert codec_obs.shape == codec_ref.shape
                codec_ref_rms = float(np.sqrt(np.mean(codec_ref**2)))
                codec_rmse = float(
                    np.sqrt(np.mean((codec_obs - codec_ref) ** 2)) / codec_ref_rms
                )
                codec_cosine = float(
                    np.dot(codec_obs, codec_ref)
                    / (np.linalg.norm(codec_obs) * np.linalg.norm(codec_ref))
                )
                record_evidence(
                    "reference_comparison",
                    {
                        "label": f"Sample {index} codec on official codes: {case['prompts'][index]}",
                        "scope": "independent_reference",
                        "enforced": True,
                        "native": prompt_tf["codec_wav_path"],
                        "reference": prompt_tf["codec_ref_wav_path"],
                        "checks": [
                            {
                                "name": "codec_waveform_cosine",
                                "label": "Codec waveform cosine (official codes)",
                                "scope": "independent_reference",
                                "actual": codec_cosine,
                                "operator": ">=",
                                "expected": float(thresholds["codec_waveform_cosine_min"]),
                                "passed": codec_cosine >= thresholds["codec_waveform_cosine_min"],
                            },
                            {
                                "name": "codec_waveform_relative_rmse",
                                "label": "Codec waveform relative RMSE (official codes)",
                                "scope": "independent_reference",
                                "actual": codec_rmse,
                                "operator": "<=",
                                "expected": float(thresholds["codec_waveform_relative_rmse_max"]),
                                "passed": codec_rmse
                                <= thresholds["codec_waveform_relative_rmse_max"],
                            },
                        ],
                    },
                )
                # 3) Free-running FP16 waveform contract checks on the actual native/reference WAVs.
                record_evidence(
                    f"free_running_contract_{index}",
                    {
                        "native": native_paths[index],
                        "reference": ref_paths[index],
                        "native_waveform_rms": native_rms,
                        "reference_waveform_rms": ref_rms,
                        "prompt_relative_difference": difference,
                        "passed": (
                            native_rms >= thresholds["waveform_rms_min"]
                            and ref_rms >= thresholds["waveform_rms_min"]
                            and difference >= thresholds["prompt_waveform_relative_difference_min"]
                        ),
                    },
                )
                assert prompt_tf["kl_mean"] <= thresholds["teacher_forced_kl_mean_max"]
                assert prompt_tf["kl_max"] <= thresholds["teacher_forced_kl_max_max"]
                assert prompt_tf["top1"] >= thresholds["teacher_forced_top1_min"]
                assert codec_cosine >= thresholds["codec_waveform_cosine_min"]
                assert codec_rmse <= thresholds["codec_waveform_relative_rmse_max"]
            assert native_rms >= thresholds["waveform_rms_min"]
            assert ref_rms >= thresholds["waveform_rms_min"]
        assert difference >= thresholds["prompt_waveform_relative_difference_min"]
        if "teacher_forced_kl_mean_max" in thresholds:
            assert teacher_forced["kl_mean"] <= thresholds["teacher_forced_kl_mean_max"]
            assert teacher_forced["kl_max"] <= thresholds["teacher_forced_kl_max_max"]
            assert teacher_forced["top1"] >= thresholds["teacher_forced_top1_min"]

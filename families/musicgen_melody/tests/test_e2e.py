# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt -> family bundle -> public Task CLI & SDK -> official MusicGen Melody waveform.

The FP32 case reproduces the official FP32 greedy waveform. The FP16 case scores
the bundle's text and decoder engines under teacher forcing on the official greedy
tokens (KL and top-1 of guided scores) and checks that the native audio is finite,
audible, and prompt dependent. Both cases also execute the public C and C++ SDK
consumers and record structured ``reference_comparison`` evidence with the actual
prompt text and generated WAV files.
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
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if (
            re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
            and "case_name" in parameters
        ):
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name, manifest, config, collected):
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("MusicGen Melody E2E requires an explicit family, model, or testcase selector")
    if models and not ({_FAMILY, manifest["name"], case_name} & models):
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        selected = {
            name for name, (other, _, _) in CASES.items() if {_FAMILY, other["name"], name} & models
        }
        if models and not selected & testcases:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches none of the selected "
                f"{_FAMILY} cases: {sorted(selected)}"
            )
        if not models and not testcases & collected:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session"
            )
        pytest.skip(f"{case_name} was not selected")


def read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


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

        outputs = {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                assert self.engine.get_tensor_dtype(name) == trt.float32
                shape = tuple(self.engine.get_tensor_shape(name))
                tensor = outputs[name] = torch.empty(shape, dtype=torch.float32, device="cuda")
            else:
                tensor = inputs[name] = inputs[name].contiguous()
            self.context.set_tensor_address(name, tensor.data_ptr())
        stream = torch.cuda.current_stream()
        assert self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs


def sampled_codebooks(next_position, length):
    """Codebooks the runtime samples at ``next_position`` under the BOS/EOS delay pattern."""
    return [cb for cb in range(4) if not (next_position <= cb or next_position >= length - 3 + cb)]


def teacher_forced_scores(bundle, reference, tokenizer, prompt, length, guidance):
    """Guided scores of the official FP32 model and of the bundle on official greedy tokens."""
    import torch
    import torch.nn.functional as F

    text, decoder = (Engine(read_section(bundle, name)) for name in ("text.plan", "decoder.plan"))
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
    return kl.cpu().numpy(), agree.cpu().numpy()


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
    bundle = Path(
        os.environ.get("TRTMC_MUSICGEN_MELODY_BUNDLE", str(tmp_path / manifest["bundle"]))
    )
    with evidence_stage("build"):
        if "TRTMC_MUSICGEN_MELODY_BUNDLE" not in os.environ:
            build(
                BuildRequest(
                    model_dir=model_dir,
                    output_path=bundle,
                    family=_FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )
        assert bundle.is_file()
        record_evidence("manifest", manifest)
    record_evidence("bundle", {"path": str(bundle)})

    reference_records, native_records, views = [], [], []
    ref_paths, native_paths = [], []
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
            per_prompt_tf = []
            if "teacher_forced_kl_mean_max" in thresholds:
                kls, agreements = [], []
                for prompt in case["prompts"]:
                    kl, agree = teacher_forced_scores(
                        bundle,
                        reference,
                        tokenizer,
                        prompt,
                        manifest["max_sequence_length"],
                        case["guidance_scale"],
                    )
                    assert np.isfinite(kl).all()
                    kls.append(kl)
                    agreements.append(agree)
                    per_prompt_tf.append(
                        {
                            "tokens": int(kl.size),
                            "kl_mean": float(kl.mean()),
                            "kl_p99": float(np.percentile(kl, 99)),
                            "kl_max": float(kl.max()),
                            "top1": float(agree.mean()),
                        }
                    )
                kl, agree = np.concatenate(kls), np.concatenate(agreements)
                teacher_forced = {
                    "tokens": int(kl.size),
                    "kl_mean": float(kl.mean()),
                    "kl_p99": float(np.percentile(kl, 99)),
                    "kl_max": float(kl.max()),
                    "top1": float(agree.mean()),
                    "per_prompt": per_prompt_tf,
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
            checks = [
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
                    "expected": float(thresholds["prompt_waveform_relative_difference_min"]),
                    "passed": difference >= thresholds["prompt_waveform_relative_difference_min"],
                },
            ]
            if "waveform_cosine_min" in thresholds:
                checks.extend(
                    [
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
                    ]
                )
            if "teacher_forced_kl_mean_max" in thresholds:
                prompt_tf = per_prompt_tf[index]
                checks.extend(
                    [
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
                            "passed": prompt_tf["top1"] >= thresholds["teacher_forced_top1_min"],
                        },
                    ]
                )
            record_evidence(
                "reference_comparison",
                {
                    "label": f"Sample {index}: {case['prompts'][index]}",
                    "scope": "independent_reference",
                    "enforced": True,
                    "native": native_paths[index],
                    "reference": ref_paths[index],
                    "checks": checks,
                },
            )
            assert native_rms >= thresholds["waveform_rms_min"]
            assert ref_rms >= thresholds["waveform_rms_min"]
            if "waveform_cosine_min" in thresholds:
                assert cosine >= thresholds["waveform_cosine_min"]
                assert relative_rmse <= thresholds["waveform_relative_rmse_max"]
            if "teacher_forced_kl_mean_max" in thresholds:
                assert per_prompt_tf[index]["kl_mean"] <= thresholds["teacher_forced_kl_mean_max"]
                assert per_prompt_tf[index]["kl_max"] <= thresholds["teacher_forced_kl_max_max"]
                assert per_prompt_tf[index]["top1"] >= thresholds["teacher_forced_top1_min"]
        assert difference >= thresholds["prompt_waveform_relative_difference_min"]
        if "teacher_forced_kl_mean_max" in thresholds:
            assert teacher_forced["kl_mean"] <= thresholds["teacher_forced_kl_mean_max"]
            assert teacher_forced["kl_max"] <= thresholds["teacher_forced_kl_max_max"]
            assert teacher_forced["top1"] >= thresholds["teacher_forced_top1_min"]

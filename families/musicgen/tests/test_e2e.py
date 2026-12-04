# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt -> family bundle -> public Task CLI -> official MusicGen waveform.

The FP32 case must reproduce the official FP32 greedy waveform. A 16-bit
decoder changes some greedy tokens, after which the audio differs, so its case
instead scores the bundle's own text and decoder engines under teacher forcing
on the official greedy tokens (KL and top-1 of the guided scores) and checks
that the native audio is finite, audible and prompt dependent.
"""

import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

from families.musicgen.tests.inputs import checkpoint_dir

ROOT = Path(__file__).parent


def _case_index():
    result = {}
    for path in sorted((ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text())
        thresholds = json.loads((ROOT / "thresholds" / path.name).read_text())
        for case in manifest["testcases"]:
            assert case["name"] not in result
            result[case["name"]] = (manifest, case, thresholds["threshold_overrides"])
    return result


CASES = _case_index()


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = {value.strip() for raw in config.getoption("--e2e-model") for value in raw.split(",")}
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = {
        value.strip() for raw in config.getoption("--e2e-testcase") for value in raw.split(",")
    }
    parameters = []
    for name, (manifest, _, _) in CASES.items():
        selected = (
            bool(models or cases)
            and (not models or models.intersection({"musicgen", manifest["name"], name}))
            and (not cases or name in cases)
        )
        parameters.append(
            name
            if selected
            else pytest.param(
                name,
                marks=pytest.mark.skip(
                    reason="MusicGen E2E requires an explicit family, model, or testcase selector"
                ),
            )
        )
    metafunc.parametrize("case_name", parameters)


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
    lowest = torch.finfo(torch.float32).min
    tokens = tokenizer(prompt).input_ids
    ids = torch.zeros((1, 64), dtype=torch.int32, device="cuda")
    ids[0, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    mask = torch.full((1, 1, 1, 64), lowest, device="cuda")
    mask[..., : len(tokens)] = 0
    hidden = text(input_ids=ids, attention_mask=mask)["encoder_hidden_states"]
    encoder = torch.zeros((2, 64, hidden.shape[-1]), device="cuda")
    encoder[0] = hidden[0]
    encoder_mask = torch.full((2, 1, 1, 64), lowest, device="cuda")
    encoder_mask[0] = mask[0]
    with torch.inference_mode():
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        states = reference.text_encoder(**inputs).last_hidden_state
        states = reference.enc_to_dec_proj(states) * inputs.attention_mask[..., None]
        states = torch.cat([states, torch.zeros_like(states)])
        attention = torch.cat([inputs.attention_mask, torch.zeros_like(inputs.attention_mask)])

        def official(sequence):
            logits = reference.decoder(
                input_ids=sequence.reshape(8, -1),
                encoder_hidden_states=states,
                encoder_attention_mask=attention,
            ).logits.reshape(2, 4, sequence.shape[-1], -1)
            return logits[1] + guidance * (logits[0] - logits[1])

        sequence = torch.full((2, 4, length), 2048, dtype=torch.long, device="cuda")
        for position in range(length - 1):
            best = official(sequence[:, :, : position + 1])[:, position].argmax(-1)
            for cb in sampled_codebooks(position + 1, length):
                sequence[:, cb, position + 1] = best[cb]
        expected_all = official(sequence[:, :, : length - 1]).float()
    audio_ids = sequence.int()
    expected, actual = [], []
    for position in range(length - 1):
        logits = decoder(
            audio_ids=audio_ids,
            encoder_hidden_states=encoder,
            encoder_mask=encoder_mask,
            position=torch.tensor([position], dtype=torch.int32, device="cuda"),
        )["logits"]
        guided = logits[1] + guidance * (logits[0] - logits[1])
        for cb in sampled_codebooks(position + 1, length):
            expected.append(expected_all[cb, position])
            actual.append(guided[cb])
    expected, actual = torch.stack(expected), torch.stack(actual)
    assert torch.isfinite(actual).all()
    reference_log, engine_log = F.log_softmax(expected, -1), F.log_softmax(actual, -1)
    kl = (reference_log.exp() * (reference_log - engine_log)).sum(-1)
    agree = (expected.argmax(-1) == actual.argmax(-1)).float()
    return kl.cpu().numpy(), agree.cpu().numpy()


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


def test_musicgen_e2e(case_name, tmp_path):
    manifest, case, thresholds = CASES[case_name]
    import torch
    from transformers import AutoTokenizer, MusicgenForConditionalGeneration
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()

    record_evidence("inputs", {"manifest": manifest, "case": case, "prompts": case["prompts"]})
    record_evidence(
        "checkpoint",
        {"requested_repo_id": manifest["hf_id"], "requested_revision": manifest["hf_revision"]},
    )
    record_evidence("thresholds", thresholds)
    with evidence_stage("checkpoint"):
        model_dir = checkpoint_dir(manifest["hf_id"], manifest["hf_revision"])
    overridden = "TRTMC_MUSICGEN_MODEL_DIR" in os.environ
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
    assert torch.cuda.is_available()
    assert resolve_family(load_model_metadata(model_dir))[0] == "musicgen"
    bundle = Path(os.environ.get("TRTMC_MUSICGEN_BUNDLE", str(tmp_path / manifest["bundle"])))
    with evidence_stage("build"):
        if "TRTMC_MUSICGEN_BUNDLE" not in os.environ:
            build(
                BuildRequest(
                    model_dir=model_dir,
                    output_path=bundle,
                    family="musicgen",
                    task=manifest["task"],
                    precision=manifest["precision"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )
        assert bundle.is_file()
        record_evidence("manifest", manifest)
        record_evidence("thresholds", thresholds)
    record_evidence("bundle", {"path": str(bundle)})
    reference_records, native_records, views = [], [], []
    with evidence_stage("reference"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        backend = json.loads(read_section(bundle, "tokenizer.json"))
        assert backend == json.loads(tokenizer.backend_tokenizer.to_str())
        reference = (
            MusicgenForConditionalGeneration.from_pretrained(
                model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
            )
            .to("cuda")
            .eval()
        )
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
                kls.append(kl)
                agreements.append(agree)
            kl, agree = np.concatenate(kls), np.concatenate(agreements)
            teacher_forced = {
                "tokens": int(kl.size),
                "kl_mean": float(kl.mean()),
                "kl_p99": float(np.percentile(kl, 99)),
                "top1": float(agree.mean()),
            }
            record_evidence("teacher_forced", teacher_forced)
        expected = []
        for index, prompt in enumerate(case["prompts"]):
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                audio = reference.generate(
                    **inputs,
                    do_sample=case["do_sample"],
                    guidance_scale=case["guidance_scale"],
                    max_new_tokens=manifest["max_sequence_length"] - 1,
                )
            target = audio[0, 0].float().cpu().numpy()
            expected.append(target)
            record = {"prompt": prompt, "sample_rate": 32000, "waveform": target}
            if evidence_enabled():
                # Retain the oracle samples exactly as IEEE float32 WAV.
                try:
                    output = tmp_path / f"reference-{index}.wav"
                    pcm = target.astype("<f4").tobytes()
                    output.write_bytes(
                        struct.pack(
                            "<4sI4s4sIHHIIHH4sI",
                            b"RIFF",
                            36 + len(pcm),
                            b"WAVE",
                            b"fmt ",
                            16,
                            3,
                            1,
                            32000,
                            128000,
                            4,
                            32,
                            b"data",
                            len(pcm),
                        )
                        + pcm
                    )
                    record["audio"] = output
                    views.append(
                        {"title": f"Sample {index} / reference", "audio": output, "caption": prompt}
                    )
                except (OSError, ValueError, struct.error) as error:
                    record_evidence(
                        "attachment_error",
                        {"attachment": f"reference-{index}.wav", "error": str(error)},
                    )
            reference_records.append(record)
            record_evidence("reference", {"mode": "hf_transformers", "samples": reference_records})
            record_evidence("views", views)
        del reference
        torch.cuda.empty_cache()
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
            native_records.append(
                {
                    "prompt": prompt,
                    "audio": output,
                    "waveform": samples,
                    "sample_rate": rate,
                    "channels": channels,
                }
            )
            record_evidence("native", {"samples": native_records})
            views.append({"title": f"Sample {index} / native", "audio": output, "caption": prompt})
            record_evidence("views", views)
            assert rate == 32000 and channels == 1 and samples.shape == (32000,)
            assert np.isfinite(samples).all()
            actual.append(samples)
    with evidence_stage("compare"):
        for index, (samples, target) in enumerate(zip(actual, expected, strict=True)):
            assert samples.shape == target.shape
            observed, expected_pcm = samples.astype(np.float64), target.astype(np.float64)
            rms = float(np.sqrt(np.mean(expected_pcm**2)))
            relative_rmse = float(np.sqrt(np.mean((observed - expected_pcm) ** 2)) / rms)
            cosine = float(
                np.dot(observed, expected_pcm)
                / (np.linalg.norm(observed) * np.linalg.norm(expected_pcm))
            )
            record_evidence(f"reference_waveform_{index}", target)
            record_evidence(
                f"waveform_metrics_{index}",
                {"rms": rms, "cosine": cosine, "relative_rmse": relative_rmse},
            )
            assert float(np.sqrt(np.mean(observed**2))) >= thresholds["waveform_rms_min"]
            assert rms >= thresholds["waveform_rms_min"]
            if "waveform_cosine_min" in thresholds:
                assert cosine >= thresholds["waveform_cosine_min"]
                assert relative_rmse <= thresholds["waveform_relative_rmse_max"]
        difference = float(np.linalg.norm(actual[0] - actual[1]) / np.linalg.norm(actual[0]))
        record_evidence("prompt_relative_difference", difference)
        assert difference >= thresholds["prompt_waveform_relative_difference_min"]
        if "teacher_forced_kl_mean_max" in thresholds:
            assert teacher_forced["kl_mean"] <= thresholds["teacher_forced_kl_mean_max"]
            assert teacher_forced["top1"] >= thresholds["teacher_forced_top1_min"]

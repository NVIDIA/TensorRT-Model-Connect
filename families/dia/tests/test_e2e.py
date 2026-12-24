# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Dia and DAC checkpoints through native TTS and command-line WAV output.

The float32 case requires the exact upstream codebook tokens and waveform. Greedy decoding
amplifies any rounding difference over the following steps, so a case with
``min_teacher_forced_top1`` (fp16 and FP8 builds) checks the decoder teacher-forced instead:
the bundle's encoder and decoder engines read the upstream token sequence of every prompt,
and at every generated step and codebook the engine's most likely token must agree with the
upstream one (share of agreements at least ``min_teacher_forced_top1``) and the mean KL
divergence of the engine's distribution from the upstream one must stay at most
``max_teacher_forced_kl``. The native requests must still be valid, repeatable speech.
Measured on B200 and B300 (TensorRT 11.5), worst case over the manifest prompts:

- fp16 (bounds 0.98, 5e-4): top-1 agreement 0.9967 to 0.9984, KL at most 5.1e-5.
- FP8 (bounds 0.93, 0.04): top-1 agreement 0.9739 to 0.9869, KL at most 0.0096. Builds
  with activation scales x0.3 give 0.645 to 0.662 (KL 1.07 to 1.09) and x0.1 give 0.155 to
  0.190 (KL 3.6 to 3.7); both fail.
"""

import gc
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST_ROOT = Path(__file__).parent / "manifests"
MANIFEST = json.loads((MANIFEST_ROOT / "dia-1.6b-0626.json").read_text())
(CODEC_SNAPSHOT,) = MANIFEST["hf_dependencies"]
DELAYS = (0, 8, 9, 10, 11, 12, 13, 14, 15)


def _case_index():
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text())
        for key in ("family", "task", "hf_id", "hf_revision", "hf_dependencies"):
            assert manifest[key] == MANIFEST[key], (path.name, key)
        for case in manifest["testcases"]:
            assert case["name"] not in result
            result[case["name"]] = (manifest, case)
    return result


CASES = _case_index()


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
    for name, (manifest, case) in sorted(CASES.items()):
        if models and not models.intersection({"dia", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Dia E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint(tmp_path):
    from huggingface_hub import snapshot_download

    if path := os.environ.get("TRTMC_DIA_MODEL_DIR"):
        primary = Path(path)
    else:
        primary = Path(
            snapshot_download(
                repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
            )
        )
    if (primary / "audio_tokenizer").is_dir():
        return primary
    codec = Path(
        snapshot_download(
            repo_id=CODEC_SNAPSHOT["repo_id"],
            revision=CODEC_SNAPSHOT["revision"],
            local_files_only=True,
        )
    )
    root = tmp_path / "checkpoint"
    root.mkdir()
    for path in primary.iterdir():
        if path.is_file():
            (root / path.name).symlink_to(path.resolve())
    (root / "audio_tokenizer").symlink_to(codec.resolve(), target_is_directory=True)
    return root


def processor(root):
    from transformers import DiaProcessor, DiaTokenizer, DiaFeatureExtractor, DacModel

    codec, info = DacModel.from_pretrained(
        root / "audio_tokenizer", dtype="float32", trust_remote_code=False, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    return DiaProcessor(
        DiaFeatureExtractor.from_pretrained(root),
        DiaTokenizer.from_pretrained(root),
        audio_tokenizer=codec.eval(),
    )


def check_tokenizer(root, native_build, tmp_path):
    from transformers import DiaTokenizer

    tokenizer = DiaTokenizer.from_pretrained(root, trust_remote_code=False)
    texts = [
        "[S1] Hello!",
        "[S1] Café café 中文 한국어 K",
        "[S1]  hello  world\n\t[S2] Reply.",
        "<pad> [S1] [S2]",
        "[S1][S2][S1]",
        "[S1] (laughs) Isn't it nice?",
    ]
    inputs = tmp_path / "tokenizer.json"
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    actual = json.loads(
        subprocess.run(
            [str(native_build / "dia_tokenizer"), str(inputs)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    )
    assert actual == [tokenizer.encode(text, add_special_tokens=False) for text in texts]


def read_section(bundle, name):
    """One named section of a bundle (magic, header size, JSON header, then the sections)."""
    with Path(bundle).open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        (size,) = struct.unpack("<Q", built.read(8))
        section = json.loads(built.read(size))["sections"][name]
        built.seek(16 + size + section["offset"])
        return built.read(section["length"])


def teacher_forced(bundle, root, case, expected):
    """Top-1 agreement and mean KL of the bundle's decoder against the upstream logits."""
    import tensorrt as trt
    import torch
    from transformers import DiaTokenizer

    tokenizer = DiaTokenizer.from_pretrained(root)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for name in ("encoder", "decoder"):
        engine = runtime.deserialize_cuda_engine(read_section(bundle, name + ".plan"))
        engines[name] = (engine, engine.create_execution_context())

    def run(name, inputs, engines=engines):
        engine, context = engines[name]
        outputs = {}
        for i in range(engine.num_io_tensors):
            key = engine.get_tensor_name(i)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                outputs[key] = torch.empty(tuple(engine.get_tensor_shape(key)), device="cuda")
        for key, value in {**inputs, **outputs}.items():
            assert context.set_tensor_address(key, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    agree = total = 0
    divergence = 0.0
    for text, ref in zip(case["prompts"], expected):
        ids = tokenizer.encode(text, add_special_tokens=False)
        tokens = torch.zeros(1, 256, dtype=torch.int32, device="cuda")
        tokens[0, : len(ids)] = torch.tensor(ids)
        mask = torch.full((1, 1, 1, 256), -1e30, device="cuda")
        mask[..., : len(ids)] = 0
        memory = run("encoder", dict(input_ids=tokens, text_mask=mask))["encoder_hidden"]
        sequence = torch.full((1, 160, 9), 1025, dtype=torch.int32)
        sequence[0, : len(ref["sequence"])] = torch.tensor(ref["sequence"])
        sequence = sequence.cuda()
        upstream = torch.tensor(ref["logits"], dtype=torch.float64)
        for step in range(len(upstream)):
            last = torch.tensor([DELAYS[-1] + step], dtype=torch.int32, device="cuda")
            logits = (
                run(
                    "decoder",
                    dict(
                        audio_ids=sequence, encoder_hidden=memory, text_mask=mask, last_index=last
                    ),
                )["logits"][0]
                .double()
                .cpu()
            )
            assert torch.isfinite(logits).all()
            for channel in range(9):
                vocab = 1025 if channel == 0 else 1024
                p = torch.log_softmax(upstream[step, channel, :vocab], -1)
                q = torch.log_softmax(logits[channel, :vocab], -1)
                divergence += float((p.exp() * (p - q)).sum())
                agree += int(p.argmax() == q.argmax())
                total += 1
    del engines
    return agree / total, divergence / total


def reference(root, case, tmp_path, logits=False):
    import torch
    from transformers import DiaForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = processor(root)
    p.audio_tokenizer = p.audio_tokenizer.cuda()
    model, info = DiaForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for i, text in enumerate(case["prompts"]):
            inputs = p(text=text, return_tensors="pt").to("cuda")
            generated = model.generate(
                **inputs,
                use_cache=False,
                do_sample=False,
                guidance_scale=1.0,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                max_new_tokens=case["max_new_tokens"],
            )
            audio = p.batch_decode(generated)[0].cpu().numpy().copy()
            # Use the processor's own inverse-delay operation to expose the DAC
            # input alongside its independently decoded waveform.
            indices = p.build_indices(
                bsz=1,
                seq_len=generated.shape[1],
                num_channels=9,
                delay_pattern=model.config.delay_pattern,
                revert=True,
            )
            undelayed = p.apply_audio_delay(
                audio=generated, pad_token_id=-1, bos_token_id=-1, precomputed_idx=indices
            ).transpose(1, 2)
            start = int((generated[0, :, 0] == 1026).sum())
            end = generated.shape[1] - int((generated[0, :, 0] == 1025).sum()) - 1
            codes = undelayed[0, :, start:end].cpu().numpy().copy()
            assert codes.shape[1] > 0 and codes.min() >= 0 and codes.max() < 1024
            assert audio.shape == (codes.shape[1] * 512,) and np.isfinite(audio).all()
            path = tmp_path / f"reference-{i}.f32"
            audio.tofile(path)
            results.append(
                dict(
                    file=str(path),
                    codes=codes.reshape(-1).tolist(),
                    frames=codes.shape[1],
                    samples=len(audio),
                )
            )
            if logits:
                # Upstream teacher-forced logits of every generated step whose tokens the
                # decoder chooses: after the BOS delays, before the EOS flush.
                # the BOS delay mask the native loop applies before every evaluation
                for t in range(DELAYS[-1] + 1):
                    for channel, delay in enumerate(DELAYS):
                        if t <= delay:
                            generated[0, t, channel] = 1026
                sequence = generated[0].int()
                stop = int(((sequence[:, 0] == 1024) | (sequence[:, 0] == 1025)).nonzero()[0])
                output = model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    decoder_input_ids=generated.contiguous(),
                    use_cache=False,
                ).logits
                output = output.reshape(9, sequence.shape[0], -1).transpose(0, 1)
                results[-1]["sequence"] = sequence.cpu().tolist()
                results[-1]["logits"] = output[DELAYS[-1] : stop - 1].float().cpu().tolist()
    del model, p, inputs, generated, undelayed
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.dia.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    exact = "min_teacher_forced_top1" not in case
    assert case["reference_precision"] == "fp32"
    check_stages()
    root = checkpoint(tmp_path)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    targets = ["dia_e2e", "dia_tokenizer"]
    if explicit := os.environ.get("TRTMC_BINARY"):
        binary = Path(explicit).resolve()
    elif native_build != runtime and (runtime / "trtmc").is_file():
        binary = runtime / "trtmc"
    else:
        binary = native_build / "trtmc"
        targets.append("trtmc")
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        command = ["cmake", "--build", str(native_build), "--target", *targets]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
    for exe in (binary, native_build / "dia_tokenizer", native_build / "dia_e2e"):
        assert exe.is_file() and os.access(exe, os.X_OK), exe
    assert case["prompt"] == case["prompts"][0]
    assert resolve_family(load_model_metadata(root))[0] == "dia"
    assert (runtime / "libtrtmc_model_dia.so").is_file()
    check_tokenizer(root, native_build, tmp_path)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(
            model_dir=str(root),
            hf_id=MANIFEST["hf_id"],
            hf_revision=MANIFEST["hf_revision"],
            codec_hf_id=CODEC_SNAPSHOT["repo_id"],
            codec_hf_revision=CODEC_SNAPSHOT["revision"],
        ),
    )
    with evidence_stage("reference"):
        expected = reference(root, case, tmp_path, logits=not exact)
    assert expected[0]["codes"] == expected[-1]["codes"]
    np.testing.assert_array_equal(
        np.fromfile(expected[0]["file"], np.float32), np.fromfile(expected[-1]["file"], np.float32)
    )
    record_evidence(
        "reference",
        [{k: v for k, v in r.items() if k not in ("sequence", "logits")} for r in expected],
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
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
    if not exact:
        with evidence_stage("teacher_forced"):
            top1, kl = teacher_forced(bundle, root, case, expected)
            print(f"dia {case_name}: teacher-forced top-1 agreement {top1:.4f}, KL {kl:.4g}")
            record_evidence("teacher_forced", dict(top1=top1, kl=kl))
        assert top1 >= case["min_teacher_forced_top1"]
        assert kl <= case["max_teacher_forced_kl"]
    requests = [
        dict(prompt=text, max_new_tokens=case["max_new_tokens"], seed=361)
        for text in case["prompts"]
    ]
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [
            str(native_build / "dia_e2e"),
            str(bundle),
            str(runtime),
            str(inputs),
            str(tmp_path),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected)
    observed = []
    for item, ref in zip(actual, expected):
        assert item["sample_rate"] == 44100 and item["channels"] == 1
        values = np.fromfile(tmp_path / item["file"], np.float32)
        assert len(values) == item["samples"] == item["frames"] * 512
        assert np.isfinite(values).all()
        if exact:
            assert item["codes"] == ref["codes"] and item["frames"] == ref["frames"]
            assert len(values) == ref["samples"]
            np.testing.assert_allclose(
                values,
                np.fromfile(ref["file"], np.float32),
                atol=case["waveform_atol"],
                rtol=case["waveform_rtol"],
            )
        else:
            assert 0 < item["frames"] <= case["max_new_tokens"]
            assert all(0 <= code < 1024 for code in item["codes"])
        observed.append(values)
    assert actual[0]["codes"] == actual[-1]["codes"]
    np.testing.assert_array_equal(observed[0], observed[-1])
    with evidence_stage("cli"):
        output = tmp_path / "speech.wav"
        command = [
            str(binary),
            "generate-audio",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
            "--output",
            str(output),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        metadata = json.loads(result.stdout.strip().splitlines()[-1])
        assert metadata["sample_rate"] == 44100
        import soundfile as sf

        info = sf.info(output)
        assert info.samplerate == 44100 and info.channels == 1 and info.subtype == "FLOAT"
        pcm, rate = sf.read(output, dtype="float32")
        assert rate == 44100
        if exact:
            expected_pcm = np.fromfile(expected[0]["file"], np.float32)
            np.testing.assert_allclose(
                pcm, expected_pcm, atol=case["waveform_atol"], rtol=case["waveform_rtol"]
            )
        else:  # the same engines as the native request
            np.testing.assert_array_equal(pcm, observed[0])
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned native speech codes and waveform qualification."""

import gc
from filecmp import cmp
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/higgs-tts-2-3b-base.json").read_text())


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
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"higgs_audio_v2", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Higgs TTS E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint(tmp_path):
    from huggingface_hub import snapshot_download

    pinned = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    primary = Path(os.environ.get("TRTMC_HIGGS_AUDIO_V2_MODEL_DIR") or pinned)
    assets = sorted(
        source
        for source in pinned.iterdir()
        if source.is_file() and source.suffix in {".json", ".jinja", ".safetensors"}
    )
    for expected in assets:
        selected = primary / expected.name
        assert selected.is_file(), f"Higgs checkpoint is missing {selected.name}"
        assert selected.samefile(expected) or cmp(selected, expected, shallow=False), (
            f"Higgs checkpoint differs from the pinned revision: {selected.name}"
        )
    (codec_snapshot,) = MANIFEST["hf_dependencies"]
    tokenizer = Path(snapshot_download(local_files_only=True, **codec_snapshot))
    root = tmp_path / "checkpoint"
    root.mkdir()
    codec_dir = root / "audio_tokenizer"
    for expected in assets:
        source = primary / expected.name
        (root / source.name).symlink_to(source.resolve())
    codec_dir.symlink_to(tokenizer.resolve(), target_is_directory=True)
    return root


def conversation(prompt):
    return [
        dict(role="system", content="Generate audio following instruction."),
        dict(role="user", content=prompt),
    ]


def check_inputs(root, native_build, tmp_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    prompts = [
        "Hello, this is a test.",
        "",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "I don't know .",
        "<|eot_id|> test",
        "a\u00a0\u2003",
        "\u001c text \u001f",
        "<|reserved_special_token_6|>",
        "123456789",
        "?!\n",
    ]
    ids = [tokenizer.encode(t, add_special_tokens=False) for t in prompts]
    model = tmp_path / "tokenizer.json"
    model.write_text(tokenizer.backend_tokenizer.to_str())
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps(dict(prompts=prompts, decode=ids), ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "higgs_audio_v2_tokenizer"), str(model), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, prompt in enumerate(prompts):
        expected = tokenizer.apply_chat_template(
            conversation(prompt), tokenize=True, add_generation_prompt=True
        )
        assert expected["attention_mask"] == [1] * len(expected["input_ids"])
        assert actual["ids"][i] == expected["input_ids"]
        assert actual["decoded"][i] == tokenizer.decode(ids[i], skip_special_tokens=True)


def reference(root, case, with_logits=False):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from safetensors.numpy import load_file
    from transformers import (
        HiggsAudioV2ForConditionalGeneration,
        HiggsAudioV2TokenizerModel,
        HiggsAudioV2Processor,
        AutoTokenizer,
        DacFeatureExtractor,
    )

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = HiggsAudioV2ForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        use_text_head=True,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    raw = load_file(str(root / "model.safetensors"))
    state = model.state_dict()
    assert raw.keys() == state.keys()
    for name, value in raw.items():
        np.testing.assert_array_equal(value.astype(np.float32), state[name].detach().numpy())
    del raw, state
    codec, info = HiggsAudioV2TokenizerModel.from_pretrained(
        root / "audio_tokenizer",
        dtype=torch.float32,
        trust_remote_code=False,
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    raw = load_file(str(root / "audio_tokenizer/model.safetensors"))
    state = codec.state_dict()
    assert set(raw) - state.keys() <= {"semantic_model.masked_spec_embed"}
    assert state.keys() <= raw.keys()
    for name, value in state.items():
        np.testing.assert_array_equal(raw[name].astype(np.float32), value.detach().numpy())
    del raw, state
    pc = json.loads((root / "processor_config.json").read_text())
    processor = HiggsAudioV2Processor(
        DacFeatureExtractor.from_dict(pc["feature_extractor"]),
        AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False),
        codec,
        chat_template=(root / "chat_template.jinja").read_text(),
    )
    model = model.cuda().eval()
    codec = codec.cuda().eval()
    results = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for prompt in case["prompts"]:
            text = processor.tokenizer.apply_chat_template(
                conversation(prompt), tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=text, add_special_tokens=False, return_tensors="pt").to("cuda")
            output = model.generate(
                **inputs,
                max_new_tokens=case["max_new_tokens"],
                do_sample=False,
                use_cache=True,
                ras_win_len=case["ras_win_len"],
                ras_win_max_num_repeat=case["ras_win_max_num_repeat"],
                return_dict_in_generate=True,
                output_logits=with_logits,
            )
            raw = output.audio_sequences
            wave = processor.batch_decode(raw)[0].numpy().astype(np.float32)
            start = (raw == 1024).all(-1).nonzero()[-1, -1].item()
            sequence = raw[:, start:]
            eos = (sequence == 1025).all(-1).nonzero()
            end = eos[:, 1].min().item() if len(eos) else sequence.shape[1]
            codes = (
                processor.revert_delay_pattern(sequence[0, 1:end])
                .clip(0, 1023)
                .transpose(0, 1)
                .cpu()
                .numpy()
            )
            assert wave.shape == (codes.shape[1] * 960,)
            result = dict(samples=wave, codes=codes.reshape(-1).tolist(), frames=codes.shape[1])
            if with_logits:
                result.update(
                    prompt_ids=inputs["input_ids"][0].tolist(),
                    steps=output.audio_sequences[0].cpu().numpy().tolist(),
                    logits=torch.stack([step[0] for step in output.logits])
                    .reshape(len(output.logits), 8, 1026)
                    .float()
                    .cpu()
                    .numpy(),
                )
            results.append(result)
    del model, codec, processor, inputs, output, raw, sequence, codes
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.higgs_audio_v2.tests.math_check import check_stages
    from families.higgs_audio_v2.tests.teacher_forced import compare, decoder_logits, read_section
    import soundfile as sf

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    exact = case["exact_tokens"]
    assert MANIFEST["hf_dependencies"] == [
        dict(
            repo_id="bosonai/higgs-audio-v2-tokenizer",
            revision="815a03f1b57dcb5ae918db415f22cd0c8a6f0f54",
        )
    ]
    check_stages()
    root, runtime = checkpoint(tmp_path), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "higgs_audio_v2_e2e",
        "higgs_audio_v2_tokenizer",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert resolve_family(load_model_metadata(root))[0] == "higgs_audio_v2"
    check_inputs(root, native_build, tmp_path)
    record_evidence("inputs", dict(manifest=MANIFEST, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, case, with_logits=not exact)
    assert expected[0]["codes"] == expected[-1]["codes"]
    np.testing.assert_array_equal(expected[0]["samples"], expected[-1]["samples"])
    assert expected[0]["codes"] != expected[1]["codes"]
    record_evidence(
        "reference",
        [dict(codes=x["codes"], frames=x["frames"], samples=len(x["samples"])) for x in expected],
    )
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                case.get("precision", MANIFEST["precision"]),
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                quantization=case.get("quantization"),
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(
        json.dumps(
            [dict(prompt=p, max_new_tokens=case["max_new_tokens"], seed=0) for p in case["prompts"]]
        )
    )
    with evidence_stage("native"):
        command = [
            str(native_build / "higgs_audio_v2_e2e"),
            str(bundle),
            str(runtime),
            str(inputs),
            str(tmp_path),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=1200)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected) == len(case["prompts"])
    for output, ref in zip(actual, expected, strict=True):
        assert output["sample_rate"] == 24000 and output["channels"] == 1
        wave = np.fromfile(tmp_path / output["file"], np.float32)
        if not exact:
            # Greedy speech codes of a 16-bit or quantized decoder drift from the float32 codes:
            # check the native audio is complete and gate the decoder on teacher-forced logits.
            assert 1 <= output["frames"] <= case["max_new_tokens"]
            assert output["samples"] == output["frames"] * 960 == wave.size
            assert np.isfinite(wave).all() and np.abs(wave).max() > 0
            continue
        assert output["codes"] == ref["codes"] and output["frames"] == ref["frames"]
        assert output["samples"] == len(ref["samples"])
        np.testing.assert_allclose(
            wave, ref["samples"], atol=case["waveform_atol"], rtol=case["waveform_rtol"]
        )
    if not exact:
        with evidence_stage("teacher_forced"):
            plan = read_section(bundle, "decoder.plan")
            scores = []
            for ref in expected:
                logits = decoder_logits(plan, ref["prompt_ids"], ref["steps"])
                scores.append(compare(ref["logits"], logits, ref["steps"]))
            kl = float(np.mean([score["kl_mean"] for score in scores]))
            top1 = float(np.mean([score["top1"] for score in scores]))
            record_evidence("teacher_forced", dict(scores=scores, kl_mean=kl, top1=top1))
        assert kl <= case["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
        assert top1 >= case["teacher_forced_top1_min"], {"teacher_forced_top1": top1}
    np.testing.assert_array_equal(
        np.fromfile(tmp_path / actual[0]["file"], np.float32),
        np.fromfile(tmp_path / actual[-1]["file"], np.float32),
    )
    destination = tmp_path / "cli.wav"
    with evidence_stage("cli"):
        command = [
            str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
            "generate-audio",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
            "--output",
            str(destination),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        wave, rate = sf.read(destination, dtype="float32")
        target = (
            expected[0]["samples"]
            if exact
            else np.fromfile(tmp_path / actual[0]["file"], np.float32)
        )
        assert rate == 24000 and wave.shape == target.shape
        np.testing.assert_allclose(
            wave, target, atol=case["waveform_atol"] + 1 / 32768, rtol=case["waveform_rtol"]
        )
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)

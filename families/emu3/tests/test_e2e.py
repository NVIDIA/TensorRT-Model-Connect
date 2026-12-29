# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Emu3 checkpoint through the native abstract multimodal Task.

Oracles: every case requires the bundle's VQ image codes to equal the FP32
Transformers model's (the VQ encoder is FP32 in every precision). A case without
``logit_margin`` (FP32 bundle) must also generate exactly the FP32 Transformers
model's greedy tokens and text. A case with ``logit_margin`` (bf16 and FP8 bundles, whose
rounding can flip a near tie) passes when every native token is within that
margin of the FP32 model's largest logit given the same image and the bundle's own
earlier tokens, and the text engine's teacher-forced KL divergence from the FP32
model on the FP32 greedy tokens stays below ``teacher_forced_kl_mean``.
"""

import gc
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text())
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
# Every manifest builds the same pinned checkpoint, at its own precision and quantization.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS.values()}) == 1
MANIFEST = MANIFESTS["emu3-chat-hf"]
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}


def _variant(manifest):
    return manifest["precision"], manifest.get("quantization") or "none"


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
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    parameters = []
    for name, manifest in OWNER.items():
        case = {"name": name}
        if variant is not None and _variant(manifest) != variant:
            continue
        if models and not models.intersection({"emu3", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Emu3 E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_EMU3_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures():
    from PIL import Image

    image = np.asarray(
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((512, 512))
    ).copy()
    y, x = np.meshgrid(np.arange(512), np.arange(512), indexing="ij")
    checker = np.stack(
        [((x // 19 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], -1
    ).astype(np.uint8)
    return [image, checker, image.copy(), image.copy()]


def formatted_prompt(processor, prompt):
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        add_generation_prompt=True,
        tokenize=False,
    )


def check_inputs(root, native_build, tmp_path, processor, images):
    from PIL import Image

    prompts = [
        "Describe this image.",
        "",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "I don't know .",
        "<s> hi </s>",
        "<unk> <end_of_utterance>",
        "▁ hello",
        "<fake_token_around_image>hello",
        "x<fake_token_around_image>hello",
        "<fake_token_around_image><fake_token_around_image>中文",
    ]
    ids = [processor.tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    model = tmp_path / "tokenizer.json"
    model.write_text(processor.tokenizer.backend_tokenizer.to_str())
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps({"prompts": prompts, "decode": ids}, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "emu3_tokenizer"), str(model), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, prompt in enumerate(prompts):
        expected = processor(
            text=formatted_prompt(processor, prompt),
            images=Image.fromarray(images[0]),
            return_tensors="np",
        )["input_ids"][0].tolist()
        assert actual["ids"][i] == expected
        assert actual["decoded"][i] == processor.tokenizer.decode(ids[i], skip_special_tokens=True)
    rng = np.random.default_rng(411)
    for i, image in enumerate(images[:2] + [rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)]):
        source, destination = tmp_path / f"pre-input-{i}.f32", tmp_path / f"pre-output-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [
                str(native_build / "emu3_preprocess"),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        expected = processor.image_processor(images=Image.fromarray(image), return_tensors="np")[
            "pixel_values"
        ]
        actual = np.fromfile(destination, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def reference(root, images, case, processor, native=None):
    """FP32 greedy tokens and VQ codes of every request; with ``native`` token lists, also
    the request's text-engine token IDs, the FP32 logits along the greedy tokens and the
    greedy logit gaps of the native tokens."""
    import torch
    from PIL import Image
    from transformers import Emu3ForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = Emu3ForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    from families.emu3.model import load_weights

    raw = load_weights(root)
    state = model.state_dict()
    assert raw.keys() == state.keys()
    for name, value in raw.items():
        np.testing.assert_array_equal(value.astype(np.float32), state[name].detach().numpy())
    del raw, state
    model = model.cuda().eval()
    results, codes, gaps, teacher = [], [], [], []
    from torch.nn.attention import sdpa_kernel, SDPBackend

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        prompts = [case["test_prompt"], *case["additional_prompts"]]
        for i, (image, prompt) in enumerate(zip(images, prompts)):
            inputs = processor(
                images=Image.fromarray(image),
                text=formatted_prompt(processor, prompt),
                return_tensors="pt",
            ).to("cuda")
            # Reuse the upstream connector output while recomputing the causal
            # text prefix. No reference model math or generation policy changes.
            features = model.model.get_image_features(inputs.pixel_values, inputs.image_sizes)
            codes.append(features.image_tokens[0].cpu().flatten().tolist())
            output = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                mm_encoder_outputs={"image": features},
                use_cache=False,
                do_sample=False,
                max_new_tokens=case["max_new_tokens"],
                output_logits=native is not None,
                return_dict_in_generate=True,
            )
            generated = output.sequences[0, inputs.input_ids.shape[1] :].tolist()
            results.append(
                dict(
                    token_ids=generated,
                    text=processor.tokenizer.decode(generated, skip_special_tokens=True),
                )
            )
            if native is not None:
                # The text engine's prompt: image placeholders replaced by the image tokens.
                ids = inputs.input_ids[0].clone()
                mask = ids == model.config.image_token_id
                tokens = model.model.get_image_tokens(inputs.pixel_values, inputs.image_sizes)
                assert int(mask.sum()) == tokens.numel()
                ids[mask] = tokens.to(ids.dtype)
                logits = torch.stack(output.logits)[:, 0].float().cpu().numpy()
                teacher.append(dict(prompt=ids.tolist(), logits=logits))
                gaps.append(native_gaps(model, ids, native[i]))
    del model, inputs, output, features
    gc.collect()
    torch.cuda.empty_cache()
    return results, codes, gaps, teacher


def native_gaps(model, ids, tokens):
    """Per native token: the FP32 model's largest logit minus that token's logit, given the
    same text-engine prompt and the native earlier tokens."""
    import torch

    # The last native token is never fed back.
    extra = torch.tensor(tokens[:-1], dtype=ids.dtype, device=ids.device)
    full = torch.cat([ids, extra])[None]
    logits = model(input_ids=full, use_cache=False).logits[0, len(ids) - 1 :].float()
    chosen = logits.gather(1, torch.tensor(tokens, device=logits.device)[:, None])[:, 0]
    return (logits.max(1).values - chosen).tolist()


def teacher_forced_kl(bundle, expected, teacher):
    """Mean KL divergence of the text engine from the FP32 model along the FP32 greedy tokens."""
    import torch
    from families.emu3.tests.trt_check import Plan, bundle_plan

    text = Plan(bundle_plan(bundle, "text.plan"))
    capacity = MANIFEST["max_sequence_length"]
    divergences = []
    for item, wanted in zip(expected, teacher, strict=True):
        for step, logits in enumerate(wanted["logits"]):
            ids = wanted["prompt"] + item["token_ids"][:step]
            padded = torch.zeros((1, capacity), dtype=torch.int32)
            padded[0, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
            engine = text(
                {"input_ids": padded, "last_index": torch.tensor([len(ids) - 1], dtype=torch.int32)}
            )["logits"].reshape(-1)
            assert torch.isfinite(engine).all()
            p = torch.log_softmax(torch.from_numpy(logits), 0)
            q = torch.log_softmax(engine, 0)
            divergences.append(float((p.exp() * (p - q)).sum()))
    del text
    return float(np.mean(divergences)), len(divergences)


def _native_helpers(native_build):
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        command = ["cmake", "--build", str(native_build), "--target", "test_emu3_sdk_cpp"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
    for name in ("emu3_tokenizer", "emu3_preprocess", "emu3_vq", "test_emu3_sdk_cpp"):
        helper = native_build / name
        assert helper.is_file() and os.access(helper, os.X_OK), (
            f"missing native executable: {helper}"
        )


def _check_case(case_name, tmp_path):
    from PIL import Image
    from transformers import Emu3Processor
    from families.emu3.tests.math_check import check_stages

    manifest = OWNER[case_name]
    case = next(c for c in manifest["testcases"] if c["name"] == case_name)
    exact = "logit_margin" not in case
    assert case["reference_precision"] == "fp32"
    assert exact == (_variant(manifest) == ("fp32", "none"))
    check_stages()
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "emu3"
    assert (runtime / "libtrtmc_model_emu3.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve()
    _native_helpers(native_build)
    processor = Emu3Processor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    images = fixtures()
    recorded = Path(__file__).parent / case["test_image"]
    with Image.open(recorded) as checker:
        np.testing.assert_array_equal(np.asarray(checker.convert("RGB")), images[1])
    check_inputs(root, native_build, tmp_path, processor, images)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
            "quantization": manifest.get("quantization"),
        },
    )
    assert case["exact_vq_codes"] and case["exact_tokens"] == exact
    if exact:
        with evidence_stage("reference"):
            expected, expected_codes, _, _ = reference(root, images, case, processor)
        assert expected[0] == expected[-1]
        assert expected_codes[0] == expected_codes[-1] and expected_codes[0] != expected_codes[1]
        record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
                quantization=manifest.get("quantization"),
            )
        )
    requests = []
    for i, (image, prompt) in enumerate(
        zip(images, [case["test_prompt"], *case["additional_prompts"]])
    ):
        path = tmp_path / f"input-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(path)
        requests.append(
            dict(
                file=str(path),
                height=image.shape[0],
                width=image.shape[1],
                prompt=prompt,
                max_new_tokens=case["max_new_tokens"],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "test_emu3_sdk_cpp"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=1800)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    if exact:
        assert actual == expected
    else:
        with evidence_stage("reference"):
            expected, expected_codes, gaps, teacher = reference(
                root, images, case, processor, [item["token_ids"] for item in actual]
            )
        assert expected_codes[0] == expected_codes[-1] and expected_codes[0] != expected_codes[1]
        record_evidence("reference", expected)
        with evidence_stage("engine_compare"):
            kl, positions = teacher_forced_kl(bundle, expected, teacher)
        print(f"{case_name}: teacher-forced KL {kl:.4g} over {positions} positions")
        _near_greedy(tmp_path, processor, actual, requests, gaps, kl, case)
    with evidence_stage("vq_codes"):
        command = [str(native_build / "emu3_vq"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual_codes = json.loads(result.stdout.strip().splitlines()[-1])
        assert actual_codes == expected_codes
        record_evidence("commands", {"argv": command})
    path = tmp_path / "image.png"
    Image.fromarray(images[0]).save(path)
    with evidence_stage("cli"):
        command = [
            os.environ["TRTMC_BINARY"],
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(path),
            "--prompt",
            case["test_prompt"],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        # The CLI runs the same bundle as the first native request.
        wanted = expected[0] if exact else actual[0]
        assert cli["text"] == wanted["text"] and cli["token_ids"] == wanted["token_ids"]
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)


def _near_greedy(tmp_path, processor, actual, requests, gaps, kl, case):
    """A bf16 or FP8 bundle: every native token near the FP32 greedy choice and teacher-forced
    logits close to the FP32 model."""
    eos = processor.tokenizer.eos_token_id
    largest = max(max(values) for values in gaps)
    checks = {
        "greedy_logit_gap": (largest, "<=", case["logit_margin"]),
        "teacher_forced_kl_mean": (kl, "<=", case["teacher_forced_kl_mean"]),
    }
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps({"logit_gaps": gaps, "teacher_forced_kl_mean": kl}))
    actual_path = tmp_path / "native.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False))
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers FP32 logits on the native tokens",
            "scope": "independent_reference",
            "enforced": True,
            "native": actual_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": name.replace("_", " "),
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": operator,
                    "expected": bound,
                    "passed": value <= bound if operator == "<=" else value >= bound,
                }
                for name, (value, operator, bound) in checks.items()
            ],
        },
    )
    print(f"{case['name']}: largest greedy logit gap {largest:.4g}, teacher-forced KL {kl:.4g}")
    for name, (value, operator, bound) in checks.items():
        assert value <= bound if operator == "<=" else value >= bound, (
            f"{name} {value:.4g} not {operator} {bound}"
        )
    for item, request in zip(actual, requests, strict=True):
        ids = item["token_ids"]
        assert ids and (len(ids) == request["max_new_tokens"] or ids[-1] == eos)
        assert item["text"] == processor.tokenizer.decode(ids, skip_special_tokens=True)
    assert actual[0] == actual[-1]


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_official_checkpoint_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="bf16")
def test_official_checkpoint_bf16_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
def test_official_checkpoint_fp8_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned KOSMOS-2 checkpoint through the native abstract multimodal Task."""

import gc
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

MANIFEST = json.loads((Path(__file__).parent / "manifests/kosmos-2-patch14-224.json").read_text())


def pytest_generate_tests(metafunc):
    import pytest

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
        if models and not models.intersection({"kosmos2", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select KOSMOS-2 E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_KOSMOS2_MODEL_DIR"):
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
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB")
    ).copy()
    y, x = np.meshgrid(np.arange(357), np.arange(511), indexing="ij")
    checker = np.stack(
        [((x // 29 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], axis=2
    ).astype(np.uint8)
    return [image, checker, image.copy(), image.copy()]


def check_tokenizer(root, runtime, tmp_path, processor):
    from families.kosmos2.model import tokenizer_models

    prompts = [
        "An image of",
        "<grounding>An image of",
        "<grounding> Describe this image in detail:",
        "  hello  world  ",
        "",
        "Café café 中文 한국어 K",
        "<phrase>a dog</phrase>",
        "x<grounding>y",
        "＜grounding＞ a dog",
        "Hello\nworld\t!",
        "I don't know .",
        "<s> hi </s>",
        "<mask> <unk> <pad>",
        "▁ hello",
        "a▁b",
        "<patch_index_12> ?",
    ]
    description = json.loads((root / "tokenizer.json").read_text())
    normalizer, encoder = tokenizer_models(root, description)
    (tmp_path / "normalizer.model").write_bytes(normalizer)
    (tmp_path / "encoder.model").write_bytes(encoder)
    decode_ids = [processor.tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps({"prompts": prompts, "decode": decode_ids}, ensure_ascii=False))
    result = subprocess.run(
        [
            str(runtime / "kosmos2_tokenizer"),
            str(tmp_path / "normalizer.model"),
            str(tmp_path / "encoder.model"),
            str(root / "tokenizer.json"),
            str(inputs),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, text in enumerate(prompts):
        expected = processor(
            text=text, images=np.zeros((224, 224, 3), dtype=np.uint8), return_tensors="np"
        )["input_ids"][0].tolist()
        assert actual["ids"][i] == expected
        assert actual["decoded"][i] == processor.tokenizer.decode(
            decode_ids[i], skip_special_tokens=True, clean_up_tokenization_spaces=True
        )


def check_preprocessing(images, runtime, tmp_path, processor):
    rng = np.random.default_rng(435)
    images = images[:2] + [
        rng.integers(0, 256, (721, 179, 3), dtype=np.uint8),
        rng.integers(0, 256, (81, 513, 3), dtype=np.uint8),
    ]
    for i, image in enumerate(images):
        source, destination = tmp_path / f"pre-input-{i}.f32", tmp_path / f"pre-output-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [
                str(runtime / "kosmos2_preprocess"),
                str(source),
                *map(str, image.shape[:2]),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        expected = processor.image_processor(images=image, return_tensors="np")["pixel_values"]
        actual = np.fromfile(destination, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def reference(root, images, case, processor):
    import torch
    from transformers import Kosmos2ForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = Kosmos2ForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    results = []
    for image, prompt in zip(images, case["prompts"]):
        inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")
        ids, image_mask = inputs.input_ids, inputs.image_embeds_position_mask
        generated = []
        embeds = None
        for step in range(case["max_new_tokens"]):
            with torch.inference_mode():
                output = model(
                    input_ids=ids,
                    pixel_values=inputs.pixel_values if embeds is None else None,
                    image_embeds=embeds,
                    image_embeds_position_mask=image_mask,
                    attention_mask=torch.ones_like(ids),
                    use_cache=False,
                )
            embeds = output.image_embeds
            token = int(output.logits[0, -1].argmax())
            generated.append(token)
            if token == 2:
                break
            ids = torch.cat([ids, torch.tensor([[token]], device="cuda")], dim=1)
            image_mask = torch.cat(
                [image_mask, torch.zeros(1, 1, device="cuda", dtype=image_mask.dtype)], dim=1
            )
        results.append(
            {
                "token_ids": generated,
                "text": processor.tokenizer.decode(
                    generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
                ),
            }
        )
    del model, output, inputs, ids, embeds
    gc.collect()
    torch.cuda.empty_cache()
    return results


def _run_reference(model_dir, native_build, work, case_name):
    from tools.ci.environment import prepared_python
    from tools.e2e_evidence import record_evidence

    repository = Path(__file__).resolve().parents[3]
    python = prepared_python(repository, "kosmos2", dict(os.environ))
    work.mkdir()
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (repository / "core/builder", repository)
    )
    command = [str(python), "-m", "families.kosmos2.tests.test_e2e",
               str(model_dir), str(native_build), str(work), case_name]
    record_evidence("commands", {"argv": command})
    subprocess.run(command, check=True, env=environment, cwd=repository, timeout=1800)
    record_evidence("reference_environment", json.loads((work / "environment.json").read_text()))
    return json.loads((work / "reference.json").read_text())


def test_official_checkpoint_e2e(case_name, tmp_path):
    from tools.e2e_evidence import evidence_stage, record_evidence

    from PIL import Image
    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "kosmos2"
    assert (runtime / "libtrtmc_model_kosmos2.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = [
        "cmake", "--build", str(native_build), "--target",
        "kosmos2_tokenizer", "kosmos2_preprocess", "kosmos2_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    images = fixtures()
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    checkpoint_evidence = {"model_dir": str(root), "source": "local_override"}
    if not os.environ.get("TRTMC_KOSMOS2_MODEL_DIR"):
        checkpoint_evidence.update(
            source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint_evidence)
    with evidence_stage("reference"):
        expected = _run_reference(root, native_build, tmp_path / "reference", case_name)
    assert expected[0] == expected[-1] and expected[0]["token_ids"] != expected[1]["token_ids"]
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                image_height=MANIFEST["image_height"],
                image_width=MANIFEST["image_width"],
            )
        )
    requests = []
    for i, (image, prompt) in enumerate(zip(images, case["prompts"])):
        path = tmp_path / f"input-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(path)
        requests.append(
            {
                "file": str(path),
                "height": image.shape[0],
                "width": image.shape[1],
                "prompt": prompt,
                "max_new_tokens": case["max_new_tokens"],
            }
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "kosmos2_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    assert actual == expected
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
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == expected[0]["text"] and cli["token_ids"] == expected[0]["token_ids"]
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)



if __name__ == "__main__":
    import transformers

    model_dir, native_build, work = map(Path, sys.argv[1:4])
    case = next(item for item in MANIFEST["testcases"] if item["name"] == sys.argv[4])
    from transformers import CLIPImageProcessor, Kosmos2Processor, PreTrainedTokenizerFast
    from families.kosmos2.tests.math_check import check_stages

    assert transformers.__version__ == "5.3.0"
    check_stages(work)
    # Transformers 5.3 reconstructs the XLM-R frontend with an additional
    # whitespace split. Use the tokenizer serialized by the checkpoint.
    tokenizer_config = json.loads((model_dir / "tokenizer_config.json").read_text())
    special = ("bos_token", "eos_token", "pad_token", "unk_token", "cls_token", "sep_token", "mask_token")
    processor = Kosmos2Processor(
        image_processor=CLIPImageProcessor.from_pretrained(model_dir),
        tokenizer=PreTrainedTokenizerFast(
            tokenizer_file=str(model_dir / "tokenizer.json"),
            **{key: tokenizer_config[key] for key in special},
        ),
    )
    images = fixtures()
    check_tokenizer(model_dir, native_build, work, processor)
    check_preprocessing(images, native_build, work, processor)
    expected = reference(model_dir, images, case, processor)
    (work / "reference.json").write_text(json.dumps(expected))
    (work / "environment.json").write_text(
        json.dumps({"python": sys.executable, "transformers": transformers.__version__})
    )

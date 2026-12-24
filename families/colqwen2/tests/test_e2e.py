# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned ColQwen2 checkpoint through the native abstract multimodal Task."""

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

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
MANIFEST = MANIFESTS[0]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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
    for manifest, case in CASES.values():
        if models and not models.intersection({"colqwen2", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select ColQwen2 E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_COLQWEN2_MODEL_DIR"):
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
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((224, 224))
    ).copy()
    y, x = np.meshgrid(np.arange(224), np.arange(224), indexing="ij")
    checker = np.stack(
        [((x // 17 + y // 17) % 2) * 220 + 16, (x * 3) % 256, (y * 5) % 256], -1
    ).astype(np.uint8)
    return ["What is shown in the picture?", "Café café 中文 한국어 K"], [image, checker]


def check_inputs(root, native_build, tmp_path, processor, queries, images):
    from PIL import Image

    prompts = queries + [
        " hello  world ",
        "Hello\nworld\t!",
        "I don't know .",
        "123456789",
        "<|im_start|>user",
        "é é Å Å",
    ]
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(processor.tokenizer.backend_tokenizer.to_str())
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps(dict(queries=prompts), ensure_ascii=False))
    p = subprocess.run(
        [str(native_build / "colqwen2_tokenizer"), str(tokenizer), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(p.stdout)
    for q, ids in zip(prompts, actual["queries"]):
        assert ids == processor(text=[q], return_tensors="pt").input_ids[0].tolist()
    assert (
        actual["document"]
        == processor(images=[Image.fromarray(images[0])], return_tensors="pt").input_ids[0].tolist()
    )
    for i, image in enumerate(images):
        source = tmp_path / f"pre-{i}.f32"
        destination = tmp_path / f"patches-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [str(native_build / "colqwen2_preprocess"), str(source), str(destination)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        expected = processor(
            images=[Image.fromarray(image)], return_tensors="pt"
        ).pixel_values.numpy()
        actual = np.fromfile(destination, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)


def reference(root, processor, queries, images):
    import torch
    from PIL import Image
    from transformers import ColQwen2ForRetrieval
    from families.colqwen2.model import load_weights

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = ColQwen2ForRetrieval.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert (
        not info["missing_keys"]
        and not info["mismatched_keys"]
        and not info["error_msgs"]
        and not info["unexpected_keys"]
    )
    weights = load_weights(root)
    state = model.state_dict()
    assert weights.keys() == state.keys()
    for name, value in weights.items():
        np.testing.assert_array_equal(value.astype(np.float32), state[name].detach().numpy())
    del weights, state
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for item in [*queries, *images, images[0], queries[0]]:
            inputs = (
                processor(text=[item], return_tensors="pt")
                if isinstance(item, str)
                else processor(images=[Image.fromarray(item)], return_tensors="pt")
            )
            output = model(**inputs.to("cuda"), use_cache=False).embeddings[0].cpu().numpy()
            assert output.shape[1] == 128 and np.isfinite(output).all()
            np.testing.assert_allclose(np.linalg.norm(output, axis=1), 1, atol=1e-5, rtol=0)
            results.append(
                dict(data=output.reshape(-1).tolist(), num_vectors=output.shape[0], dim=128)
            )
    del model, inputs, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def compare(actual, expected, case, query):
    assert (
        actual["num_vectors"] == expected["num_vectors"] and actual["dim"] == expected["dim"] == 128
    )
    if "min_query_cosine" not in case:
        np.testing.assert_allclose(
            actual["data"],
            expected["data"],
            atol=case["embedding_atol"],
            rtol=case["embedding_rtol"],
        )
        return
    # Reduced-precision builds bound the mean direction error of the token vectors. Documents
    # get a lower bound: the BF16 vision tower alone moves some image tokens.
    a, b = [
        np.asarray(r["data"], np.float32).reshape(r["num_vectors"], r["dim"])
        for r in (actual, expected)
    ]
    assert np.isfinite(a).all()
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    bound = case["min_query_cosine" if query else "min_document_cosine"]
    assert cosine.mean() >= bound, (cosine.mean(), bound)


def scores(results):
    queries = [
        np.asarray(r["data"], np.float32).reshape(r["num_vectors"], r["dim"]) for r in results[:2]
    ]
    documents = [
        np.asarray(r["data"], np.float32).reshape(r["num_vectors"], r["dim"]) for r in results[2:4]
    ]
    return [[(q @ d.T).max(1).sum() for d in documents] for q in queries]


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import ColQwen2Processor
    from families.colqwen2.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    check_stages()
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "colqwen2_e2e",
        "colqwen2_preprocess",
        "colqwen2_tokenizer",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert resolve_family(load_model_metadata(root))[0] == "colqwen2"
    assert (runtime / "libtrtmc_model_colqwen2.so").is_file()
    processor = ColQwen2Processor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    queries, images = fixtures()
    check_inputs(root, native_build, tmp_path, processor, queries, images)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, processor, queries, images)
    assert expected[0] == expected[-1] and expected[2] == expected[4]
    assert expected[2]["data"] != expected[3]["data"]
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
    requests = [dict(query=q) for q in queries]
    for i, image in enumerate([*images, images[0]]):
        p = tmp_path / f"image-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(p)
        requests.append(dict(file=str(p)))
    requests.append(dict(query=queries[0]))
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "colqwen2_e2e"), str(bundle), str(runtime), str(inputs)]
        p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(p.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected)
    kinds = [True] * len(queries) + [False] * (len(images) + 1) + [True]
    for a, b, query in zip(actual, expected, kinds):
        compare(a, b, case, query)
    assert actual[0] == actual[-1] and actual[2] == actual[4]
    np.testing.assert_allclose(
        scores(actual), scores(expected), atol=case["score_atol"], rtol=case["score_rtol"]
    )
    image = tmp_path / "image.png"
    Image.fromarray(images[0]).save(image)
    with evidence_stage("cli"):
        for options, index in [(["--query", queries[0]], 0), (["--image", str(image)], 2)]:
            command = [
                str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
                "retrieve-embeddings",
                str(bundle),
                "--runtime-root",
                str(runtime),
                *options,
            ]
            p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
            compare(
                json.loads(p.stdout.strip().splitlines()[-1]), expected[index], case, index == 0
            )
            record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)

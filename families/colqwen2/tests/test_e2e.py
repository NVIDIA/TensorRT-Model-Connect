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
from families.colqwen2.reference.inputs import fixtures
from families.colqwen2.validation import compare as compare_matrix

MANIFEST = json.loads((Path(__file__).parent / "manifests/colqwen2-v1.0-hf.json").read_text())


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
        if models and not models.intersection({"colqwen2", MANIFEST["name"], case["name"]}):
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


def compare(actual, expected, case):
    compare_matrix(actual, expected, atol=case["embedding_atol"], rtol=case["embedding_rtol"])


def scores(results):
    queries = [
        np.asarray(r["data"], np.float32).reshape(r["num_vectors"], r["dim"]) for r in results[:2]
    ]
    documents = [
        np.asarray(r["data"], np.float32).reshape(r["num_vectors"], r["dim"]) for r in results[2:4]
    ]
    return [[(q @ d.T).max(1).sum() for d in documents] for q in queries]


@pytest.fixture(scope="module")
def checkpoint_case(tmp_path_factory):
    return {"directory": tmp_path_factory.mktemp("colqwen2-checkpoint")}


def _native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    targets = ["colqwen2_e2e"]
    if override := os.environ.get("TRTMC_BINARY"):
        binary = Path(override).resolve()
        assert binary.is_file() and os.access(binary, os.X_OK), binary
    elif runtime != build_dir and (runtime / "trtmc").is_file() and os.access(runtime / "trtmc", os.X_OK):
        binary = runtime / "trtmc"
    else:
        binary = build_dir / "trtmc"
        targets.append("trtmc")
    if (build_dir / "CMakeCache.txt").is_file() and os.access(build_dir, os.W_OK):
        command = ["cmake", "--build", str(build_dir), "--target", *targets]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    for exe in (binary, *(build_dir / name for name in
               ("colqwen2_tokenizer", "colqwen2_preprocess", "colqwen2_e2e", "colqwen2_sdk"))):
        assert exe.is_file() and os.access(exe, os.X_OK), exe
    return runtime, binary, build_dir


def _query_case(processor, query):
    framed = "Query: " + query + "<|endoftext|>" * 10 + "\n"
    tokenized = processor.tokenizer(framed, add_special_tokens=False, return_offsets_mapping=True)
    ids = processor(text=[query], return_tensors="pt").input_ids[0].tolist()
    assert tokenized.input_ids == ids
    first, last = len("Query: "), len("Query: ") + len(query)
    source = [0 if begin < last and end > first else -1 for begin, end in tokenized.offset_mapping]
    return {"query": query, "ids": ids, "source": source}


def _sdk_compare(helper, bundle, runtime, requests, expected, directory):
    path = directory / "sdk-expectations.json"
    path.write_text(json.dumps([{**row, "expected": result} for row, result in zip(requests, expected, strict=True)],
                               ensure_ascii=False))
    command = [str(helper), str(bundle), str(runtime), str(path)]
    record_evidence("commands", {"argv": command})
    subprocess.run(command, check=True, timeout=600)


def test_official_checkpoint_e2e(case_name, tmp_path, checkpoint_case):
    from PIL import Image
    from transformers import ColQwen2Processor
    from families.colqwen2.tests.math_check import check_stages

    selected = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    case = {**MANIFEST["testcases"][0], **selected}
    assert case["reference_precision"] == "fp32"
    if "expected" not in checkpoint_case:
        check_stages()
    root = checkpoint()
    with evidence_stage("native_helpers"):
        runtime, binary, native_build = _native_paths()
    assert resolve_family(load_model_metadata(root))[0] == "colqwen2"
    assert (runtime / "libtrtmc_model_colqwen2.so").is_file()
    processor = ColQwen2Processor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    queries, images = fixtures()
    with Image.open(Path(__file__).parent / MANIFEST["testcases"][0]["test_image"]) as checker:
        np.testing.assert_array_equal(np.asarray(checker.convert("RGB")), images[1])
    if "expected" not in checkpoint_case:
        check_inputs(root, native_build, tmp_path, processor, queries, images)
    record_evidence("inputs", dict(manifest=MANIFEST, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        if "expected" not in checkpoint_case:
            checkpoint_case["expected"] = reference(root, processor, queries, images)
        expected = checkpoint_case["expected"]
    assert expected[0] == expected[-1] and expected[2] == expected[4]
    assert expected[2]["data"] != expected[3]["data"]
    record_evidence("reference", expected)
    bundle = checkpoint_case["directory"] / MANIFEST["bundle"]
    with evidence_stage("build"):
        if not bundle.is_file():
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
    if selected.get("selected_task") == "text_to_token_features":
        assert selected["query"] == queries[0]
        command = [str(binary), "retrieve-embeddings", str(bundle), "--runtime-root", str(runtime),
                   "--task", selected["selected_task"], "--query", selected["query"]]
        with evidence_stage("native"):
            record_evidence("commands", {"argv": command})
            completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
            result = json.loads(completed.stdout)
            record_evidence("native", result)
        with evidence_stage("compare"):
            compare(result, expected[0], case)
            _sdk_compare(native_build / "colqwen2_sdk", bundle, runtime,
                         [_query_case(processor, selected["query"])], [result], tmp_path)
        return
    requests = [_query_case(processor, q) for q in queries]
    for i, image in enumerate([*images, images[0]]):
        p = tmp_path / f"image-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(p)
        requests.append(dict(file=str(p)))
    requests.append(_query_case(processor, queries[0]))
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "colqwen2_e2e"), str(bundle), str(runtime), str(inputs)]
        p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(p.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        compare(a, b, case)
    assert actual[0] == actual[-1] and actual[2] == actual[4]
    np.testing.assert_allclose(
        scores(actual), scores(expected), atol=case["score_atol"], rtol=case["score_rtol"]
    )
    image = tmp_path / "image.png"
    Image.fromarray(images[0]).save(image)
    with evidence_stage("cli"):
        for options, index in [(["--query", queries[0]], 0), (["--image", str(image)], 2)]:
            command = [
                str(binary),
                "retrieve-embeddings",
                str(bundle),
                "--runtime-root",
                str(runtime),
                *options,
            ]
            p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
            compare(json.loads(p.stdout.strip().splitlines()[-1]), expected[index], case)
            record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
    with evidence_stage("sdk"):
        _sdk_compare(native_build / "colqwen2_sdk", bundle, runtime, requests, actual, tmp_path)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline North Mini Code parity through the public text-continuation Task."""

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

from ..config import parse_config, read_object
from ..tokenizer_contract import load_tokenizer


ROOT = Path(__file__).resolve().parent
FAMILY = "cohere2_moe"
MANIFESTS = [read_object(path) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _names(config, option):
    return {
        name.strip()
        for value in config.getoption(option, default=[]) or []
        for name in value.split(",")
        if name.strip()
    }


def _require_selected(request, case_name, manifest):
    models = _names(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    requested = _names(request.config, "--e2e-testcase")
    if not (models or requested or os.environ.get("TRTMC_E2E") == "1"):
        pytest.skip("select this checkpoint to run its full E2E")
    if models and not models.intersection({FAMILY, manifest["name"], case_name}):
        pytest.skip("different model selected")
    if requested and case_name not in requested:
        if models:
            pytest.fail("testcase selection does not match the selected Cohere2 MoE model")
        collected = {
            str(item.callspec.params["case_name"])
            for item in request.session.items
            if getattr(item, "originalname", "").endswith("e2e")
            and hasattr(item, "callspec")
            and "case_name" in item.callspec.params
        }
        if not requested.intersection(collected):
            pytest.fail("testcase selection did not match any collected E2E")
        pytest.skip("different testcase selected")


def _run_json(args, *, input_text=None, timeout=300):
    result = subprocess.run(args, input=input_text, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _tokenizer_parity(checkpoint, tokenizer, prompt, build_dir, tmp_path):
    from shutil import which

    assert which("cmake"), "tokenizer probe requires cmake"
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--parallel",
            "4",
            "--target",
            "cohere2_moe_tokenizer_probe",
        ],
        check=True,
        timeout=180,
    )
    cfg = parse_config(read_object(checkpoint / "config.json"))
    path = tmp_path / "tokenizer-tables.json"
    path.write_bytes(load_tokenizer(checkpoint / "tokenizer.json", cfg))
    probe = build_dir / "families" / FAMILY / "cohere2_moe_tokenizer_probe"
    probes = [
        prompt,
        "def ABC123():\r\n    return 'we're' # 中文🙂",
        "a<|USER_9_TOKEN|> 12345678 and <BOS_TOKEN>e\u0301",
        "Δ١٢٣, 1234567\t𐐀",
        "IT'S it'ſ WE'LL we're",
        "1234\u200c",
        "1234567\u200d()",
        "1234²",
        "1234\u0301",
        "x\x0b(y a\u0085b",
        " hello" * 4000,
        "<|USER_9_TOKEN|>" * 3000,
    ]
    rows = _run_json(
        [str(probe), str(path), str(cfg.vocab_size), str(cfg.bos_token_id)],
        input_text=json.dumps(probes),
    )
    for message, row in zip(probes, rows, strict=True):
        expected_ids = tokenizer.encode(message).ids
        assert row["ids"] == expected_ids
        assert row["decoded"] == tokenizer.decode(expected_ids)

    long_piece = subprocess.run(
        [str(probe), str(path), str(cfg.vocab_size), str(cfg.bos_token_id), "2"],
        input=json.dumps(["a" * 700]),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert long_piece.returncode != 0
    assert "BPE piece exceeds the remaining byte budget" in long_piece.stderr

    for index, invalid in enumerate((b"\xf0\x9f", b"\xed\xa0\x80")):
        invalid_file = tmp_path / f"invalid-utf8-{index}"
        invalid_file.write_bytes(invalid)
        malformed = subprocess.run(
            [
                str(probe),
                str(path),
                str(cfg.vocab_size),
                str(cfg.bos_token_id),
                "8192",
                str(invalid_file),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert malformed.returncode != 0
        assert "not valid UTF-8" in malformed.stderr


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_logits(bundle, sequences):
    """The bundle's engine fed each token sequence one token at a time, as the runtime does.

    Zeroed KV cache per sequence; ``present`` is written into ``cache`` at the position after
    each step. Returns the float32 logits of every position.
    """
    import gc

    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    context = engine.create_execution_context()
    types = {trt.float32: torch.float32, trt.int32: torch.int32, trt.bfloat16: torch.bfloat16}
    tensors = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        shape = tuple(engine.get_tensor_shape(name))
        tensors[name] = torch.zeros(
            shape, dtype=types[engine.get_tensor_dtype(name)], device="cuda"
        )
        assert context.set_tensor_address(name, tensors[name].data_ptr())
    pairs = [
        (tensor, tensors["present_" + name.removeprefix("cache_")])
        for name, tensor in tensors.items()
        if name.startswith("cache_")
    ]
    stream = torch.cuda.Stream()
    result = []
    with torch.cuda.stream(stream):
        for ids in sequences:
            for cache, _ in pairs:
                cache.zero_()
            rows = []
            for position, token in enumerate(ids):
                tensors["token_id"].fill_(token)
                tensors["position_id"].fill_(position)
                assert context.execute_async_v3(stream.cuda_stream)
                for cache, present in pairs:
                    cache[position].copy_(present[0])
                rows.append(tensors["logits"].reshape(-1).clone())
            stream.synchronize()
            result.append(torch.stack(rows).cpu())
    del context, engine, tensors, pairs
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _teacher_forced_e2e(manifest, case, checkpoint, tokenizer, prompt, binary, runtime, tmp_path):
    """Teacher-forced KL and top-1 agreement of the engine against the FP32 reference.

    Every text is fed whole: one FP32 reference pass gives the logits of every position and the
    engine is driven one token at a time like the runtime. The native runtime must also
    continue the prompt with the token the engine ranks first.
    """
    import torch

    from .reference import NorthReference

    thresholds = {
        key: float(case[key]) for key in ("teacher_forced_top1_min", "teacher_forced_kl_mean")
    }
    record_evidence("thresholds", thresholds)
    texts = [prompt, *case["teacher_forced_texts"]]
    sequences = [tokenizer.encode(text).ids for text in texts]
    assert all(2 <= len(ids) <= manifest["max_sequence_length"] for ids in sequences)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        reference = NorthReference(checkpoint, "cuda")
        expected = [reference.logits(ids).float().cpu() for ids in sequences]
        del reference
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.cuda.empty_cache()

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )
    actual = _engine_logits(bundle, sequences)
    agree, kl = [], []
    for text, target, logits in zip(texts, expected, actual, strict=True):
        assert logits.shape == target.shape and torch.isfinite(logits).all()
        log_target = torch.log_softmax(target.double(), -1)
        step_kl = (log_target.exp() * (log_target - torch.log_softmax(logits.double(), -1))).sum(-1)
        step_agree = (logits.argmax(-1) == target.argmax(-1)).tolist()
        record_evidence(
            "reference",
            {
                "mode": "fp32_reference_teacher_forced",
                "text": text,
                "kl": step_kl.tolist(),
                "top1_agreement": sum(step_agree) / len(step_agree),
            },
        )
        print(
            f"{manifest['name']} {text[:24]!r}: {len(step_agree)} "
            f"steps, top-1 {sum(step_agree)}/{len(step_agree)}, KL mean "
            f"{float(step_kl.mean()):.4f} max {float(step_kl.max()):.4f}"
        )
        agree += step_agree
        kl += step_kl.tolist()
    top1, kl_mean = sum(agree) / len(agree), sum(kl) / len(kl)
    print(
        f"North Mini Code teacher-forced over {len(kl)} steps: top-1 {top1:.4f}, KL {kl_mean:.4f}"
    )
    record_evidence("metrics", {"top1_agreement": top1, "kl_mean": kl_mean})

    reply = _run_json(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(case["max_new_tokens"]),
            "--temperature",
            "0",
        ],
        timeout=900,
    )
    record_evidence("native", {"text": reply["text"], "token_ids": reply["token_ids"]})
    assert reply["token_ids"] and reply["text"] == tokenizer.decode(reply["token_ids"])
    assert reply["token_ids"][0] == int(actual[0][-1].argmax())
    assert top1 >= thresholds["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
    assert kl_mean <= thresholds["teacher_forced_kl_mean"], f"KL mean {kl_mean:.4f}"


@pytest.mark.parametrize("case_name", CASES)
def test_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    _require_selected(request, case_name, manifest)
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    from .reference import NorthReference

    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    checkpoint = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )
    assert torch.cuda.is_available(), "this testcase requires a CUDA GPU"
    input_file = ROOT / "data" / case["prompt_file"]
    prompt = input_file.read_bytes().decode("utf-8")
    record_evidence("inputs", {"prompt": prompt, "filename": input_file.name})
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    _tokenizer_parity(checkpoint, tokenizer, prompt, build_dir, tmp_path)
    if "teacher_forced_texts" in case:
        _teacher_forced_e2e(
            manifest, case, checkpoint, tokenizer, prompt, binary, runtime, tmp_path
        )
        return

    limit = case["max_new_tokens"]
    prompt_ids = tokenizer.encode(prompt).ids
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        reference_ids = NorthReference(checkpoint, "cuda").generate(
            prompt_ids, limit, tokenizer.get_vocab_size()
        )
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.cuda.empty_cache()
    reference_text = tokenizer.decode(reference_ids)

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    reply = _run_json(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(limit),
            "--temperature",
            "0",
        ],
        timeout=900,
    )
    native_ids, native_text = reply["token_ids"], reply["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    native_path = tmp_path / "native-ids.npy"
    reference_path = tmp_path / "reference-ids.npy"
    np.save(native_path, np.asarray(native_ids, dtype=np.int64), allow_pickle=False)
    np.save(reference_path, np.asarray(reference_ids, dtype=np.int64), allow_pickle=False)
    checks = []
    for name, label, passed in (
        ("token_ids", "Exact generated token IDs", native_ids == reference_ids),
        ("decoded_text", "Exact decoded text", native_text == reference_text),
    ):
        checks.append(
            {
                "name": name,
                "label": label,
                "scope": "independent_reference",
                "actual": int(passed),
                "expected": 1,
                "operator": "==",
                "passed": passed,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "North Mini Code continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert 2 <= len(reference_ids) <= limit, "the reference must exercise decode beyond the prefix"
    assert native_ids == reference_ids
    assert native_text == reference_text

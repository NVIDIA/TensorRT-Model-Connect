# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, C/C++ SDK, and official-reference E2E for BridgeTower.

One bundle exports vision, text, and cross-modal engines and serves all four semantic Tasks:
- ``text_image_to_relevance`` (ITM match logit ``logits[0, 1]``)
- ``image_text_to_embedding`` (L2-normalized 512-d joint cross-modal contrastive embedding)
- ``image_to_embedding`` (L2-normalized 512-d uni-modal image contrastive embedding)
- ``text_to_embedding`` (L2-normalized 512-d uni-modal text contrastive embedding)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "bridgetower"
TASKS = frozenset(
    {
        "image_text_to_embedding",
        "image_to_embedding",
        "text_to_embedding",
        "text_image_to_relevance",
    }
)
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"

# Calibrated against official Transformers 5.2.0 BridgeTower on 1x NVIDIA GB300 (CUDA 13.x,
# TensorRT 11.4, 3 queries including max_sequence_length=512):
# - fp32 measured: cross maxabs=7.10e-7 (cos=1.0000000), image maxabs=6.63e-7 (cos=1.0000000),
#   text maxabs=3.24e-7 (cos=1.0000000), ITM logit maxabs=2.57e-5 (3.0671 vs -1.5034).
# Tolerances sit well above healthy FP32 drift and well below structural mismatches (>1e-2).
_EMBEDDING_TOLERANCE = 1e-4
_LOGIT_TOLERANCE = 1e-3
_COSINE_FLOOR = 0.999

_TOKENIZER_PROMPTS = (
    "",
    "a photo of a car",
    " a photo of a car",
    "A Photo Of A CAR",
    "two cats sleeping on a couch",
    "It's a dog's toy, isn't it? They're, we've, I'm, you'll, he'd!",
    "  leading   and  trailing   spaces  ",
    "tabs\tand\nnewlines\r\nhere",
    "café naïve — em-dash",
    "ＦＵＬＬＷＩＤＴＨ 12345 text",
    "日本語のテキスト",
    "emoji 🚗 cat 🐱",
    "a <mask> looking out of the window",
    "a   <mask> looking out of the window",
    "a<mask>looking",
    "<s>hello</s><pad><unk><mask>",
)


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result: dict[str, tuple[Path, dict, dict]] = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _values(raw_values) -> set[str]:
    return {
        value.strip()
        for raw in raw_values or []
        for value in str(raw).split(",")
        if value.strip()
    }


def _selection(config) -> tuple[set[str], set[str]]:
    models = _values(config.getoption("--e2e-model", default=[]))
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = _values(config.getoption("--e2e-testcase", default=[]))
    return models, testcases


def _collected_cases(items) -> set[str]:
    """Return the ``case_name`` parameter of every ``test_*e2e`` item collected in the session."""
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "") and (
            "case_name" in parameters
        ):
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name: str, manifest: dict, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip(f"the real {FAMILY} E2E requires explicit selection")
    if models and not ({FAMILY, manifest["name"], case_name} & models):
        own_names = {FAMILY, *CASES, *(m["name"] for _, m, _ in CASES.values())}
        if models & own_names:
            # Another case in this family was selected; skip this one.
            pytest.skip(f"{case_name} was not selected")
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        selected = {
            name for name, (_, other, _) in CASES.items() if {FAMILY, other["name"], name} & models
        }
        if models and not (selected & testcases):
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches none of the selected {FAMILY} "
                f"cases: {sorted(selected)}"
            )
        if not models and not (testcases & collected):
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session"
            )
        pytest.skip(f"{case_name} was not selected")


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
    return (binary, runtime_root)


@cache
def _native_helpers() -> tuple[Path, Path, Path]:
    root = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        [
            "cmake",
            "--build",
            str(root),
            "--parallel",
            "8",
            "--target",
            "bridgetower_tokenizer_check",
            "test_bridgetower_sdk_c",
            "test_bridgetower_sdk_cpp",
        ],
        check=True,
        timeout=900,
    )
    tok_check = root / "bridgetower_tokenizer_check"
    sdk_c = root / "test_bridgetower_sdk_c"
    sdk_cpp = root / "test_bridgetower_sdk_cpp"
    assert tok_check.is_file() and sdk_c.is_file() and sdk_cpp.is_file()
    return tok_check, sdk_c, sdk_cpp


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
        )
    )


def _run_json(
    binary: Path, runtime_root: Path, bundle: Path, command: str, *arguments: str
) -> dict:
    invocation = [
        str(binary),
        command,
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *arguments,
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    completed = subprocess.run(
        invocation, check=True, capture_output=True, text=True, env=env, timeout=3600
    )
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
    assert all(payload == payloads[0] for payload in payloads)
    return payloads[0]


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    return path


def _native_embedding(
    binary: Path, runtime_root: Path, bundle: Path, *arguments: str
) -> list[float]:
    payload = _run_json(binary, runtime_root, bundle, "embed", *arguments)
    values = [float(value) for value in payload["values"]]
    assert values, f"native {FAMILY} returned an empty embedding"
    assert payload["normalization"] == "l2"
    assert payload["embedding_space"] == FAMILY
    norm = math.sqrt(sum(value * value for value in values))
    assert abs(norm - 1.0) <= 1e-3, f"native {FAMILY} embedding is not unit length: {norm}"
    return values


def _reference(model_dir: Path, image_path: Path, queries: list[str]) -> dict:
    import torch
    from PIL import Image
    from transformers import (
        AutoTokenizer,
        BridgeTowerForContrastiveLearning,
        BridgeTowerForImageAndTextRetrieval,
        BridgeTowerImageProcessor,
        BridgeTowerProcessor,
    )

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        ip = BridgeTowerImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        processor = BridgeTowerProcessor(image_processor=ip, tokenizer=tok)
        image = Image.open(image_path).convert("RGB")
        device = torch.device("cuda")

        itc_model = (
            BridgeTowerForContrastiveLearning.from_pretrained(
                str(model_dir), local_files_only=True, attn_implementation="eager"
            )
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        cross_embeds: list[list[float]] = []
        text_embeds: list[list[float]] = []
        image_embed: list[float] | None = None
        with torch.no_grad():
            for text in queries:
                enc = {
                    k: v.to(device) for k, v in processor(image, text, return_tensors="pt").items()
                }
                out = itc_model(**enc)
                cross_embeds.append(out.cross_embeds[0].float().cpu().tolist())
                text_embeds.append(out.text_embeds[0].float().cpu().tolist())
                if image_embed is None:
                    image_embed = out.image_embeds[0].float().cpu().tolist()
        del itc_model
        torch.cuda.empty_cache()

        itm_model = (
            BridgeTowerForImageAndTextRetrieval.from_pretrained(
                str(model_dir), local_files_only=True, attn_implementation="eager"
            )
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        itm_scores: list[float] = []
        with torch.no_grad():
            for text in queries:
                enc = {
                    k: v.to(device) for k, v in processor(image, text, return_tensors="pt").items()
                }
                out = itm_model(**enc)
                itm_scores.append(float(out.logits[0, 1].item()))
        del itm_model
        torch.cuda.empty_cache()

        tok_ids = [tok(prompt)["input_ids"] for prompt in _TOKENIZER_PROMPTS]
        assert image_embed is not None
        return {
            "cross_embeds": cross_embeds,
            "image_embed": image_embed,
            "text_embeds": text_embeds,
            "itm_scores": itm_scores,
            "tokenizer_ids": tok_ids,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _require_finite_seq(values: list[float], label: str) -> None:
    assert values and all(math.isfinite(v) for v in values), f"non-finite value in {label}"


def _max_abs(left: list[float], right: list[float]) -> float:
    assert len(left) == len(right), f"length mismatch: {len(left)} vs {len(right)}"
    _require_finite_seq(left, "native vector")
    _require_finite_seq(right, "reference vector")
    return max(abs(a - b) for a, b in zip(left, right))


def _cosine(left: list[float], right: list[float]) -> float:
    assert len(left) == len(right), f"length mismatch: {len(left)} vs {len(right)}"
    _require_finite_seq(left, "native vector")
    _require_finite_seq(right, "reference vector")
    dot = sum(a * b for a, b in zip(left, right))
    ln = math.sqrt(sum(a * a for a in left))
    rn = math.sqrt(sum(b * b for b in right))
    assert math.isfinite(ln) and math.isfinite(rn) and ln > 0.0 and rn > 0.0
    value = dot / (ln * rn)
    assert math.isfinite(value), f"non-finite cosine: {value}"
    return value


def _check(name: str, label: str, actual: float, operator: str, expected: float) -> dict:
    passed = actual <= expected if operator == "<=" else actual >= expected
    return {
        "name": name,
        "label": label,
        "scope": "independent_reference",
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": passed,
    }


def _one_artifact_twice(native, reference) -> bool:
    if isinstance(native, dict) and isinstance(reference, dict):
        return native.get("artifact") == reference.get("artifact")
    if isinstance(native, (str, os.PathLike)) and isinstance(reference, (str, os.PathLike)):
        return os.path.realpath(native) == os.path.realpath(reference)
    return bool(native == reference)


def reference_comparison_record(name: str, native, reference, checks: list) -> dict:
    if _one_artifact_twice(native, reference):
        raise ValueError(
            f"a reference comparison needs two different artifacts, not {native!r} twice"
        )
    names = [check["name"] for check in checks]
    if len(set(names)) != len(names):
        raise ValueError(f"a reference comparison needs one name per check, got {names}")
    return {
        "label": f"{name} against official Hugging Face Transformers BridgeTower",
        "scope": "independent_reference",
        "enforced": True,
        "native": native,
        "reference": reference,
        "checks": checks,
    }


def reference_checks(
    *,
    cross_delta: float,
    cross_cosine: float,
    image_delta: float,
    image_cosine: float,
    text_delta: float,
    text_cosine: float,
    itm_delta: float,
    positive_outranks_negative: bool,
    agrees: bool,
    embedding_tolerance: float,
    logit_tolerance: float,
    cosine_floor: float,
) -> list[dict]:
    return [
        _check(
            "cross_embedding_maxabs",
            "Cross-modal embedding max |native - reference|",
            cross_delta,
            "<=",
            embedding_tolerance,
        ),
        _check(
            "cross_embedding_cosine",
            "Cross-modal embedding min cosine",
            cross_cosine,
            ">=",
            cosine_floor,
        ),
        _check(
            "image_embedding_maxabs",
            "Image embedding max |native - reference|",
            image_delta,
            "<=",
            embedding_tolerance,
        ),
        _check(
            "image_embedding_cosine",
            "Image embedding cosine",
            image_cosine,
            ">=",
            cosine_floor,
        ),
        _check(
            "text_embedding_maxabs",
            "Text embedding max |native - reference|",
            text_delta,
            "<=",
            embedding_tolerance,
        ),
        _check(
            "text_embedding_cosine",
            "Text embedding min cosine",
            text_cosine,
            ">=",
            cosine_floor,
        ),
        _check(
            "itm_logit_maxabs",
            "ITM relevance logit max |native - reference|",
            itm_delta,
            "<=",
            logit_tolerance,
        ),
        _check(
            "itm_positive_outranks_negative",
            "Positive query ITM logit exceeds negative query",
            1.0 if positive_outranks_negative else 0.0,
            ">=",
            1.0,
        ),
        _check(
            "itm_top_query",
            "ITM preferred query agrees with reference",
            1.0 if agrees else 0.0,
            ">=",
            1.0,
        ),
    ]


def _max_profile_query(model_dir: Path, base_query: str, max_seq_len: int = 512) -> str:
    """Build a prompt that tokenizes to exactly max_seq_len tokens (including <s> and </s>)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    base_ids = tok(base_query)["input_ids"]
    unit = " car"
    unit_ids = tok(base_query + unit)["input_ids"]
    step = len(unit_ids) - len(base_ids)
    assert step == 1, f"unexpected single-token step: {step}"
    needed = max_seq_len - len(base_ids)
    assert needed > 0
    long_query = base_query + unit * needed
    actual_len = len(tok(long_query)["input_ids"])
    assert actual_len == max_seq_len, f"expected {max_seq_len} tokens, got {actual_len}"
    return long_query


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    from PIL import Image

    embedding_tolerance = float(case.get("embedding_tolerance", _EMBEDDING_TOLERANCE))
    logit_tolerance = float(case.get("logit_tolerance", _LOGIT_TOLERANCE))
    cosine_floor = float(case.get("cosine_floor", _COSINE_FLOOR))

    model_dir = _model_dir(manifest)
    binary, runtime_root = _runtime()
    tok_check, sdk_c, sdk_cpp = _native_helpers()
    bundle = tmp_path / manifest["bundle"]
    _build(model_dir, bundle, manifest)

    image_path = _asset(case["test_image"])
    short_queries = [str(case["query"]), str(case["negative_query"])]
    max_len_query = _max_profile_query(model_dir, short_queries[0], max_seq_len=512)
    queries = [*short_queries, max_len_query]
    record_evidence(
        "inputs",
        {
            "prompt": " | ".join(short_queries),
            "queries": queries,
            "max_profile_query_tokens": 512,
            "image": image_path,
            "precision": manifest["precision"],
        },
    )
    record_evidence(
        "thresholds",
        {
            "embedding_maxabs": embedding_tolerance,
            "itm_logit_maxabs": logit_tolerance,
            "cosine_floor": cosine_floor,
        },
    )

    ref = _reference(model_dir, image_path, queries)

    native_image = _native_embedding(
        binary, runtime_root, bundle, "--task", "image_to_embedding", "--image", str(image_path)
    )
    image_delta = _max_abs(native_image, ref["image_embed"])
    image_cosine = _cosine(native_image, ref["image_embed"])

    native_texts: list[list[float]] = []
    text_deltas: list[float] = []
    text_cosines: list[float] = []
    native_crosses: list[list[float]] = []
    cross_deltas: list[float] = []
    cross_cosines: list[float] = []
    native_itm: list[float] = []
    itm_deltas: list[float] = []

    for idx, text in enumerate(queries):
        nt = _native_embedding(
            binary, runtime_root, bundle, "--task", "text_to_embedding", "--text", text
        )
        native_texts.append(nt)
        text_deltas.append(_max_abs(nt, ref["text_embeds"][idx]))
        text_cosines.append(_cosine(nt, ref["text_embeds"][idx]))

        nc = _native_embedding(
            binary,
            runtime_root,
            bundle,
            "--task",
            "image_text_to_embedding",
            "--image",
            str(image_path),
            "--text",
            text,
        )
        cc = _cosine(nc, ref["cross_embeds"][idx])
        native_crosses.append(nc)
        cross_deltas.append(_max_abs(nc, ref["cross_embeds"][idx]))
        cross_cosines.append(cc)

        rel = _run_json(
            binary,
            runtime_root,
            bundle,
            "rerank",
            "--task",
            "text_image_to_relevance",
            "--query",
            text,
            "--image",
            str(image_path),
        )
        assert rel["score_kind"] == "logit"
        score = float(rel["score"])
        ref_score = float(ref["itm_scores"][idx])
        assert math.isfinite(score), f"non-finite native ITM score: {score}"
        assert math.isfinite(ref_score), f"non-finite reference ITM score: {ref_score}"
        delta = abs(score - ref_score)
        assert math.isfinite(delta), f"non-finite ITM delta: {delta}"
        native_itm.append(score)
        itm_deltas.append(delta)

    native_top = max(range(len(short_queries)), key=native_itm[: len(short_queries)].__getitem__)
    ref_top = max(range(len(short_queries)), key=ref["itm_scores"][: len(short_queries)].__getitem__)

    # Direct C and C++ public SDK checks on the positive query.
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    raw_img_bin = tmp_path / "input_rgb_f32.bin"
    raw_img_bin.write_bytes(np.ascontiguousarray(rgb, dtype=np.float32).tobytes())
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    for label, exe in (("c", sdk_c), ("cpp", sdk_cpp)):
        proc = subprocess.run(
            [str(exe), str(bundle), str(runtime_root), str(raw_img_bin), str(h), str(w), queries[0]],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=900,
        )
        sdk_out = json.loads(proc.stdout.strip())
        assert abs(float(sdk_out["relevance_score"]) - native_itm[0]) <= 1e-5, f"SDK {label} ITM drift"
        assert _max_abs(sdk_out["cross_embedding"], native_crosses[0]) <= 1e-5, f"SDK {label} cross drift"
        assert _max_abs(sdk_out["image_embedding"], native_image) <= 1e-5, f"SDK {label} image drift"
        assert _max_abs(sdk_out["text_embedding"], native_texts[0]) <= 1e-5, f"SDK {label} text drift"

    # Bundle tokenizer parity check across edge-case prompts.
    tok_cases_file = tmp_path / "tokenizer_cases.json"
    tok_cases_file.write_text(
        json.dumps(
            {
                "cases": [
                    {"text": prompt, "ids": ids}
                    for prompt, ids in zip(_TOKENIZER_PROMPTS, ref["tokenizer_ids"])
                ]
            }
        ),
        encoding="utf-8",
    )
    tok_proc = subprocess.run(
        [str(tok_check), str(bundle), str(tok_cases_file)],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    record_evidence(
        "tokenizer",
        {"returncode": tok_proc.returncode, "stdout": tok_proc.stdout, "stderr": tok_proc.stderr},
    )
    assert tok_proc.returncode == 0, tok_proc.stdout + tok_proc.stderr

    record_evidence(
        "native",
        {
            "itm_logits": native_itm,
            "top_class": queries[native_top],
            "cross_embeddings": native_crosses,
            "image_embedding": native_image,
            "text_embeddings": native_texts,
        },
    )
    record_evidence(
        "reference",
        {
            "backend": "hf_transformers",
            "precision": "fp32",
            "reference_itm_logits": ref["itm_scores"],
            "reference_top_class": queries[ref_top],
            "reference_cross_embeddings": ref["cross_embeds"],
            "reference_image_embedding": ref["image_embed"],
            "reference_text_embeddings": ref["text_embeds"],
        },
    )

    native_file = tmp_path / "native_cross_embedding.npy"
    ref_file = tmp_path / "reference_cross_embedding.npy"
    np.save(native_file, np.asarray(native_crosses[0], dtype=np.float32))
    np.save(ref_file, np.asarray(ref["cross_embeds"][0], dtype=np.float32))

    checks = reference_checks(
        cross_delta=max(cross_deltas),
        cross_cosine=min(cross_cosines),
        image_delta=image_delta,
        image_cosine=image_cosine,
        text_delta=max(text_deltas),
        text_cosine=min(text_cosines),
        itm_delta=max(itm_deltas),
        positive_outranks_negative=(native_itm[0] > native_itm[1]),
        agrees=(native_top == ref_top),
        embedding_tolerance=embedding_tolerance,
        logit_tolerance=logit_tolerance,
        cosine_floor=cosine_floor,
    )
    record_evidence(
        "reference_comparison",
        reference_comparison_record(manifest["name"], native_file, ref_file, checks),
    )

    print(
        f"{FAMILY} parity ({manifest['precision']}, {manifest.get('quantization') or 'none'}): "
        f"cross maxabs={max(cross_deltas):.3e} cos={min(cross_cosines):.7f}, "
        f"img maxabs={image_delta:.3e} cos={image_cosine:.7f}, "
        f"txt maxabs={max(text_deltas):.3e} cos={min(text_cosines):.7f}, "
        f"itm maxabs={max(itm_deltas):.3e} ({native_itm[0]:.4f} vs {native_itm[1]:.4f}), "
        f"tokenizer {len(_TOKENIZER_PROMPTS)}/{len(_TOKENIZER_PROMPTS)} exact"
    )
    failed = [c for c in checks if not c["passed"]]
    assert not failed, f"{FAMILY} reference checks failed: {failed}"

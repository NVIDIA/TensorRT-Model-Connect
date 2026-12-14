# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI and SDK, and official-checkpoint E2E for Mirage.

The oracle is the unmodified Mirage FP32 forward pass executed directly from
``Cactus-Compute/mirage``'s ``mirage.cact`` archive (unfolded Walsh-Hadamard
HConvGLU and FP64 Sinkhorn). An fp32 bundle must produce the reference's token
ids and grounded text for every test image, honour ``max_new_tokens``, support
explicit language selection, match through both public C and C++ SDK consumers
across repeated requests, and reject unsupported prompts.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build

from tools.e2e_evidence import evidence_stage, record_evidence

from .common import (
    CASES,
    FAMILY,
    asset,
    model_dir,
    parametrize_cases,
    require_known_case,
    required_path,
)
from .reference import MirageReference, verify_upstream_golden


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        parametrize_cases(metafunc, "case_name")


def _runtime() -> tuple[Path, Path]:
    binary = required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    return binary, runtime_root


def _build(checkpoint: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
        )
    )


def _environment(runtime_root: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    return env


def _cli(binary: Path, runtime_root: Path, bundle: Path, image: Path, *extra: str,
         prompt: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--image",
            str(image),
            "--prompt",
            prompt,
            *extra,
        ],
        capture_output=True,
        text=True,
        env=_environment(runtime_root),
        timeout=600,
    )


def _payload(completed: subprocess.CompletedProcess) -> dict:
    assert completed.returncode == 0, completed.stderr[-2000:]
    payloads = [
        json.loads(line[line.find("{") :])
        for line in completed.stdout.splitlines()
        if "{" in line
    ]
    assert len(payloads) == 1, f"native run returned {completed.stdout[-1000:]}"
    return payloads[0]


def _sdk(runtime_root: Path, bundle: Path, images: list[Path], max_new_tokens: int,
         tmp_path: Path) -> list[list[dict]]:
    import numpy as np
    from PIL import Image

    native_build = required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    arguments = []
    for idx, image in enumerate(images):
        pixels = np.asarray(Image.open(image).convert("RGB"), dtype=np.float32) / np.float32(255.0)
        raw = tmp_path / f"{idx}_{image.stem}.rgb.f32"
        np.ascontiguousarray(pixels).tofile(raw)
        arguments += [str(raw), str(pixels.shape[0]), str(pixels.shape[1])]
    results = []
    for language in ("c", "cpp"):
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [str(consumer), str(bundle), str(runtime_root), str(max_new_tokens), *arguments],
            capture_output=True,
            text=True,
            env=_environment(runtime_root),
            timeout=600,
        )
        assert completed.returncode == 0, (
            f"{consumer.name} failed with exit code {completed.returncode}\n"
            f"stderr:\n{completed.stderr[-2000:]}\nstdout:\n{completed.stdout[-1000:]}"
        )
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(lines) == len(images), (
            f"the {language} consumer must print one result each; stderr={completed.stderr[-1000:]}"
        )
        per_request = []
        for line in lines:
            payload = json.loads(line)
            assert payload["task"] == "images_text_to_text"
            per_request.append(
                {
                    "token_ids": payload["token_ids"],
                    "text": bytes.fromhex(payload["text_hex"]).decode("utf-8"),
                }
            )
        results.append(per_request)
    return results


_BOX_RE = re.compile(r"\[(\d+),(\d+),(\d+),(\d+)\]")


def _parse_boxes(text: str) -> list[tuple[int, int, int, int]]:
    return [tuple(int(v) for v in m.groups()) for m in _BOX_RE.finditer(text)]


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 1.0


def _measure_cli_boxes(native_text: str, ref_text: str) -> tuple[int | None, float | None]:
    """Measure paired box coordinate delta and min IoU, or ``(None, None)`` if unpairable."""
    if _BOX_RE.sub("[BOX]", native_text) != _BOX_RE.sub("[BOX]", ref_text):
        return None, None
    nat_boxes = _parse_boxes(native_text)
    ref_boxes = _parse_boxes(ref_text)
    if len(nat_boxes) != len(ref_boxes):
        return None, None
    max_diff = max(
        (abs(x - y) for nb, rb in zip(nat_boxes, ref_boxes) for x, y in zip(nb, rb)),
        default=0,
    )
    min_iou = min((_box_iou(nb, rb) for nb, rb in zip(nat_boxes, ref_boxes)), default=1.0)
    return max_diff, min_iou


def _compare_cli_text(native_text: str, ref_text: str, image: Path) -> tuple[int, float]:
    """Compare CLI text against reference; exact on lossless images, <=2/1000 bbox delta on JPEG.

    ``trtmc`` decodes JPEG via ``stb_image`` while Pillow uses ``libjpeg-turbo``;
    the 1-2/255 IDCT difference shifts continuous CenterNet regression coords by
    at most 2/1000 while keeping token IDs and non-coordinate text identical.
    Exact output parity is asserted on lossless PNG and through the C/C++ SDKs.
    """
    assert _BOX_RE.sub("[BOX]", native_text) == _BOX_RE.sub("[BOX]", ref_text), (
        f"{image.name}: non-coordinate text differs"
    )
    nat_boxes = _parse_boxes(native_text)
    ref_boxes = _parse_boxes(ref_text)
    assert len(nat_boxes) == len(ref_boxes), (
        f"{image.name}: box count {len(nat_boxes)} != {len(ref_boxes)}"
    )
    max_diff, min_iou = _measure_cli_boxes(native_text, ref_text)
    assert max_diff is not None and min_iou is not None
    if image.suffix.lower() in {".jpg", ".jpeg"}:
        assert max_diff <= 2, f"{image.name}: max bbox diff {max_diff} > 2 (out of 1000)"
        assert min_iou >= 0.95, f"{image.name}: min bbox IoU {min_iou:.4f} < 0.95"
    else:
        assert native_text == ref_text, f"{image.name}: decoded text differs"
    return max_diff, min_iou


def _record_comparison(
    tmp_path: Path,
    *,
    tag: str,
    label: str,
    native_ids: list[int],
    native_text: str,
    ref_ids: list[int],
    ref_text: str,
    max_diff: int | None,
    min_iou: float | None,
    max_allowed: int,
    extra_checks: list[dict] | None = None,
) -> None:
    nat_txt_file = tmp_path / f"{tag}_native.txt"
    ref_txt_file = tmp_path / f"{tag}_reference.txt"
    nat_txt_file.write_text(native_text, encoding="utf-8")
    ref_txt_file.write_text(ref_text, encoding="utf-8")
    if max_allowed == 0:
        text_check_name = "decoded_text_exact_match"
        text_check_label = "Decoded text exact match"
        text_matched = native_text == ref_text
    else:
        text_check_name = "decoded_non_coord_text_exact_match"
        text_check_label = "Decoded non-coordinate text exact match"
        text_matched = _BOX_RE.sub("[]", native_text) == _BOX_RE.sub("[]", ref_text)
    checks = [
        {
            "name": "token_exact_match",
            "label": "Token ID exact match",
            "scope": "independent_reference",
            "actual": 1.0 if native_ids == ref_ids else 0.0,
            "operator": "==",
            "expected": 1.0,
            "passed": native_ids == ref_ids,
        },
        {
            "name": text_check_name,
            "label": text_check_label,
            "scope": "independent_reference",
            "actual": 1.0 if text_matched else 0.0,
            "operator": "==",
            "expected": 1.0,
            "passed": text_matched,
        },
        {
            "name": "bbox_max_coord_diff",
            "label": "Max bbox coordinate diff (/1000)",
            "scope": "independent_reference",
            "actual": float(max_diff) if max_diff is not None else None,
            "operator": "<=",
            "expected": float(max_allowed),
            "passed": max_diff is not None and max_diff <= max_allowed,
            **({} if max_diff is not None else {"available": False}),
        },
        {
            "name": "bbox_min_iou",
            "label": "Min bbox IoU",
            "scope": "independent_reference",
            "actual": round(min_iou, 6) if min_iou is not None else None,
            "operator": ">=",
            "expected": 0.95,
            "passed": min_iou is not None and min_iou >= 0.95,
            **({} if min_iou is not None else {"available": False}),
        },
    ]
    if extra_checks:
        checks.extend(extra_checks)
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": nat_txt_file,
            "reference": ref_txt_file,
            "checks": checks,
        },
    )


def _flush_evidence(
    primary_image: Path,
    input_images: dict[str, Path],
    input_requests: list[dict],
    native_entries: list[dict],
    reference_entries: list[dict],
    views: list[dict],
) -> None:
    record_evidence(
        "inputs",
        {
            "prompt": "en (default grounded scene description) + limited + de + C/C++ SDK",
            "image": primary_image,
            "requests": input_requests,
            **input_images,
        },
    )
    record_evidence(
        "native",
        {
            "text": "\n\n".join(f"[{e['label']}] {e['text']}" for e in native_entries),
            "token_ids": native_entries[-1]["token_ids"],
            "entries": native_entries,
        },
    )
    record_evidence(
        "reference",
        {
            "mode": "mirage_cact_fp32_reference",
            "reference_text": "\n\n".join(
                f"[{e['label']}] {e['reference_text']}" for e in reference_entries
            ),
            "reference_ids": reference_entries[-1]["reference_ids"],
            "entries": reference_entries,
        },
    )
    record_evidence("views", views)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
def test_official_checkpoint_e2e(case_name: str, request, tmp_path: Path) -> None:
    require_known_case(case_name, request)
    _, manifest, case = CASES[case_name]
    checkpoint = model_dir(manifest["hf_id"], manifest.get("hf_revision"))
    local_override = bool(os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR"))
    requested_rev = manifest.get("hf_revision")
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "requested_hf_revision": requested_rev,
            "hf_revision": None if local_override else requested_rev,
            "local_override": local_override,
            "revision_verified": not local_override,
        },
    )
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(checkpoint, bundle, manifest)
    reference = MirageReference(checkpoint)
    eos_id = reference.tokenizer.eos_id
    capacity = int(manifest.get("max_sequence_length") or reference.cfg.max_seq_len)

    expected: dict[str, tuple[list[int], str, dict[int, list[int]]]] = {}
    input_requests, native_entries, reference_entries, views = [], [], [], []
    input_images: dict[str, Path] = {}
    primary_image = asset(case["test_images"][0])

    for raw in case["test_images"]:
        image = asset(raw)
        input_images[raw] = image
        input_requests.append(
            {"label": raw, "image": raw, "prompt": "", "max_new_tokens": None, "runner": "cli"}
        )
        with evidence_stage("reference"):
            ref_ids, ref_text, ref_bboxes = reference.generate(
                image, language="en", capacity=capacity
            )
        assert ref_ids and ref_ids[-1] == eos_id, f"reference did not terminate on {raw}"
        with evidence_stage("native"):
            native = _payload(_cli(binary, runtime_root, bundle, image))
        native_ids, native_text = native["token_ids"], native["text"]
        native_entries.append({"label": raw, "image": raw, "text": native_text, "token_ids": native_ids})
        reference_entries.append(
            {"label": raw, "image": raw, "reference_text": ref_text, "reference_ids": ref_ids}
        )
        views.append(
            {
                "title": raw,
                "image": image,
                "caption": f"native={native_text[:180]!r}",
            }
        )
        _flush_evidence(
            primary_image, input_images, input_requests, native_entries, reference_entries, views
        )
        with evidence_stage("compare"):
            max_allowed = 2 if image.suffix.lower() in {".jpg", ".jpeg"} else 0
            max_diff, min_iou = _measure_cli_boxes(native_text, ref_text)
            text_error: Exception | None = None
            try:
                _compare_cli_text(native_text, ref_text, image)
            except Exception as exc:
                text_error = exc
            ref_golden_err: Exception | None = None
            try:
                verify_upstream_golden(raw, "en", ref_text)
            except Exception as exc:
                ref_golden_err = exc
            native_golden_err: Exception | None = None
            try:
                verify_upstream_golden(raw, "en", native_text)
            except Exception as exc:
                native_golden_err = exc
            _record_comparison(
                tmp_path,
                tag=f"cli_{image.stem}",
                label=f"cli:{raw}",
                native_ids=native_ids,
                native_text=native_text,
                ref_ids=ref_ids,
                ref_text=ref_text,
                max_diff=max_diff,
                min_iou=min_iou,
                max_allowed=max_allowed,
                extra_checks=[
                    {
                        "name": "upstream_golden_reference",
                        "label": "Reference matches pinned upstream libcactus golden",
                        "scope": "independent_reference",
                        "actual": 1.0 if ref_golden_err is None else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": ref_golden_err is None,
                    },
                    {
                        "name": "upstream_golden_native",
                        "label": "Native matches pinned upstream libcactus golden",
                        "scope": "independent_reference",
                        "actual": 1.0 if native_golden_err is None else 0.0,
                        "operator": "==",
                        "expected": 1.0,
                        "passed": native_golden_err is None,
                    },
                ],
            )
            assert native_ids == ref_ids, f"{raw}: native {native_ids[:32]} vs ref {ref_ids[:32]}"
            if text_error is not None:
                raise text_error
            if ref_golden_err is not None:
                raise ref_golden_err
            if native_golden_err is not None:
                raise native_golden_err
        expected[raw] = (ref_ids, ref_text, ref_bboxes)
        print(
            f"{FAMILY} {raw}: {len(native_ids)} tokens, max_box_diff={max_diff}, "
            f"min_iou={min_iou:.4f}, prefill {native['prefill_ms']:.2f} ms, "
            f"decode {native['decode_ms']:.2f} ms"
        )

    # Semantic grounding sanity checks: neither side is an empty or broken decoder.
    vehicle_text = expected["data/test_img.jpeg"][1].lower()
    assert "sedan" in vehicle_text and "car" in vehicle_text, vehicle_text
    assert "mountain" in vehicle_text and "[" in vehicle_text and "]" in vehicle_text, vehicle_text

    sign_text = expected["data/park-sign.png"][1].lower()
    assert "logo" in sign_text and "[" in sign_text and "]" in sign_text, sign_text

    # max_new_tokens returns the exact prefix of the unconstrained generation.
    limit = case["limited"]
    lim_img, count = asset(limit["test_image"]), int(limit["max_new_tokens"])
    full_ids, _, lim_bboxes = expected[limit["test_image"]]
    prefix = full_ids[:count]
    ref_lim_text = reference.decode(prefix, lim_bboxes)
    assert len(prefix) == count and prefix[-1] != eos_id
    input_requests.append(
        {
            "label": f"cli:limited:{limit['test_image']}",
            "image": limit["test_image"],
            "prompt": "",
            "max_new_tokens": count,
            "runner": "cli",
        }
    )
    limited = _payload(
        _cli(binary, runtime_root, bundle, lim_img, "--set", f"max_new_tokens={count}")
    )
    native_entries.append(
        {
            "label": f"cli:limited:{limit['test_image']}",
            "image": limit["test_image"],
            "text": limited["text"],
            "token_ids": limited["token_ids"],
        }
    )
    reference_entries.append(
        {
            "label": f"cli:limited:{limit['test_image']}",
            "image": limit["test_image"],
            "reference_text": ref_lim_text,
            "reference_ids": prefix,
        }
    )
    _flush_evidence(
        primary_image, input_images, input_requests, native_entries, reference_entries, views
    )
    lim_diff, lim_iou = _measure_cli_boxes(limited["text"], ref_lim_text)
    lim_err: Exception | None = None
    try:
        _compare_cli_text(limited["text"], ref_lim_text, lim_img)
    except Exception as exc:
        lim_err = exc
    _record_comparison(
        tmp_path,
        tag="cli_limited",
        label=f"cli:limited:{limit['test_image']}(max={count})",
        native_ids=limited["token_ids"],
        native_text=limited["text"],
        ref_ids=prefix,
        ref_text=ref_lim_text,
        max_diff=lim_diff,
        min_iou=lim_iou,
        max_allowed=2 if lim_img.suffix.lower() in {".jpg", ".jpeg"} else 0,
    )
    assert limited["token_ids"] == prefix
    if lim_err is not None:
        raise lim_err

    # Multilingual prompt support (explicit language tag).
    ml = case["multilingual"]
    ml_img = asset(ml["test_image"])
    ml_lang = ml["language"]
    ml_count = int(ml["max_new_tokens"])
    input_requests.append(
        {
            "label": f"cli:lang={ml_lang}:{ml['test_image']}",
            "image": ml["test_image"],
            "prompt": ml_lang,
            "max_new_tokens": ml_count,
            "runner": "cli",
        }
    )
    ref_ml_ids, ref_ml_text, _ = reference.generate(
        ml_img, language=ml_lang, max_new_tokens=ml_count, capacity=capacity
    )
    nat_ml = _payload(
        _cli(
            binary,
            runtime_root,
            bundle,
            ml_img,
            "--set",
            f"max_new_tokens={ml_count}",
            prompt=ml_lang,
        )
    )
    native_entries.append(
        {
            "label": f"cli:lang={ml_lang}:{ml['test_image']}",
            "image": ml["test_image"],
            "text": nat_ml["text"],
            "token_ids": nat_ml["token_ids"],
        }
    )
    reference_entries.append(
        {
            "label": f"cli:lang={ml_lang}:{ml['test_image']}",
            "image": ml["test_image"],
            "reference_text": ref_ml_text,
            "reference_ids": ref_ml_ids,
        }
    )
    _flush_evidence(
        primary_image, input_images, input_requests, native_entries, reference_entries, views
    )
    ml_diff, ml_iou = _measure_cli_boxes(nat_ml["text"], ref_ml_text)
    ml_err: Exception | None = None
    try:
        _compare_cli_text(nat_ml["text"], ref_ml_text, ml_img)
    except Exception as exc:
        ml_err = exc
    ml_ref_err: Exception | None = None
    try:
        verify_upstream_golden(ml["test_image"], ml_lang, ref_ml_text)
    except Exception as exc:
        ml_ref_err = exc
    ml_nat_err: Exception | None = None
    try:
        verify_upstream_golden(ml["test_image"], ml_lang, nat_ml["text"])
    except Exception as exc:
        ml_nat_err = exc
    _record_comparison(
        tmp_path,
        tag=f"cli_lang_{ml_lang}",
        label=f"cli:lang={ml_lang}:{ml['test_image']}(max={ml_count})",
        native_ids=nat_ml["token_ids"],
        native_text=nat_ml["text"],
        ref_ids=ref_ml_ids,
        ref_text=ref_ml_text,
        max_diff=ml_diff,
        min_iou=ml_iou,
        max_allowed=2 if ml_img.suffix.lower() in {".jpg", ".jpeg"} else 0,
        extra_checks=[
            {
                "name": "upstream_golden_reference",
                "label": "Reference matches pinned upstream libcactus golden",
                "scope": "independent_reference",
                "actual": 1.0 if ml_ref_err is None else 0.0,
                "operator": "==",
                "expected": 1.0,
                "passed": ml_ref_err is None,
            },
            {
                "name": "upstream_golden_native",
                "label": "Native matches pinned upstream libcactus golden",
                "scope": "independent_reference",
                "actual": 1.0 if ml_nat_err is None else 0.0,
                "operator": "==",
                "expected": 1.0,
                "passed": ml_nat_err is None,
            },
        ],
    )
    assert nat_ml["token_ids"] == ref_ml_ids
    if ml_err is not None:
        raise ml_err
    if ml_ref_err is not None:
        raise ml_ref_err
    if ml_nat_err is not None:
        raise ml_nat_err

    # Public C and C++ SDK consumers across repeated requests on one loaded model.
    sequence = list(case["test_images"]) + [case["test_images"][0]]
    for lim_count in (0, count):
        wanted = []
        for raw in sequence:
            ids, _, bboxes = expected[raw]
            sub = ids[:lim_count] if lim_count else ids
            wanted.append({"token_ids": sub, "text": reference.decode(sub, bboxes)})
        sdk_outputs = _sdk(
            runtime_root, bundle, [asset(raw) for raw in sequence], lim_count, tmp_path
        )
        for sdk_lang, results in zip(("c", "cpp"), sdk_outputs):
            for req_idx, (raw, nat_req, ref_req) in enumerate(zip(sequence, results, wanted)):
                req_label = f"sdk_{sdk_lang}[{req_idx}]:{raw}(max={lim_count or 'full'})"
                input_requests.append(
                    {
                        "label": req_label,
                        "image": raw,
                        "prompt": "",
                        "max_new_tokens": lim_count or None,
                        "runner": f"sdk_{sdk_lang}",
                    }
                )
                native_entries.append(
                    {
                        "label": req_label,
                        "image": raw,
                        "text": nat_req["text"],
                        "token_ids": nat_req["token_ids"],
                    }
                )
                reference_entries.append(
                    {
                        "label": req_label,
                        "image": raw,
                        "reference_text": ref_req["text"],
                        "reference_ids": ref_req["token_ids"],
                    }
                )
                assert nat_req == ref_req, f"{req_label}: SDK output differed from reference"
                _record_comparison(
                    tmp_path,
                    tag=f"sdk_{sdk_lang}_{lim_count}_{req_idx}",
                    label=req_label,
                    native_ids=nat_req["token_ids"],
                    native_text=nat_req["text"],
                    ref_ids=ref_req["token_ids"],
                    ref_text=ref_req["text"],
                    max_diff=0,
                    min_iou=1.0,
                    max_allowed=0,
                )
    _flush_evidence(
        primary_image, input_images, input_requests, native_entries, reference_entries, views
    )

    # Unsupported free-form prompts must be rejected explicitly, not silently ignored.
    bad_prompt = "What colour is the sky?"
    input_requests.append(
        {
            "label": "cli:unsupported_prompt",
            "image": limit["test_image"],
            "prompt": bad_prompt,
            "max_new_tokens": None,
            "runner": "cli",
            "expected_outcome": "rejected",
        }
    )
    refused = _cli(binary, runtime_root, bundle, lim_img, prompt=bad_prompt)
    diag = (refused.stderr + refused.stdout).strip()
    rejected = refused.returncode > 0 and "supported language code" in diag
    diag_file = tmp_path / "cli_unsupported_prompt_diag.txt"
    diag_file.write_text(diag, encoding="utf-8")
    _flush_evidence(
        primary_image, input_images, input_requests, native_entries, reference_entries, views
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "cli:unsupported_prompt_rejected",
            "scope": "contract",
            "enforced": True,
            "native": diag_file,
            "checks": [
                {
                    "name": "unsupported_prompt_rejected",
                    "label": "Unsupported free-form prompt rejected with language diagnostic",
                    "scope": "contract",
                    "actual": 1.0 if rejected else 0.0,
                    "operator": "==",
                    "expected": 1.0,
                    "passed": rejected,
                }
            ],
        },
    )
    assert rejected, (
        f"expected positive error exit with supported-language diagnostic, "
        f"got rc={refused.returncode}, diag={diag!r}"
    )
